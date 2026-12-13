#!/usr/bin/env python3
"""
Run GPT-6.3 Astra pose estimation evaluations via local Codex CLI (`gpt-6.3-astra`).

Three scientifically isolated modes:
  1. pure_single : Pure Vision, ZERO tools, isolated empty read-only sandbox, single frame at a time (all samples).
  2. pure_video  : Pure Vision, ZERO tools, isolated empty read-only sandbox, 6-frame ordered temporal chunks (all 60 video frames).
  3. agentic     : Agentic Self-Check Ablation on 12 hardest frames (isolated temp dir with ONLY input.jpg;
                   allowed pure PIL/numpy cropping + skeleton overlay + visual inspection via view_image;
                   strictly audited to confirm ZERO pose/ML libraries used).

Every call logs full Codex JSONL events, token counts, latency, and tool-call audit results, with per-item checkpointing.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/data/xujinhao/projects/astra")
MANIFEST_PATH = ROOT / "data/benchmark/manifest.json"
OUT_DIR = ROOT / "outputs/predictions"
AUDIT_DIR = ROOT / "outputs/audit_logs"
SANDBOX_DIR = ROOT / ".cache/empty_sandbox"

BODY12 = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

FORBIDDEN_AGENTIC_TOKENS = [
    "mediapipe", "ultralytics", "mmpose", "vitpose", "openpose",
    "torch", "tensorflow", "onnxruntime", "transformers", "timm",
    "nlf", "yolo", "detectron", "mmdet", "smpl", "hrnet", "rtmpose",
    "data/benchmark", "manifest.json", "keypoints3d", "c3d",
]


def make_single_schema(include_3d=True):
    props = {
        "joints_2d": {
            "type": "object",
            "properties": {
                k: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
                for k in BODY12
            },
            "required": BODY12,
            "additionalProperties": False,
        }
    }
    req = ["joints_2d"]
    if include_3d:
        props["joints_3d_rel_pelvis_mm"] = {
            "type": "object",
            "properties": {
                k: {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
                for k in BODY12
            },
            "required": BODY12,
            "additionalProperties": False,
        }
        req.append("joints_3d_rel_pelvis_mm")
    return {
        "type": "object",
        "properties": props,
        "required": req,
        "additionalProperties": False,
    }


def make_video_chunk_schema(n_frames=6):
    frame_schema = {
        "type": "object",
        "properties": {
            "frame_index": {"type": "integer"},
            "joints_2d": {
                "type": "object",
                "properties": {
                    k: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
                    for k in BODY12
                },
                "required": BODY12,
                "additionalProperties": False,
            },
            "joints_3d_rel_pelvis_mm": {
                "type": "object",
                "properties": {
                    k: {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
                    for k in BODY12
                },
                "required": BODY12,
                "additionalProperties": False,
            },
        },
        "required": ["frame_index", "joints_2d", "joints_3d_rel_pelvis_mm"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "frames": {
                "type": "array",
                "items": frame_schema,
                "minItems": n_frames,
                "maxItems": n_frames,
            }
        },
        "required": ["frames"],
        "additionalProperties": False,
    }


def parse_codex_jsonl(stdout_text):
    """Extract tool calls, shell commands, and token usage from codex --json stdout."""
    tool_calls = []
    commands = []
    usage = {}
    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type", "")
        item = ev.get("item", {}) if isinstance(ev.get("item"), dict) else {}
        itype = item.get("type", "")
        if itype in ("command_execution", "mcp_tool_call", "function_call", "web_search", "file_change") or "tool" in itype:
            if etype in ("item.completed", "item.started"):
                if etype == "item.completed":
                    tool_calls.append(itype)
                    cmd = item.get("command") or item.get("name") or ""
                    if cmd:
                        commands.append(str(cmd))
        if etype == "turn.completed" and isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
    return tool_calls, commands, usage


def norm1000_bbox(bbox_xyxy, w, h):
    return [
        round(bbox_xyxy[0] / w * 1000.0, 1),
        round(bbox_xyxy[1] / h * 1000.0, 1),
        round(bbox_xyxy[2] / w * 1000.0, 1),
        round(bbox_xyxy[3] / h * 1000.0, 1),
    ]


def norm1000_to_px(joints_dict, w, h):
    out = []
    for k in BODY12:
        x, y = joints_dict[k]
        out.append([float(x) / 1000.0 * w, float(y) / 1000.0 * h])
    return out


def dict3d_to_list(joints_dict):
    return [[float(v) for v in joints_dict[k]] for k in BODY12]


def run_single_sample(sample, reasoning_effort="medium", max_retries=3):
    sid = sample["sample_id"]
    w, h = sample["width"], sample["height"]
    nb = norm1000_bbox(sample["bbox_xyxy"], w, h)
    include_3d = bool(sample.get("has_3d", False))

    schema_path = ROOT / f".cache/schema_single_{'3d' if include_3d else '2d'}.json"
    if not schema_path.exists():
        with open(schema_path, "w") as f:
            json.dump(make_single_schema(include_3d), f)

    part_3d = ""
    if include_3d:
        part_3d = """
2. joints_3d_rel_pelvis_mm: Estimate 3D joint positions [X, Y, Z] in millimeters relative to the pelvis midpoint (midpoint of left_hip & right_hip = [0, 0, 0]), in right-handed OpenCV camera coordinates:
   - +X = right in image
   - +Y = down in image
   - +Z = farther away from camera (depth)
   Ensure realistic human bone lengths (upper arm ~280-320mm, forearm ~240-280mm, thigh ~400-460mm, shin ~380-440mm, shoulder width ~340-420mm, torso ~450-540mm) and exact consistency with the 2D projection and foreshortening."""

    prompt = f"""Estimate the human body pose of the TARGET PERSON in the attached image ({w}x{h} px).
CRITICAL RULES:
- Do NOT call ANY tools, shell commands, or code. Answer 100% purely from direct visual perception.
- Target person bounding box in normalized [0..1000] coordinates [x1, y1, x2, y2]: {nb}.
- If multiple people appear in the image, estimate ONLY the person inside this target bounding box.

1. joints_2d: Estimate all 12 anatomical joint centers in normalized [0..1000] coordinates [x, y] (x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge).
   - Anatomical left/right ALWAYS refers to the PERSON's own left and right side (e.g., if facing the camera, person's left is on the image's right; if facing away, person's left is on the image's left; if upside down or sideways, trace carefully from head/torso orientation).
   - If a joint is occluded by clothing, another limb, or another person, estimate its true underlying anatomical 2D location cleanly.{part_3d}

Return ONLY valid JSON matching the output schema."""

    out_file = ROOT / f".cache/out_single_{sid}.json"
    audit_file = AUDIT_DIR / "pure_single" / f"{sid}.jsonl"
    audit_file.parent.mkdir(parents=True, exist_ok=True)

    last_err = None
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        cmd = [
            "codex", "exec", "--skip-git-repo-check", "--ephemeral",
            "-C", str(SANDBOX_DIR), "-s", "read-only",
            "-m", "gpt-6.3-astra",
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-i", sample["image_path"],
            "--output-schema", str(schema_path),
            "-o", str(out_file),
            "--json",
            prompt,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            dt = time.time() - t0
            audit_file.write_text(res.stdout)
            if res.returncode != 0 or not out_file.exists():
                last_err = f"rc={res.returncode} stderr={res.stderr[-300:]}"
                time.sleep(2 * attempt)
                continue
            pred = json.loads(out_file.read_text())
            tool_calls, commands, usage = parse_codex_jsonl(res.stdout)
            rec = {
                "joints_2d_body12": norm1000_to_px(pred["joints_2d"], w, h),
                "raw_2d_norm1000": pred["joints_2d"],
                "latency_s": round(dt, 2),
                "tool_calls_count": len(tool_calls),
                "usage": usage,
                "reasoning_effort": reasoning_effort,
            }
            if include_3d and "joints_3d_rel_pelvis_mm" in pred:
                rec["joints_3d_rel_pelvis_mm"] = dict3d_to_list(pred["joints_3d_rel_pelvis_mm"])
            return sid, rec, None
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * attempt)
    return sid, None, last_err


def run_video_chunk(clip_id, chunk_idx, chunk_samples, reasoning_effort="medium", max_retries=3):
    n_frames = len(chunk_samples)
    w, h = chunk_samples[0]["width"], chunk_samples[0]["height"]
    schema_path = ROOT / f".cache/schema_video_{n_frames}.json"
    if not schema_path.exists():
        with open(schema_path, "w") as f:
            json.dump(make_video_chunk_schema(n_frames), f)

    frame_lines = []
    for i, s in enumerate(chunk_samples):
        nb = norm1000_bbox(s["bbox_xyxy"], s["width"], s["height"])
        frame_lines.append(f"  - Image {i} (frame_index={i}, t={s['timestamp_s']:.2f}s): target bbox [0..1000] = {nb}")
    frames_desc = "\n".join(frame_lines)

    prompt = f"""You are given {n_frames} consecutive video frames (at 5 fps, ordered chronologically from Image 0 to Image {n_frames-1}) of a single person performing a continuous human motion ({w}x{h} px each).
CRITICAL RULES:
- Do NOT call ANY tools, shell commands, or code. Answer 100% purely from direct visual perception of the attached frame sequence.
- Use temporal continuity across the {n_frames} frames to maintain consistent left/right identity, resolve momentary self-occlusions and motion blur, and keep smooth 3D limb trajectories.

Frame metadata:
{frames_desc}

For EACH of the {n_frames} frames (frame_index 0..{n_frames-1}), estimate:
1. joints_2d: All 12 anatomical joint centers in normalized [0..1000] coordinates [x, y] (x=0 left, x=1000 right, y=0 top, y=1000 bottom). Anatomical left/right ALWAYS refers to the PERSON's own left/right.
2. joints_3d_rel_pelvis_mm: 3D joint positions [X, Y, Z] in millimeters relative to pelvis midpoint ([0,0,0]) in OpenCV camera coordinates (+X right, +Y down, +Z farther from camera), with anatomically consistent bone lengths across all {n_frames} frames.

Return ONLY valid JSON matching the output schema."""

    chunk_key = f"{clip_id}_chunk{chunk_idx}"
    out_file = ROOT / f".cache/out_video_{chunk_key}.json"
    audit_file = AUDIT_DIR / "pure_video" / f"{chunk_key}.jsonl"
    audit_file.parent.mkdir(parents=True, exist_ok=True)

    last_err = None
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        cmd = [
            "codex", "exec", "--skip-git-repo-check", "--ephemeral",
            "-C", str(SANDBOX_DIR), "-s", "read-only",
            "-m", "gpt-6.3-astra",
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
        ]
        for s in chunk_samples:
            cmd += ["-i", s["image_path"]]
        cmd += [
            "--output-schema", str(schema_path),
            "-o", str(out_file),
            "--json",
            prompt,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
            dt = time.time() - t0
            audit_file.write_text(res.stdout)
            if res.returncode != 0 or not out_file.exists():
                last_err = f"rc={res.returncode} stderr={res.stderr[-300:]}"
                time.sleep(3 * attempt)
                continue
            pred = json.loads(out_file.read_text())
            tool_calls, commands, usage = parse_codex_jsonl(res.stdout)
            frames_out = sorted(pred["frames"], key=lambda x: x["frame_index"])
            if len(frames_out) != n_frames:
                last_err = f"Expected {n_frames} frames, got {len(frames_out)}"
                continue
            recs = {}
            for i, s in enumerate(chunk_samples):
                fr = frames_out[i]
                recs[s["sample_id"]] = {
                    "joints_2d_body12": norm1000_to_px(fr["joints_2d"], s["width"], s["height"]),
                    "raw_2d_norm1000": fr["joints_2d"],
                    "joints_3d_rel_pelvis_mm": dict3d_to_list(fr["joints_3d_rel_pelvis_mm"]),
                    "chunk_key": chunk_key,
                    "chunk_latency_s": round(dt, 2),
                    "latency_per_frame_s": round(dt / n_frames, 2),
                    "tool_calls_count": len(tool_calls),
                    "chunk_usage": usage,
                }
            return chunk_key, recs, None
        except Exception as e:
            last_err = str(e)
            time.sleep(3 * attempt)
    return chunk_key, None, last_err


def run_agentic_sample(sample, reasoning_effort="medium", max_retries=2):
    """Agentic self-check ablation: isolated temp dir with ONLY input.jpg; allowed pure PIL/numpy zoom & overlay."""
    sid = sample["sample_id"]
    w, h = sample["width"], sample["height"]
    nb = norm1000_bbox(sample["bbox_xyxy"], w, h)
    bbox_px = [round(v, 1) for v in sample["bbox_xyxy"]]

    work_dir = ROOT / f".cache/agentic_work/{sid}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sample["image_path"], work_dir / "input.jpg")

    schema_path = ROOT / ".cache/schema_single_2d.json"
    if not schema_path.exists():
        with open(schema_path, "w") as f:
            json.dump(make_single_schema(include_3d=False), f)

    prompt = f"""Estimate the 2D human body pose (12 joints) of the TARGET PERSON in `input.jpg` ({w}x{h} px) using visual self-verification.
Target person bounding box:
- Normalized [0..1000] [x1, y1, x2, y2]: {nb}
- Pixel coordinates [x1, y1, x2, y2]: {bbox_px}

ALLOWED WORKFLOW (Agentic Visual Self-Check):
1. You may run small Python scripts using ONLY Python standard library + PIL (Pillow) + numpy (e.g., `/data/xujinhao/projects/astra/.venv/bin/python` or `python3`) to:
   - Crop & zoom into the target person region with coordinate grid lines,
   - Draw your initial estimated 12 joints and skeleton (with L/R color coding) onto `overlay.jpg`,
   - Visually inspect your cropped/overlay image with `view_image`,
   - Refine any misaligned joints (up to 1-2 refinement passes) so every joint sits dead-center on the true anatomical landmark!
2. STRICT PROHIBITION: You MUST NOT import or call ANY pose estimation, object detection, or ML/CV model library (NO mediapipe, NO ultralytics/yolo, NO torch, NO transformers, NO mmpose, NO OpenCV DNN/cascades, NO internet downloads). Pure image cropping/drawing/grid overlays with PIL/numpy ONLY. Do NOT read any files outside the current working directory.

Output final refined `joints_2d` in normalized [0..1000] coordinates [x, y] on the FULL original `input.jpg` ({w}x{h} px). Anatomical left/right ALWAYS refers to the PERSON's own left/right.
Return ONLY valid JSON matching the output schema."""

    out_file = ROOT / f".cache/out_agentic_{sid}.json"
    audit_file = AUDIT_DIR / "agentic" / f"{sid}.jsonl"
    audit_file.parent.mkdir(parents=True, exist_ok=True)

    last_err = None
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        cmd = [
            "codex", "exec", "--skip-git-repo-check", "--ephemeral",
            "-C", str(work_dir), "-s", "workspace-write",
            "-c", 'approval_policy="never"',
            "-m", "gpt-6.3-astra",
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-i", str(work_dir / "input.jpg"),
            "--output-schema", str(schema_path),
            "-o", str(out_file),
            "--json",
            prompt,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
            dt = time.time() - t0
            audit_file.write_text(res.stdout)
            if res.returncode != 0 or not out_file.exists():
                last_err = f"rc={res.returncode} stderr={res.stderr[-300:]}"
                continue
            pred = json.loads(out_file.read_text())
            tool_calls, commands, usage = parse_codex_jsonl(res.stdout)
            joined_cmds = "\n".join(commands).lower()
            violations = [tok for tok in FORBIDDEN_AGENTIC_TOKENS if tok in joined_cmds]
            rec = {
                "joints_2d_body12": norm1000_to_px(pred["joints_2d"], w, h),
                "raw_2d_norm1000": pred["joints_2d"],
                "latency_s": round(dt, 2),
                "tool_calls_count": len(tool_calls),
                "commands_run": commands,
                "audit_violations": violations,
                "usage": usage,
            }
            return sid, rec, None
        except Exception as e:
            last_err = str(e)
    return sid, None, last_err


def load_checkpoint(path):
    if path.exists():
        return json.loads(path.read_text())
    return {"predictions": {}}


def save_checkpoint(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pure_single", "pure_video", "agentic", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reasoning", default="medium")
    args = parser.parse_args()

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text())
    samples = manifest["samples"]
    print(f"Loaded manifest: {len(samples)} samples")

    # 1. Pure Vision Single-Frame
    if args.mode in ("pure_single", "all"):
        ckpt_path = OUT_DIR / "astra_pure_single.json"
        data = load_checkpoint(ckpt_path)
        data.update({"model": "gpt-6.3-astra", "mode": "pure_vision_zero_tools_single_frame", "reasoning_effort": args.reasoning})
        todo = [s for s in samples if s["sample_id"] not in data["predictions"]]
        print(f"\n=== [Mode 1: pure_single] {len(todo)}/{len(samples)} remaining (workers={args.workers}) ===")
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(run_single_sample, s, args.reasoning): s["sample_id"] for s in todo}
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    sid, rec, err = fut.result()
                    done += 1
                    if err:
                        print(f"  [ERR] {sid}: {err}")
                    else:
                        data["predictions"][sid] = rec
                        save_checkpoint(ckpt_path, data)
                        print(f"  [{done}/{len(todo)}] {sid} OK ({rec['latency_s']}s, tools={rec['tool_calls_count']})")

    # 2. Pure Vision Multi-Frame Video Chunks (all 60 video frames -> 10 chunks of 6 frames)
    if args.mode in ("pure_video", "all"):
        ckpt_path = OUT_DIR / "astra_pure_video.json"
        data = load_checkpoint(ckpt_path)
        data.update({"model": "gpt-6.3-astra", "mode": "pure_vision_zero_tools_video_6frame_chunks", "reasoning_effort": args.reasoning})
        video_clips = {}
        for s in samples:
            if s["has_3d"]:
                video_clips.setdefault(s["clip_id"], []).append(s)
        chunks = []
        for cid, clist in sorted(video_clips.items()):
            clist.sort(key=lambda x: x["frame_idx_in_clip"])
            for ci in range(0, len(clist), 6):
                sub = clist[ci:ci + 6]
                if not all(x["sample_id"] in data["predictions"] for x in sub):
                    chunks.append((cid, ci // 6, sub))
        print(f"\n=== [Mode 2: pure_video] {len(chunks)} chunks remaining (workers={args.workers}) ===")
        if chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(run_video_chunk, cid, cidx, sub, args.reasoning): f"{cid}_c{cidx}" for cid, cidx, sub in chunks}
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    ckey, recs, err = fut.result()
                    done += 1
                    if err:
                        print(f"  [ERR] {ckey}: {err}")
                    else:
                        data["predictions"].update(recs)
                        save_checkpoint(ckpt_path, data)
                        sample_rec = next(iter(recs.values()))
                        print(f"  [{done}/{len(chunks)}] {ckey} OK ({sample_rec['chunk_latency_s']}s for {len(recs)} frames, tools={sample_rec['tool_calls_count']})")

    # 3. Agentic Visual Self-Check Ablation (12 hardest frames)
    if args.mode in ("agentic", "all"):
        ckpt_path = OUT_DIR / "astra_agentic.json"
        data = load_checkpoint(ckpt_path)
        data.update({"model": "gpt-6.3-astra", "mode": "agentic_visual_self_check_pil_only", "reasoning_effort": args.reasoning})
        by_id = {s["sample_id"]: s for s in samples}
        hard_ids = [
            "aist_breakdance_inv_f02",
            "aist_breakdance_inv_f04",
            "aist_breakdance_inv_f07",
            "aist_breakdance_inv_f10",
            "aist_ballet_leap_f06",
            "aist_krump_fast_f05",
            "aspset_outdoor_jump_f04",
            "aspset_outdoor_stride_f06",
            "anticontam_00_aist_breakdance_inv_f02",
            "anticontam_07_aspset_outdoor_jump_f04",
        ]
        # Add 4 hardest COCO occlusion samples if present
        coco_samps = [s["sample_id"] for s in samples if s["category"] == "occlusion_multiperson"]
        hard_ids.extend(coco_samps[:4])
        hard_samples = [by_id[sid] for sid in hard_ids if sid in by_id]
        todo = [s for s in hard_samples if s["sample_id"] not in data["predictions"]]
        print(f"\n=== [Mode 3: agentic] {len(todo)}/{len(hard_samples)} remaining (workers={min(args.workers, 3)}) ===")
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 3)) as ex:
                futs = {ex.submit(run_agentic_sample, s, args.reasoning): s["sample_id"] for s in todo}
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    sid, rec, err = fut.result()
                    done += 1
                    if err:
                        print(f"  [ERR] {sid}: {err}")
                    else:
                        data["predictions"][sid] = rec
                        save_checkpoint(ckpt_path, data)
                        print(f"  [{done}/{len(todo)}] {sid} OK ({rec['latency_s']}s, tools={rec['tool_calls_count']}, violations={rec['audit_violations']})")


if __name__ == "__main__":
    main()
