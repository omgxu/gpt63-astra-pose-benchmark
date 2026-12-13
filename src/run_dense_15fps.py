#!/usr/bin/env python3
"""
Build 3 silky-smooth 15fps hero clips (24 frames each = 72 frames total, 100% raw un-interpolated)
and run:
  - ViTPose-Plus-Huge, YOLO11x-Pose, NLF-Large (local GPU)
  - GPT-6.3 Astra Pure-Vision 6-frame video chunks (12 chunks, 0 tools, audited)
"""

import concurrent.futures
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/xujinhao/projects/astra/.cache/hf")
os.environ.setdefault("TORCH_HOME", "/data/xujinhao/projects/astra/.cache/torch")
os.environ.setdefault("YOLO_CONFIG_DIR", "/data/xujinhao/projects/astra/.cache/ultralytics")

import c3d
import cv2
import numpy as np

from build_dataset import (
    BODY12_NAMES, COCO17_TO_BODY12, ASPSET_TO_BODY12,
    compute_clip_crop, apply_crop_resize, bbox_from_kpts,
)
from run_astra import (
    BODY12, SANDBOX_DIR, make_video_chunk_schema, parse_codex_jsonl,
    norm1000_bbox, norm1000_to_px, dict3d_to_list,
)

ROOT = Path("/data/xujinhao/projects/astra")
DENSE_DIR = ROOT / "data/benchmark_dense15"
FRAMES_DIR = DENSE_DIR / "frames"
OUT_DIR = ROOT / "outputs/predictions_dense15"
AUDIT_DIR = ROOT / "outputs/audit_logs/dense15"


def build_dense_manifest():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    target_w, target_h = 960, 720
    samples = []

    # 1. ASPset-510 Outdoor Jump (50fps, step=3 -> 16.67fps, 24 frames = 1.44s; start=62 captures full jump+spin)
    aspset_root = ROOT / "data/aspset510/extracted_meta/ASPset-510/test"
    for clip_id, seq_id, cam_name, start_f, step, n_frames, tag in [
        ("aspset_outdoor_jump", "1e28-0006", "right", 60, 3, 24, "outdoor_sports_jump_turn"),
    ]:
        with open(aspset_root / f"joints_3d/1e28/{seq_id}.c3d", "rb") as f:
            pts3d_all = np.array([p[:, :3] for _, p, _ in c3d.Reader(f).read_frames()], dtype=np.float64)
        cam = json.loads((aspset_root / f"cameras/1e28/1e28-{cam_name}.json").read_text())
        K = np.array(cam["intrinsic_matrix"], dtype=np.float64).reshape(3, 4)[:, :3]
        E = np.array(cam["extrinsic_matrix"], dtype=np.float64).reshape(4, 4)

        frame_indices = [start_f + i * step for i in range(n_frames)]
        uv_list, cam3d_list = [], []
        for fi in frame_indices:
            hom = np.concatenate([pts3d_all[fi], np.ones((17, 1))], axis=1)
            cp = (E @ hom.T).T[:, :3]
            pr = (K @ cp.T).T
            uv_list.append(pr[:, :2] / pr[:, 2:3])
            cam3d_list.append(cp)

        cap = cv2.VideoCapture(str(aspset_root / f"videos/1e28/{seq_id}-{cam_name}.mkv"))
        ow, oh, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
        x0, y0, cw, ch = compute_clip_crop(np.array(uv_list), ow, oh, target_w, target_h, pad_ratio=0.45)
        cdir = FRAMES_DIR / clip_id
        cdir.mkdir(parents=True, exist_ok=True)
        for idx, fi in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, img = cap.read()
            assert ret
            res, new_uv, new_K = apply_crop_resize(img, uv_list[idx], K, x0, y0, cw, ch, target_w, target_h)
            fp = cdir / f"{clip_id}_f{idx:02d}.jpg"
            cv2.imwrite(str(fp), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
            samples.append({
                "sample_id": f"{clip_id}_f{idx:02d}",
                "clip_id": clip_id,
                "frame_idx_in_clip": idx,
                "orig_frame_idx": fi,
                "fps_eff": round(fps / step, 2),
                "timestamp_s": round((fi - start_f) / fps, 3),
                "dataset": "aspset510",
                "tag": tag,
                "has_3d": True,
                "image_path": str(fp),
                "width": target_w,
                "height": target_h,
                "bbox_xyxy": bbox_from_kpts(new_uv, target_w, target_h, pad=0.18),
                "K": new_K.tolist(),
                "gt_2d_body12": new_uv[ASPSET_TO_BODY12].tolist(),
                "gt_vis_body12": [2] * 12,
                "gt_3d_body12_mm": cam3d_list[idx][ASPSET_TO_BODY12].tolist(),
            })
        cap.release()
        print(f"Built dense {clip_id}: {n_frames} frames @ {fps/step:.2f}fps")

    # 2. AIST++ Krump + Breakdance (59.94fps, step=4 -> 15.0fps, 24 frames = 1.60s each)
    mapping = dict(l.strip().split() for l in (ROOT / "data/aistpp/cameras/mapping.txt").read_text().splitlines() if l.strip())
    for clip_id, vname, start_f, step, n_frames, tag in [
        ("aist_krump_fast",     "gKR_sFM_c02_d30_mKR4_ch19",  960, 4, 24, "krump_oblique_fast"),
        ("aist_breakdance_inv", "gBR_sFM_c01_d06_mBR1_ch15", 1380, 4, 24, "breakdance_inverted_floor"),
    ]:
        parts = vname.split("_")
        cam_id = parts[2]
        seq_name = "_".join(parts[:2] + ["cAll"] + parts[3:])
        kp3d_all = pickle.load(open(ROOT / f"data/aistpp/keypoints3d/{seq_name}.pkl", "rb"))["keypoints3d_optim"]
        cams = json.loads((ROOT / f"data/aistpp/cameras/{mapping[seq_name]}.json").read_text())
        cam = [c for c in cams if c["name"] == cam_id][0]
        K = np.array(cam["matrix"], dtype=np.float64)
        dist = np.array(cam["distortions"], dtype=np.float64)
        rvec = np.array(cam["rotation"], dtype=np.float64)
        tvec = np.array(cam["translation"], dtype=np.float64)
        R, _ = cv2.Rodrigues(rvec)

        frame_indices = [start_f + i * step for i in range(n_frames)]
        uv_list, cam3d_list = [], []
        for fi in frame_indices:
            pts = kp3d_all[fi].astype(np.float64)
            uv, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
            uv_list.append(uv.reshape(17, 2))
            cam3d_list.append(((R @ pts.T).T + tvec.reshape(1, 3)) * 10.0)

        cap = cv2.VideoCapture(str(ROOT / f"data/aistpp/videos/{vname}.mp4"))
        ow, oh, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
        x0, y0, cw, ch = compute_clip_crop(np.array(uv_list), ow, oh, target_w, target_h, pad_ratio=0.38)
        cdir = FRAMES_DIR / clip_id
        cdir.mkdir(parents=True, exist_ok=True)
        for idx, fi in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, img = cap.read()
            assert ret
            res, new_uv, new_K = apply_crop_resize(img, uv_list[idx], K, x0, y0, cw, ch, target_w, target_h)
            fp = cdir / f"{clip_id}_f{idx:02d}.jpg"
            cv2.imwrite(str(fp), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
            samples.append({
                "sample_id": f"{clip_id}_f{idx:02d}",
                "clip_id": clip_id,
                "frame_idx_in_clip": idx,
                "orig_frame_idx": fi,
                "fps_eff": round(fps / step, 2),
                "timestamp_s": round((fi - start_f) / fps, 3),
                "dataset": "aistpp",
                "tag": tag,
                "has_3d": True,
                "image_path": str(fp),
                "width": target_w,
                "height": target_h,
                "bbox_xyxy": bbox_from_kpts(new_uv, target_w, target_h, pad=0.18),
                "K": new_K.tolist(),
                "gt_2d_body12": new_uv[COCO17_TO_BODY12].tolist(),
                "gt_vis_body12": [2] * 12,
                "gt_3d_body12_mm": cam3d_list[idx][COCO17_TO_BODY12].tolist(),
            })
        cap.release()
        print(f"Built dense {clip_id}: {n_frames} frames @ {fps/step:.2f}fps")

    manifest = {"body12_names": BODY12_NAMES, "n_total": len(samples), "samples": samples}
    (DENSE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved dense 15fps manifest: {len(samples)} frames")
    return manifest


def run_dense_baselines(samples):
    from run_baselines import run_vitpose, run_yolo11x, run_nlf
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in [("vitpose_huge", run_vitpose), ("yolo11x_pose", run_yolo11x), ("nlf_large", run_nlf)]:
        out_p = OUT_DIR / f"{name}.json"
        if out_p.exists():
            print(f"[SKIP] {out_p} exists")
            continue
        res = fn(samples)
        out_p.write_text(json.dumps(res, indent=2))


def run_dense_astra_chunk(clip_id, chunk_idx, chunk_samples, reasoning_effort="medium", max_retries=3):
    n_frames = len(chunk_samples)
    w, h = chunk_samples[0]["width"], chunk_samples[0]["height"]
    schema_path = ROOT / f".cache/schema_video_{n_frames}.json"
    if not schema_path.exists():
        schema_path.write_text(json.dumps(make_video_chunk_schema(n_frames)))

    fps_eff = chunk_samples[0]["fps_eff"]
    frame_lines = [
        f"  - Image {i} (frame_index={i}, t={s['timestamp_s']:.3f}s): target bbox [0..1000] = {norm1000_bbox(s['bbox_xyxy'], s['width'], s['height'])}"
        for i, s in enumerate(chunk_samples)
    ]
    prompt = f"""You are given {n_frames} consecutive high-frame-rate video frames (~{fps_eff:.1f} fps, ordered chronologically Image 0 to Image {n_frames-1}) of a single person performing a smooth continuous motion ({w}x{h} px each).
CRITICAL RULES:
- Do NOT call ANY tools, shell commands, or code. Answer 100% purely from direct visual perception.
- Because frames are only ~{1000.0/fps_eff:.0f} ms apart, maintain smooth, physically consistent joint trajectories across adjacent frames with zero sudden jitter or left/right flips.

Frame metadata:
{chr(10).join(frame_lines)}

For EACH of the {n_frames} frames (frame_index 0..{n_frames-1}), estimate:
1. joints_2d: All 12 anatomical joint centers in normalized [0..1000] coordinates [x, y] (x=0 left, x=1000 right, y=0 top, y=1000 bottom). Anatomical left/right ALWAYS refers to the PERSON's own left/right.
2. joints_3d_rel_pelvis_mm: 3D joint positions [X, Y, Z] in millimeters relative to pelvis midpoint ([0,0,0]) in OpenCV camera coordinates (+X right, +Y down, +Z farther from camera), with consistent bone lengths across frames.

Return ONLY valid JSON matching the output schema."""

    ckey = f"dense15_{clip_id}_chunk{chunk_idx}"
    out_file = ROOT / f".cache/out_{ckey}.json"
    audit_file = AUDIT_DIR / f"{ckey}.jsonl"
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
        cmd += ["--output-schema", str(schema_path), "-o", str(out_file), "--json", prompt]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
            dt = time.time() - t0
            audit_file.write_text(res.stdout)
            if res.returncode != 0 or not out_file.exists():
                last_err = f"rc={res.returncode} stderr={res.stderr[-250:]}"
                time.sleep(2 * attempt)
                continue
            pred = json.loads(out_file.read_text())
            tool_calls, _, usage = parse_codex_jsonl(res.stdout)
            frames_out = sorted(pred["frames"], key=lambda x: x["frame_index"])
            if len(frames_out) != n_frames:
                last_err = f"Expected {n_frames}, got {len(frames_out)}"
                continue
            recs = {}
            for i, s in enumerate(chunk_samples):
                fr = frames_out[i]
                recs[s["sample_id"]] = {
                    "joints_2d_body12": norm1000_to_px(fr["joints_2d"], s["width"], s["height"]),
                    "joints_3d_rel_pelvis_mm": dict3d_to_list(fr["joints_3d_rel_pelvis_mm"]),
                    "chunk_key": ckey,
                    "chunk_latency_s": round(dt, 2),
                    "latency_per_frame_s": round(dt / n_frames, 2),
                    "tool_calls_count": len(tool_calls),
                    "chunk_usage": usage,
                }
            return ckey, recs, None
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * attempt)
    return ckey, None, last_err


def run_dense_astra(samples, workers=6):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "astra_pure_video.json"
    data = json.loads(ckpt.read_text()) if ckpt.exists() else {"model": "gpt-6.3-astra", "mode": "dense_15fps_raw_zero_tools", "predictions": {}}

    by_clip = {}
    for s in samples:
        by_clip.setdefault(s["clip_id"], []).append(s)
    chunks = []
    for cid, clist in sorted(by_clip.items()):
        clist.sort(key=lambda x: x["frame_idx_in_clip"])
        for ci in range(0, len(clist), 6):
            sub = clist[ci:ci + 6]
            if not all(x["sample_id"] in data["predictions"] for x in sub):
                chunks.append((cid, ci // 6, sub))

    print(f"\n=== Running GPT-6.3 Astra Dense 15fps ({len(chunks)} chunks x 6 frames, workers={workers}) ===")
    if chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_dense_astra_chunk, cid, cidx, sub): f"{cid}_c{cidx}" for cid, cidx, sub in chunks}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                ckey, recs, err = fut.result()
                done += 1
                if err:
                    print(f"  [ERR] {ckey}: {err}")
                else:
                    data["predictions"].update(recs)
                    tmp = ckpt.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, indent=2))
                    tmp.replace(ckpt)
                    sr = next(iter(recs.values()))
                    print(f"  [{done}/{len(chunks)}] {ckey} OK ({sr['chunk_latency_s']}s for {len(recs)}f, tools={sr['tool_calls_count']})")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    manifest_p = DENSE_DIR / "manifest.json"
    manifest = build_dense_manifest() if mode in ("build", "all") or not manifest_p.exists() else json.loads(manifest_p.read_text())
    if mode in ("baselines", "all"):
        run_dense_baselines(manifest["samples"])
    if mode in ("astra", "all"):
        run_dense_astra(manifest["samples"], workers=6)
