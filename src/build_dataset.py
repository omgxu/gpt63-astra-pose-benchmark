#!/usr/bin/env python3
"""
Build the unified, rigorously aligned evaluation dataset for GPT-6.3 Astra vs dedicated pose models.

Standardized 12 Universal Body Joints (exact 1-to-1 anatomical match across AIST++, ASPset-510, COCO):
  0: left_shoulder
  1: right_shoulder
  2: left_elbow
  3: right_elbow
  4: left_wrist
  5: right_wrist
  6: left_hip
  7: right_hip
  8: left_knee
  9: right_knee
 10: left_ankle
 11: right_ankle

Extended COCO-17 joints (available on AIST++ and COCO):
  0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
  5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
  9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle

3D coordinates convention (for both AIST++ and ASPset-510):
  Camera-space coordinates in millimeters (mm), right-handed OpenCV camera frame:
    +X right, +Y down, +Z forward (away from camera).
  Pelvis root = midpoint(left_hip, right_hip).
"""

import json
import os
import pickle
import math
import urllib.request
from pathlib import Path

import c3d
import cv2
import numpy as np

ROOT = Path("/data/xujinhao/projects/astra")
OUT_DIR = ROOT / "data" / "benchmark"
FRAMES_DIR = OUT_DIR / "frames"
CLIPS_DIR = OUT_DIR / "clips"

BODY12_NAMES = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Indices in COCO17 corresponding to BODY12
COCO17_TO_BODY12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

# ASPset-510 C3D order:
# 0:right_ankle, 1:right_knee, 2:right_hip, 3:right_wrist, 4:right_elbow, 5:right_shoulder,
# 6:left_ankle, 7:left_knee, 8:left_hip, 9:left_wrist, 10:left_elbow, 11:left_shoulder,
# 12:head_top, 13:head, 14:neck, 15:spine, 16:pelvis
ASPSET_TO_BODY12 = [11, 5, 10, 4, 9, 3, 8, 2, 7, 1, 6, 0]

# Horizontal flip swap pairs for BODY12
BODY12_FLIP_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
COCO17_FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def compute_clip_crop(uv_seq, orig_w, orig_h, target_w=960, target_h=720, pad_ratio=0.45):
    """Compute a fixed broadcast-like crop rectangle for a clip so the person is ~45-65% of frame height."""
    pts = uv_seq.reshape(-1, 2)
    min_x, min_y = pts.min(axis=0)
    max_x, max_y = pts.max(axis=0)
    bw = max_x - min_x
    bh = max_y - min_y
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    aspect = target_w / target_h
    crop_h = max(bh * (1.0 + 2 * pad_ratio), bw * (1.0 + 2 * pad_ratio) / aspect)
    crop_w = crop_h * aspect

    crop_w = min(crop_w, orig_w)
    crop_h = min(crop_h, orig_h)
    # re-enforce aspect
    if crop_w / crop_h > aspect:
        crop_w = crop_h * aspect
    else:
        crop_h = crop_w / aspect

    x0 = np.clip(cx - crop_w / 2.0, 0, orig_w - crop_w)
    y0 = np.clip(cy - crop_h / 2.0, 0, orig_h - crop_h)
    x0, y0, crop_w, crop_h = int(round(x0)), int(round(y0)), int(round(crop_w)), int(round(crop_h))
    return x0, y0, crop_w, crop_h


def apply_crop_resize(img, pts2d, K, x0, y0, crop_w, crop_h, target_w, target_h):
    crop = img[y0:y0 + crop_h, x0:x0 + crop_w]
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sx = target_w / crop_w
    sy = target_h / crop_h
    new_pts = pts2d.copy()
    new_pts[:, 0] = (new_pts[:, 0] - x0) * sx
    new_pts[:, 1] = (new_pts[:, 1] - y0) * sy
    new_K = K.copy()
    new_K[0, 0] *= sx
    new_K[1, 1] *= sy
    new_K[0, 2] = (new_K[0, 2] - x0) * sx
    new_K[1, 2] = (new_K[1, 2] - y0) * sy
    return resized, new_pts, new_K


def bbox_from_kpts(pts2d, w, h, pad=0.18):
    valid = np.isfinite(pts2d).all(axis=1)
    p = pts2d[valid]
    x1, y1 = p.min(axis=0)
    x2, y2 = p.max(axis=0)
    bw, bh = max(x2 - x1, 20.0), max(y2 - y1, 20.0)
    px, py = bw * pad, bh * pad
    return [
        float(max(0.0, x1 - px)),
        float(max(0.0, y1 - py)),
        float(min(w - 1.0, x2 + px)),
        float(min(h - 1.0, y2 + py)),
    ]


def build_aistpp_clips():
    """Extract 3 high-dynamic AIST++ clips (12 frames @ 5fps = 2.4s each -> 36 frames)."""
    with open(ROOT / "data/aistpp/cameras/mapping.txt") as f:
        mapping = dict(line.strip().split() for line in f if line.strip())

    specs = [
        ("aist_breakdance_inv", "gBR_sFM_c01_d06_mBR1_ch15", 1380, 12, 12, "breakdance_inverted_floor"),
        ("aist_ballet_leap",    "gJB_sFM_c01_d09_mJB4_ch19", 1524, 12, 12, "ballet_fast_leap"),
        ("aist_krump_fast",     "gKR_sFM_c02_d30_mKR4_ch19",  960, 12, 12, "krump_oblique_fast"),
    ]

    samples = []
    target_w, target_h = 960, 720

    for clip_id, vname, start_f, step, n_frames, tag in specs:
        parts = vname.split("_")
        cam_id = parts[2]
        seq_name = "_".join(parts[:2] + ["cAll"] + parts[3:])
        with open(ROOT / f"data/aistpp/keypoints3d/{seq_name}.pkl", "rb") as f:
            kp3d_all = pickle.load(f)["keypoints3d_optim"]  # cm!
        with open(ROOT / f"data/aistpp/cameras/{mapping[seq_name]}.json") as f:
            cams = json.load(f)
        cam = [c for c in cams if c["name"] == cam_id][0]
        K = np.array(cam["matrix"], dtype=np.float64)
        dist = np.array(cam["distortions"], dtype=np.float64)
        rvec = np.array(cam["rotation"], dtype=np.float64)
        tvec = np.array(cam["translation"], dtype=np.float64)
        R, _ = cv2.Rodrigues(rvec)

        frame_indices = [start_f + i * step for i in range(n_frames)]
        uv_list = []
        cam3d_mm_list = []
        for fi in frame_indices:
            pts_cm = kp3d_all[fi].astype(np.float64)
            uv, _ = cv2.projectPoints(pts_cm, rvec, tvec, K, dist)
            uv_list.append(uv.reshape(17, 2))
            # Transform to camera coordinates (cm -> mm)
            pts_cam_mm = ((R @ pts_cm.T).T + tvec.reshape(1, 3)) * 10.0
            cam3d_mm_list.append(pts_cam_mm)

        uv_seq = np.array(uv_list)
        cap = cv2.VideoCapture(str(ROOT / f"data/aistpp/videos/{vname}.mp4"))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        x0, y0, crop_w, crop_h = compute_clip_crop(uv_seq, orig_w, orig_h, target_w, target_h, pad_ratio=0.38)
        clip_dir = FRAMES_DIR / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        for idx, fi in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, img = cap.read()
            assert ret, f"Failed reading {vname} frame {fi}"
            resized, new_uv17, new_K = apply_crop_resize(img, uv_list[idx], K, x0, y0, crop_w, crop_h, target_w, target_h)
            fname = f"{clip_id}_f{idx:02d}.jpg"
            fpath = clip_dir / fname
            cv2.imwrite(str(fpath), resized, [cv2.IMWRITE_JPEG_QUALITY, 95])

            body12_2d = new_uv17[COCO17_TO_BODY12]
            body12_3d = cam3d_mm_list[idx][COCO17_TO_BODY12]
            bbox = bbox_from_kpts(new_uv17, target_w, target_h, pad=0.18)

            samples.append({
                "sample_id": f"{clip_id}_f{idx:02d}",
                "clip_id": clip_id,
                "frame_idx_in_clip": idx,
                "orig_frame_idx": fi,
                "timestamp_s": round((fi - start_f) / fps, 3),
                "dataset": "aistpp",
                "category": "video_dance_dynamic",
                "tag": tag,
                "has_3d": True,
                "has_coco17": True,
                "image_path": str(fpath),
                "width": target_w,
                "height": target_h,
                "bbox_xyxy": bbox,
                "K": new_K.tolist(),
                "gt_2d_body12": body12_2d.tolist(),
                "gt_vis_body12": [2] * 12,
                "gt_2d_coco17": new_uv17.tolist(),
                "gt_vis_coco17": [2] * 17,
                "gt_3d_body12_mm": body12_3d.tolist(),
                "gt_3d_coco17_mm": cam3d_mm_list[idx].tolist(),
            })
        cap.release()
        print(f"Built AIST++ clip {clip_id}: {n_frames} frames, crop=({x0},{y0},{crop_w},{crop_h})")
    return samples


def build_aspset_clips():
    """Extract 2 real outdoor sports ASPset-510 clips (12 frames @ 5fps = 2.4s each -> 24 frames)."""
    aspset_root = ROOT / "data/aspset510/extracted_meta/ASPset-510/test"
    specs = [
        ("aspset_outdoor_jump",   "1e28-0006", "right", 35, 10, 12, "outdoor_sports_jump_turn"),
        ("aspset_outdoor_stride", "1e28-0008", "left",  60, 10, 12, "outdoor_sports_stride"),
    ]
    samples = []
    target_w, target_h = 960, 720

    for clip_id, seq_id, cam_name, start_f, step, n_frames, tag in specs:
        with open(aspset_root / f"joints_3d/1e28/{seq_id}.c3d", "rb") as f:
            reader = c3d.Reader(f)
            pts3d_all = np.array([p[:, :3] for _, p, _ in reader.read_frames()], dtype=np.float64)
        with open(aspset_root / f"cameras/1e28/1e28-{cam_name}.json") as f:
            cam = json.load(f)
        K34 = np.array(cam["intrinsic_matrix"], dtype=np.float64).reshape(3, 4)
        K = K34[:, :3]
        E = np.array(cam["extrinsic_matrix"], dtype=np.float64).reshape(4, 4)

        frame_indices = [start_f + i * step for i in range(n_frames)]
        uv_list = []
        cam3d_mm_list = []
        for fi in frame_indices:
            pts = pts3d_all[fi]  # (17, 3) mm
            hom = np.concatenate([pts, np.ones((17, 1))], axis=1)
            cam_pts = (E @ hom.T).T[:, :3]
            proj = (K @ cam_pts.T).T
            uv = proj[:, :2] / proj[:, 2:3]
            uv_list.append(uv)
            cam3d_mm_list.append(cam_pts)

        uv_seq = np.array(uv_list)
        cap = cv2.VideoCapture(str(aspset_root / f"videos/1e28/{seq_id}-{cam_name}.mkv"))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        x0, y0, crop_w, crop_h = compute_clip_crop(uv_seq, orig_w, orig_h, target_w, target_h, pad_ratio=0.45)
        clip_dir = FRAMES_DIR / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        for idx, fi in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, img = cap.read()
            assert ret, f"Failed reading {seq_id}-{cam_name} frame {fi}"
            resized, new_uv17, new_K = apply_crop_resize(img, uv_list[idx], K, x0, y0, crop_w, crop_h, target_w, target_h)
            fname = f"{clip_id}_f{idx:02d}.jpg"
            fpath = clip_dir / fname
            cv2.imwrite(str(fpath), resized, [cv2.IMWRITE_JPEG_QUALITY, 95])

            body12_2d = new_uv17[ASPSET_TO_BODY12]
            body12_3d = cam3d_mm_list[idx][ASPSET_TO_BODY12]
            bbox = bbox_from_kpts(new_uv17, target_w, target_h, pad=0.18)

            samples.append({
                "sample_id": f"{clip_id}_f{idx:02d}",
                "clip_id": clip_id,
                "frame_idx_in_clip": idx,
                "orig_frame_idx": fi,
                "timestamp_s": round((fi - start_f) / fps, 3),
                "dataset": "aspset510",
                "category": "video_outdoor_sports",
                "tag": tag,
                "has_3d": True,
                "has_coco17": False,
                "image_path": str(fpath),
                "width": target_w,
                "height": target_h,
                "bbox_xyxy": bbox,
                "K": new_K.tolist(),
                "gt_2d_body12": body12_2d.tolist(),
                "gt_vis_body12": [2] * 12,
                "gt_3d_body12_mm": body12_3d.tolist(),
                "gt_aspset_extra_2d": {
                    "head": new_uv17[13].tolist(),
                    "neck": new_uv17[14].tolist(),
                    "pelvis": new_uv17[16].tolist(),
                },
            })
        cap.release()
        print(f"Built ASPset-510 clip {clip_id}: {n_frames} frames, crop=({x0},{y0},{crop_w},{crop_h})")
    return samples


def build_anti_contamination(video_samples):
    """Create 10 geometrically transformed frames (horizontal flip + asymmetric crop + 12-15 deg rotation)
    with mathematically exact GT transformation (including left/right joint swapping on flip)."""
    pick_ids = [
        "aist_breakdance_inv_f02",
        "aist_breakdance_inv_f06",
        "aist_breakdance_inv_f09",
        "aist_ballet_leap_f03",
        "aist_ballet_leap_f08",
        "aist_krump_fast_f04",
        "aist_krump_fast_f09",
        "aspset_outdoor_jump_f04",
        "aspset_outdoor_jump_f08",
        "aspset_outdoor_stride_f05",
    ]
    by_id = {s["sample_id"]: s for s in video_samples}
    out_dir = FRAMES_DIR / "anti_contamination"
    out_dir.mkdir(parents=True, exist_ok=True)
    transformed = []

    for i, sid in enumerate(pick_ids):
        s = by_id[sid]
        img = cv2.imread(s["image_path"])
        h, w = img.shape[:2]
        pts12 = np.array(s["gt_2d_body12"], dtype=np.float64)

        # Step 1: Horizontal mirror flip + L/R joint swap
        img_f = cv2.flip(img, 1)
        pts12_f = pts12.copy()
        pts12_f[:, 0] = (w - 1.0) - pts12_f[:, 0]
        pts12_f = pts12_f[BODY12_FLIP_PERM]

        # Step 2: Rotate by +14 or -14 degrees around person centroid (keeps subject centered & in-bounds)
        angle = 14.0 if i % 2 == 0 else -14.0
        cx_p, cy_p = float(pts12_f[:, 0].mean()), float(pts12_f[:, 1].mean())
        M = cv2.getRotationMatrix2D((cx_p, cy_p), angle, 0.88)
        # shift slightly toward image center so all joints stay well inside bounds
        M[0, 2] += (w / 2.0 - cx_p) * 0.5
        M[1, 2] += (h / 2.0 - cy_p) * 0.5
        img_r = cv2.warpAffine(img_f, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 20))
        ones = np.ones((12, 1))
        pts12_r = (M @ np.hstack([pts12_f, ones]).T).T

        # Verify all joints stay inside image bounds
        assert (pts12_r[:, 0] >= 5).all() and (pts12_r[:, 0] <= w - 5).all(), f"OOB x for {sid}"
        assert (pts12_r[:, 1] >= 5).all() and (pts12_r[:, 1] <= h - 5).all(), f"OOB y for {sid}"

        new_id = f"anticontam_{i:02d}_{sid}"
        fpath = out_dir / f"{new_id}.jpg"
        cv2.imwrite(str(fpath), img_r, [cv2.IMWRITE_JPEG_QUALITY, 95])
        bbox = bbox_from_kpts(pts12_r, w, h, pad=0.18)

        transformed.append({
            "sample_id": new_id,
            "source_sample_id": sid,
            "clip_id": "anti_contamination",
            "frame_idx_in_clip": i,
            "dataset": s["dataset"] + "_transformed",
            "category": "anti_contamination",
            "tag": f"hflip_rot{int(angle)}",
            "has_3d": False,
            "has_coco17": False,
            "image_path": str(fpath),
            "width": w,
            "height": h,
            "bbox_xyxy": bbox,
            "gt_2d_body12": pts12_r.tolist(),
            "gt_vis_body12": [2] * 12,
        })
    print(f"Built {len(transformed)} anti-contamination transformed frames.")
    return transformed


def build_coco_hard():
    """Select 12 heavily occluded / crowded multi-person in-the-wild images from COCO val2017."""
    ann_path = ROOT / "data/coco/person_keypoints_val2017.json"
    if not ann_path.exists():
        print("COCO val2017 annotations not ready yet; skipping COCO hard slice for now.")
        return []

    with open(ann_path) as f:
        coco = json.load(f)

    imgs = {im["id"]: im for im in coco["images"]}
    by_img = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 0 and ann.get("num_keypoints", 0) >= 10:
            by_img.setdefault(ann["image_id"], []).append(ann)

    def iou(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[0] + b1[2], b2[0] + b2[2]), min(b1[1] + b1[3], b2[1] + b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a1 = b1[2] * b1[3]
        a2 = b2[2] * b2[3]
        return inter / (a1 + a2 - inter + 1e-9)

    candidates = []
    for img_id, anns in by_img.items():
        if len(anns) < 2:
            continue
        im = imgs[img_id]
        if im["width"] < 480 or im["height"] < 360:
            continue
        for idx, ann in enumerate(anns):
            kp = np.array(ann["keypoints"]).reshape(17, 3)
            body12 = kp[COCO17_TO_BODY12]
            n_labeled = int((body12[:, 2] > 0).sum())
            n_occluded = int((body12[:, 2] == 1).sum())
            if n_labeled < 10 or n_occluded < 2:
                continue
            bx, by, bw, bh = ann["bbox"]
            if bh < im["height"] * 0.35 or bw < 80:
                continue
            max_iou = max(iou(ann["bbox"], other["bbox"]) for j, other in enumerate(anns) if j != idx)
            if max_iou < 0.25:
                continue
            score = max_iou * 3.0 + n_occluded * 0.6 + min(len(anns), 6) * 0.3
            candidates.append((score, img_id, ann, max_iou, n_occluded, len(anns)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    # Pick 12 distinct images with varied occlusion/crowd
    picked = []
    seen_imgs = set()
    for item in candidates:
        score, img_id, ann, max_iou, n_occ, n_ppl = item
        if img_id in seen_imgs:
            continue
        seen_imgs.add(img_id)
        picked.append(item)
        if len(picked) >= 12:
            break

    out_dir = FRAMES_DIR / "coco_hard_occlusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i, (score, img_id, ann, max_iou, n_occ, n_ppl) in enumerate(picked):
        im = imgs[img_id]
        url = im["coco_url"]
        fpath = out_dir / f"coco_occ_{i:02d}_{img_id}.jpg"
        if not fpath.exists():
            urllib.request.urlretrieve(url, str(fpath))
        img = cv2.imread(str(fpath))
        h, w = img.shape[:2]
        kp = np.array(ann["keypoints"], dtype=np.float64).reshape(17, 3)
        body12 = kp[COCO17_TO_BODY12]
        bx, by, bw, bh = ann["bbox"]
        bbox_xyxy = [float(bx), float(by), float(bx + bw), float(by + bh)]

        samples.append({
            "sample_id": f"coco_occ_{i:02d}",
            "coco_image_id": img_id,
            "coco_ann_id": ann["id"],
            "clip_id": "coco_hard_occlusion",
            "frame_idx_in_clip": i,
            "dataset": "coco_val2017_hard",
            "category": "occlusion_multiperson",
            "tag": f"crowd{n_ppl}_iou{max_iou:.2f}_occ{n_occ}",
            "max_crowd_iou": round(float(max_iou), 3),
            "n_occluded_body12": n_occ,
            "n_people_in_img": n_ppl,
            "has_3d": False,
            "has_coco17": True,
            "image_path": str(fpath),
            "width": w,
            "height": h,
            "bbox_xyxy": bbox_xyxy,
            "coco_area": float(ann["area"]),
            "gt_2d_body12": body12[:, :2].tolist(),
            "gt_vis_body12": body12[:, 2].astype(int).tolist(),
            "gt_2d_coco17": kp[:, :2].tolist(),
            "gt_vis_coco17": kp[:, 2].astype(int).tolist(),
        })
    print(f"Built {len(samples)} COCO heavy-occlusion multi-person samples.")
    return samples


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    aist = build_aistpp_clips()
    aspset = build_aspset_clips()
    video_samples = aist + aspset
    anticontam = build_anti_contamination(video_samples)
    coco_hard = build_coco_hard()

    all_samples = video_samples + anticontam + coco_hard
    manifest = {
        "body12_names": BODY12_NAMES,
        "coco17_names": COCO17_NAMES,
        "n_total": len(all_samples),
        "counts_by_category": {
            cat: sum(1 for s in all_samples if s["category"] == cat)
            for cat in sorted(set(s["category"] for s in all_samples))
        },
        "samples": all_samples,
    }
    manifest_path = OUT_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest to {manifest_path}: {manifest['n_total']} total samples -> {manifest['counts_by_category']}")


if __name__ == "__main__":
    main()
