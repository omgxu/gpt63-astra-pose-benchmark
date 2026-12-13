#!/usr/bin/env python3
"""
Run dedicated SOTA 2D and 3D human pose baselines locally on GPU:
  1. ViTPose-Plus-Huge (usyd-community/vitpose-plus-huge) — SOTA dedicated 2D Transformer (top-down with GT bbox)
  2. YOLO11x-Pose (yolo11x-pose.pt) — SOTA real-time industrial 2D pose detector (end-to-end, matched by bbox IoU)
  3. NLF-Large (nlf_l_multi_0.3.2.torchscript) — NeurIPS 2024 SOTA monocular 3D & 2D human pose model
     (evaluated with GT camera intrinsics K when available, or default 55-deg FoV otherwise, matched to target bbox)
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/xujinhao/projects/astra/.cache/hf")
os.environ.setdefault("TORCH_HOME", "/data/xujinhao/projects/astra/.cache/torch")
os.environ.setdefault("YOLO_CONFIG_DIR", "/data/xujinhao/projects/astra/.cache/ultralytics")

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation
from ultralytics import YOLO

ROOT = Path("/data/xujinhao/projects/astra")
MANIFEST_PATH = ROOT / "data/benchmark/manifest.json"
OUT_DIR = ROOT / "outputs/predictions"

COCO17_TO_BODY12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
# SMPL24: 0:pelv, 1:lhip, 2:rhip, 3:spi1, 4:lkne, 5:rkne, 6:spi2, 7:lank, 8:rank, 9:spi3, 10:ltoe, 11:rtoe,
#         12:neck, 13:lcla, 14:rcla, 15:head, 16:lsho, 17:rsho, 18:lelb, 19:relb, 20:lwri, 21:rwri, 22:lhan, 23:rhan
SMPL24_TO_BODY12 = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]


def bbox_iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def run_vitpose(samples, device="cuda"):
    print("\n=== Running ViTPose-Plus-Huge (2D SOTA, top-down) ===")
    model_id = "usyd-community/vitpose-plus-huge"
    processor = AutoProcessor.from_pretrained(model_id)
    model = VitPoseForPoseEstimation.from_pretrained(model_id).to(device).eval()

    results = {}
    t_total = 0.0
    for s in samples:
        img = Image.open(s["image_path"]).convert("RGB")
        x1, y1, x2, y2 = s["bbox_xyxy"]
        box_xywh = [x1, y1, x2 - x1, y2 - y1]

        t0 = time.time()
        inputs = processor(img, boxes=[[box_xywh]], return_tensors="pt").to(device)
        inputs["dataset_index"] = torch.tensor([0], device=device)  # COCO expert
        with torch.inference_mode():
            outputs = model(**inputs)
        pose_res = processor.post_process_pose_estimation(outputs, boxes=[[box_xywh]])
        dt = time.time() - t0
        t_total += dt

        kpts17 = np.array(pose_res[0][0]["keypoints"].cpu().numpy(), dtype=np.float64)  # (17, 2)
        scores17 = np.array(pose_res[0][0]["scores"].cpu().numpy(), dtype=np.float64)  # (17,)
        results[s["sample_id"]] = {
            "joints_2d_body12": kpts17[COCO17_TO_BODY12].tolist(),
            "scores_body12": scores17[COCO17_TO_BODY12].tolist(),
            "joints_2d_coco17": kpts17.tolist(),
            "scores_coco17": scores17.tolist(),
            "latency_s": round(dt, 4),
        }
    print(f"ViTPose-Plus-Huge done: {len(results)} samples in {t_total:.2f}s ({t_total/len(results)*1000:.1f} ms/frame)")
    return {"model": model_id, "mode": "top_down_gt_bbox", "predictions": results}


def run_yolo11x(samples, device="cuda"):
    print("\n=== Running YOLO11x-Pose (2D real-time SOTA, end-to-end) ===")
    weights_path = ROOT / "models/yolo/yolo11x-pose.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    model.to(device)

    results = {}
    t_total = 0.0
    n_missed = 0
    for s in samples:
        t0 = time.time()
        preds = model.predict(s["image_path"], verbose=False, conf=0.05, imgsz=960)
        dt = time.time() - t0
        t_total += dt

        r = preds[0]
        gt_box = s["bbox_xyxy"]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            n_missed += 1
            results[s["sample_id"]] = {
                "detected": False,
                "joints_2d_body12": [[float("nan"), float("nan")]] * 12,
                "joints_2d_coco17": [[float("nan"), float("nan")]] * 17,
                "latency_s": round(dt, 4),
            }
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        ious = [bbox_iou_xyxy(gt_box, b) for b in boxes]
        best_idx = int(np.argmax(ious))
        kpts17 = r.keypoints.xy[best_idx].cpu().numpy().astype(np.float64)
        conf17 = r.keypoints.conf[best_idx].cpu().numpy().astype(np.float64) if r.keypoints.conf is not None else np.ones(17)

        results[s["sample_id"]] = {
            "detected": True,
            "matched_iou": round(float(ious[best_idx]), 4),
            "joints_2d_body12": kpts17[COCO17_TO_BODY12].tolist(),
            "scores_body12": conf17[COCO17_TO_BODY12].tolist(),
            "joints_2d_coco17": kpts17.tolist(),
            "scores_coco17": conf17.tolist(),
            "latency_s": round(dt, 4),
        }
    print(f"YOLO11x-Pose done: {len(results)} samples ({n_missed} missed) in {t_total:.2f}s ({t_total/len(results)*1000:.1f} ms/frame)")
    return {"model": "yolo11x-pose", "mode": "end_to_end_matched_iou", "predictions": results}


def run_nlf(samples, device="cuda"):
    print("\n=== Running NLF-Large (NeurIPS 2024 3D + 2D SOTA) ===")
    model = torch.jit.load(str(ROOT / "models/nlf/nlf_l_multi_0.3.2.torchscript")).to(device).eval()

    results = {}
    t_total = 0.0
    n_missed = 0
    for s in samples:
        img = torchvision.io.read_image(s["image_path"]).to(device)
        gt_box = s["bbox_xyxy"]
        x1, y1, x2, y2 = gt_box
        extra_box = [torch.tensor([[x1, y1, x2 - x1, y2 - y1, 1.0]], dtype=torch.float32, device=device)]
        K = torch.tensor(s["K"], dtype=torch.float32, device=device).unsqueeze(0) if "K" in s else None

        t0 = time.time()
        with torch.inference_mode(), torch.device(device):
            if hasattr(model, "estimate_smpl_batched"):
                pred = model.estimate_smpl_batched(img.unsqueeze(0), extra_box, intrinsic_matrix=K)
            else:
                pred = model.detect_smpl_batched(
                    img.unsqueeze(0),
                    intrinsic_matrix=K,
                    extra_boxes=extra_box,
                    detector_threshold=0.2,
                )
        dt = time.time() - t0
        t_total += dt

        boxes = pred["boxes"][0].cpu().numpy()  # (N, 5) xywh + score
        if len(boxes) == 0:
            n_missed += 1
            results[s["sample_id"]] = {
                "detected": False,
                "joints_2d_body12": [[float("nan"), float("nan")]] * 12,
                "joints_3d_body12_mm": [[float("nan"), float("nan"), float("nan")]] * 12,
                "latency_s": round(dt, 4),
            }
            continue

        ious = [bbox_iou_xyxy(gt_box, [b[0], b[1], b[0] + b[2], b[1] + b[3]]) for b in boxes]
        best_idx = int(np.argmax(ious))
        j2d_24 = pred["joints2d_nonparam"][0][best_idx].cpu().numpy().astype(np.float64)
        j3d_24 = pred["joints3d_nonparam"][0][best_idx].cpu().numpy().astype(np.float64)
        p2d = j2d_24[SMPL24_TO_BODY12]
        p3d = j3d_24[SMPL24_TO_BODY12]
        pelvis = 0.5 * (p3d[6] + p3d[7])

        results[s["sample_id"]] = {
            "detected": True,
            "matched_iou": round(float(ious[best_idx]), 4),
            "joints_2d_body12": p2d.tolist(),
            "joints_3d_body12_mm": p3d.tolist(),
            "joints_3d_rel_pelvis_mm": (p3d - pelvis).tolist(),
            "latency_s": round(dt, 4),
        }
    print(f"NLF-Large done: {len(results)} samples ({n_missed} missed) in {t_total:.2f}s ({t_total/len(results)*1000:.1f} ms/frame)")
    return {"model": "nlf_l_multi_0.3.2", "mode": "3d_monocular_sota", "predictions": results}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    samples = manifest["samples"]
    print(f"Loaded manifest with {len(samples)} samples.")

    vit_res = run_vitpose(samples)
    with open(OUT_DIR / "vitpose_huge.json", "w") as f:
        json.dump(vit_res, f, indent=2)

    yolo_res = run_yolo11x(samples)
    with open(OUT_DIR / "yolo11x_pose.json", "w") as f:
        json.dump(yolo_res, f, indent=2)

    nlf_res = run_nlf(samples)
    with open(OUT_DIR / "nlf_large.json", "w") as f:
        json.dump(nlf_res, f, indent=2)

    print("\nAll 3 dedicated baselines saved to", OUT_DIR)


if __name__ == "__main__":
    main()
