#!/usr/bin/env python3
"""
Comprehensive quantitative evaluation of GPT-6.3 Astra vs dedicated SOTA 2D/3D pose models.
Computes 2D (PCK-bbox, PCK-torso, OKS, Pixel Error, NME, L/R Swap Rate, Temporal MPJVE/Jitter),
3D (MPJPE, PA-MPJPE, Scale-fixed R-MPJPE, Depth-Ordering Accuracy, Bone-Length Error, 3D MPJVE),
Bootstrap 95% CIs, Per-Category & Per-Joint breakdowns, Anti-Contamination paired deltas,
Agentic vs Pure-Vision paired deltas, Latency/Token stats, and Failure-Case Rankings.
"""

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path("/data/xujinhao/projects/astra")
MANIFEST_PATH = ROOT / "data/benchmark/manifest.json"
PRED_DIR = ROOT / "outputs/predictions"
OUT_PATH = ROOT / "outputs/metrics_summary.json"

BODY12 = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

# Official COCO sigmas for BODY12 (indices 5..16 of COCO-17)
COCO_SIGMAS_12 = np.array([
    0.079, 0.079,  # shoulders
    0.072, 0.072,  # elbows
    0.062, 0.062,  # wrists
    0.107, 0.107,  # hips
    0.087, 0.087,  # knees
    0.089, 0.089,  # ankles
], dtype=np.float64)

LR_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
BONE_PAIRS = [
    (0, 2), (2, 4),  # L arm
    (1, 3), (3, 5),  # R arm
    (6, 8), (8, 10), # L leg
    (7, 9), (9, 11), # R leg
    (0, 1), (6, 7),  # shoulder width, hip width
]


def procrustes_align(pred, gt, allow_scale=True):
    """Align pred (J, 3) to gt (J, 3) via similarity (allow_scale=True) or rigid (False) transform."""
    mu_p = pred.mean(axis=0, keepdims=True)
    mu_g = gt.mean(axis=0, keepdims=True)
    P = pred - mu_p
    G = gt - mu_g
    denom = float(np.sum(P ** 2))
    if denom < 1e-8:
        return np.zeros_like(pred) + mu_g
    H = P.T @ G
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    scale = float(np.trace(R @ H) / denom) if allow_scale else 1.0
    return scale * (P @ R.T) + mu_g


def bootstrap_ci(values, n_boot=2000, seed=42):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    if len(arr) == 1:
        v = float(arr[0])
        return {"mean": round(v, 4), "ci_low": round(v, 4), "ci_high": round(v, 4), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_high": round(float(np.percentile(means, 97.5)), 4),
        "n": int(len(arr)),
    }


def eval_2d_frame(sample, pred_2d):
    gt = np.array(sample["gt_2d_body12"], dtype=np.float64)
    vis = np.array(sample["gt_vis_body12"], dtype=np.int32)
    pr = np.array(pred_2d, dtype=np.float64)

    valid = (vis > 0) & np.isfinite(gt).all(axis=1)
    if not np.isfinite(pr).all():
        # missed detection -> max penalty
        x1, y1, x2, y2 = sample["bbox_xyxy"]
        bdiag = math.hypot(x2 - x1, y2 - y1)
        return {
            "detected": False,
            "mean_px": float(bdiag),
            "median_px": float(bdiag),
            "nme_pct": 100.0,
            "pck_bbox_005": 0.0,
            "pck_bbox_010": 0.0,
            "pck_torso_020": 0.0,
            "oks": 0.0,
            "lr_swap_rate": 0.0,
            "per_joint_px": [float("nan")] * 12,
            "occ_mean_px": float("nan"),
            "occ_pck_bbox_010": float("nan"),
        }

    errs = np.linalg.norm(pr - gt, axis=1)
    x1, y1, x2, y2 = sample["bbox_xyxy"]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    bmax = max(bw, bh)
    bdiag = math.hypot(bw, bh)
    torso = float(np.linalg.norm(0.5 * (gt[0] + gt[1]) - 0.5 * (gt[6] + gt[7])))
    torso_ref = max(torso, 0.25 * bh)

    # COCO OKS
    area = float(sample.get("coco_area", 0.53 * bw * bh))
    d2 = errs[valid] ** 2
    vars_ = (COCO_SIGMAS_12[valid] * 2.0) ** 2
    oks_j = np.exp(-d2 / (2.0 * area * vars_ + 1e-9))
    oks = float(oks_j.mean()) if len(oks_j) > 0 else float("nan")

    # Left-right swap rate
    n_pairs_valid, n_swapped = 0, 0
    for li, ri in LR_PAIRS:
        if valid[li] and valid[ri]:
            n_pairs_valid += 1
            e_norm = errs[li] + errs[ri]
            e_swap = np.linalg.norm(pr[li] - gt[ri]) + np.linalg.norm(pr[ri] - gt[li])
            if e_norm > 30.0 and e_swap < 0.75 * e_norm:
                n_swapped += 1

    # Occluded-only joints (COCO vis==1)
    occ_mask = (vis == 1) & np.isfinite(gt).all(axis=1)
    occ_px = float(errs[occ_mask].mean()) if occ_mask.any() else float("nan")
    occ_pck10 = float((errs[occ_mask] <= 0.10 * bmax).mean() * 100.0) if occ_mask.any() else float("nan")

    per_j = [float(errs[j]) if valid[j] else float("nan") for j in range(12)]
    ev = errs[valid]
    return {
        "detected": True,
        "mean_px": float(ev.mean()),
        "median_px": float(np.median(ev)),
        "nme_pct": float(ev.mean() / bdiag * 100.0),
        "pck_bbox_005": float((ev <= 0.05 * bmax).mean() * 100.0),
        "pck_bbox_010": float((ev <= 0.10 * bmax).mean() * 100.0),
        "pck_torso_020": float((ev <= 0.20 * torso_ref).mean() * 100.0),
        "oks": float(oks * 100.0),
        "lr_swap_rate": float(n_swapped / max(n_pairs_valid, 1) * 100.0),
        "per_joint_px": per_j,
        "occ_mean_px": occ_px,
        "occ_pck_bbox_010": occ_pck10,
    }


def eval_3d_frame(sample, pred_3d_rel):
    gt3d = np.array(sample["gt_3d_body12_mm"], dtype=np.float64)
    gt_rel = gt3d - 0.5 * (gt3d[6] + gt3d[7])
    pr = np.array(pred_3d_rel, dtype=np.float64)
    if not np.isfinite(pr).all():
        return None
    pr_rel = pr - 0.5 * (pr[6] + pr[7])

    mpjpe = float(np.linalg.norm(pr_rel - gt_rel, axis=1).mean())
    pa = procrustes_align(pr_rel, gt_rel, allow_scale=True)
    pa_mpjpe = float(np.linalg.norm(pa - gt_rel, axis=1).mean())
    ra = procrustes_align(pr_rel, gt_rel, allow_scale=False)
    r_mpjpe = float(np.linalg.norm(ra - gt_rel, axis=1).mean())

    # Depth-ordering accuracy (Z axis, margin > 100mm)
    correct_ord, total_ord = 0, 0
    for i in range(12):
        for j in range(i + 1, 12):
            dz_gt = gt_rel[i, 2] - gt_rel[j, 2]
            if abs(dz_gt) > 100.0:
                total_ord += 1
                dz_pr = pr_rel[i, 2] - pr_rel[j, 2]
                if dz_gt * dz_pr > 0:
                    correct_ord += 1
    doa = float(correct_ord / total_ord * 100.0) if total_ord > 0 else float("nan")

    # Bone length relative error
    bl_errs = []
    for a, b in BONE_PAIRS:
        lg = np.linalg.norm(gt_rel[a] - gt_rel[b])
        lp = np.linalg.norm(pr_rel[a] - pr_rel[b])
        if lg > 50.0:
            bl_errs.append(abs(lp - lg) / lg * 100.0)
    bone_err_pct = float(np.mean(bl_errs))

    return {
        "mpjpe_mm": mpjpe,
        "pa_mpjpe_mm": pa_mpjpe,
        "r_mpjpe_mm": r_mpjpe,
        "depth_ordering_acc_pct": doa,
        "bone_length_err_pct": bone_err_pct,
        "per_joint_pa_mm": np.linalg.norm(pa - gt_rel, axis=1).tolist(),
    }


def eval_temporal(samples, pred_map):
    """Compute 2D & 3D velocity error (MPJVE) and acceleration jitter on continuous video clips."""
    by_clip = {}
    for s in samples:
        if s["has_3d"] and s["sample_id"] in pred_map:
            by_clip.setdefault(s["clip_id"], []).append(s)

    v2d_errs, acc2d_pred, acc2d_gt = [], [], []
    v3d_errs = []
    for cid, clist in sorted(by_clip.items()):
        clist.sort(key=lambda x: x["frame_idx_in_clip"])
        p2s, g2s = [], []
        p3s, g3s = [], []
        for s in clist:
            rec = pred_map[s["sample_id"]]
            p2 = np.array(rec["joints_2d_body12"], dtype=np.float64)
            g2 = np.array(s["gt_2d_body12"], dtype=np.float64)
            if not np.isfinite(p2).all():
                continue
            p2s.append(p2)
            g2s.append(g2)
            if "joints_3d_rel_pelvis_mm" in rec:
                p3 = np.array(rec["joints_3d_rel_pelvis_mm"], dtype=np.float64)
                if np.isfinite(p3).all():
                    p3 = p3 - 0.5 * (p3[6] + p3[7])
                    g3 = np.array(s["gt_3d_body12_mm"], dtype=np.float64)
                    g3 = g3 - 0.5 * (g3[6] + g3[7])
                    p3s.append(p3)
                    g3s.append(g3)
        if len(p2s) >= 3:
            P2, G2 = np.array(p2s), np.array(g2s)
            dv2 = np.linalg.norm(np.diff(P2, axis=0) - np.diff(G2, axis=0), axis=-1)
            v2d_errs.extend(dv2.mean(axis=-1).tolist())
            acc_p = np.linalg.norm(P2[2:] - 2 * P2[1:-1] + P2[:-2], axis=-1)
            acc_g = np.linalg.norm(G2[2:] - 2 * G2[1:-1] + G2[:-2], axis=-1)
            acc2d_pred.extend(acc_p.mean(axis=-1).tolist())
            acc2d_gt.extend(acc_g.mean(axis=-1).tolist())
        if len(p3s) >= 3:
            P3, G3 = np.array(p3s), np.array(g3s)
            dv3 = np.linalg.norm(np.diff(P3, axis=0) - np.diff(G3, axis=0), axis=-1)
            v3d_errs.extend(dv3.mean(axis=-1).tolist())

    return {
        "mpjve_2d_px": round(float(np.mean(v2d_errs)), 2) if v2d_errs else None,
        "jitter_acc_2d_px": round(float(np.mean(acc2d_pred)), 2) if acc2d_pred else None,
        "gt_acc_2d_px": round(float(np.mean(acc2d_gt)), 2) if acc2d_gt else None,
        "mpjve_3d_mm": round(float(np.mean(v3d_errs)), 1) if v3d_errs else None,
    }


def aggregate_2d(rows):
    if not rows:
        return {}
    per_j = np.array([r["per_joint_px"] for r in rows], dtype=np.float64)
    return {
        "n_frames": len(rows),
        "detection_rate_pct": round(float(np.mean([r["detected"] for r in rows]) * 100.0), 1),
        "mean_px": bootstrap_ci([r["mean_px"] for r in rows]),
        "median_px": round(float(np.nanmedian([r["median_px"] for r in rows])), 2),
        "nme_pct": bootstrap_ci([r["nme_pct"] for r in rows]),
        "pck_bbox_005": bootstrap_ci([r["pck_bbox_005"] for r in rows]),
        "pck_bbox_010": bootstrap_ci([r["pck_bbox_010"] for r in rows]),
        "pck_torso_020": bootstrap_ci([r["pck_torso_020"] for r in rows]),
        "oks": bootstrap_ci([r["oks"] for r in rows]),
        "lr_swap_rate_pct": round(float(np.nanmean([r["lr_swap_rate"] for r in rows])), 2),
        "per_joint_mean_px": {BODY12[j]: round(float(np.nanmean(per_j[:, j])), 2) for j in range(12)},
        "occluded_joints_mean_px": round(float(np.nanmean([r["occ_mean_px"] for r in rows])), 2) if any(np.isfinite(r["occ_mean_px"]) for r in rows) else None,
        "occluded_joints_pck_bbox_010": round(float(np.nanmean([r["occ_pck_bbox_010"] for r in rows])), 2) if any(np.isfinite(r["occ_pck_bbox_010"]) for r in rows) else None,
    }


def aggregate_3d(rows):
    if not rows:
        return {}
    per_j = np.array([r["per_joint_pa_mm"] for r in rows], dtype=np.float64)
    return {
        "n_frames": len(rows),
        "mpjpe_mm": bootstrap_ci([r["mpjpe_mm"] for r in rows]),
        "pa_mpjpe_mm": bootstrap_ci([r["pa_mpjpe_mm"] for r in rows]),
        "r_mpjpe_mm": bootstrap_ci([r["r_mpjpe_mm"] for r in rows]),
        "depth_ordering_acc_pct": bootstrap_ci([r["depth_ordering_acc_pct"] for r in rows]),
        "bone_length_err_pct": bootstrap_ci([r["bone_length_err_pct"] for r in rows]),
        "per_joint_pa_mm": {BODY12[j]: round(float(np.nanmean(per_j[:, j])), 1) for j in range(12)},
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    samples = manifest["samples"]
    by_id = {s["sample_id"]: s for s in samples}

    model_files = {
        "vitpose_huge": PRED_DIR / "vitpose_huge.json",
        "yolo11x_pose": PRED_DIR / "yolo11x_pose.json",
        "nlf_large": PRED_DIR / "nlf_large.json",
        "astra_pure_single": PRED_DIR / "astra_pure_single.json",
        "astra_pure_video": PRED_DIR / "astra_pure_video.json",
        "astra_agentic": PRED_DIR / "astra_agentic.json",
    }

    summary = {"models": {}, "paired_comparisons": {}, "per_sample_2d": {}, "per_sample_3d": {}}
    per_model_2d = {}
    per_model_3d = {}
    loaded_preds = {}

    for mname, path in model_files.items():
        if not path.exists():
            print(f"[SKIP] {mname} not found at {path}")
            continue
        raw = json.loads(path.read_text())
        preds = raw.get("predictions", {})
        loaded_preds[mname] = preds

        rows_2d_all = []
        rows_2d_by_cat = {}
        rows_2d_by_clip = {}
        rows_3d_all = []
        rows_3d_by_cat = {}
        rows_3d_by_clip = {}
        latencies = []
        tool_counts = []
        violations = []

        per_model_2d[mname] = {}
        per_model_3d[mname] = {}

        for s in samples:
            sid = s["sample_id"]
            if sid not in preds:
                continue
            rec = preds[sid]
            lat = rec.get("latency_s") or rec.get("latency_per_frame_s")
            if lat is not None:
                latencies.append(float(lat))
            if "tool_calls_count" in rec:
                tool_counts.append(int(rec["tool_calls_count"]))
            if rec.get("audit_violations"):
                violations.append((sid, rec["audit_violations"]))

            r2 = eval_2d_frame(s, rec["joints_2d_body12"])
            per_model_2d[mname][sid] = r2
            rows_2d_all.append(r2)
            rows_2d_by_cat.setdefault(s["category"], []).append(r2)
            rows_2d_by_clip.setdefault(s["clip_id"], []).append(r2)

            if s["has_3d"] and "joints_3d_rel_pelvis_mm" in rec:
                r3 = eval_3d_frame(s, rec["joints_3d_rel_pelvis_mm"])
                if r3 is not None:
                    per_model_3d[mname][sid] = r3
                    rows_3d_all.append(r3)
                    rows_3d_by_cat.setdefault(s["category"], []).append(r3)
                    rows_3d_by_clip.setdefault(s["clip_id"], []).append(r3)

        summary["models"][mname] = {
            "n_predicted": len(preds),
            "mean_latency_s": round(float(np.mean(latencies)), 3) if latencies else None,
            "total_tool_calls": int(sum(tool_counts)) if tool_counts else 0,
            "max_tool_calls": int(max(tool_counts)) if tool_counts else 0,
            "audit_violations": violations,
            "overall_2d": aggregate_2d(rows_2d_all),
            "by_category_2d": {k: aggregate_2d(v) for k, v in sorted(rows_2d_by_cat.items())},
            "by_clip_2d": {k: aggregate_2d(v) for k, v in sorted(rows_2d_by_clip.items())},
            "overall_3d": aggregate_3d(rows_3d_all) if rows_3d_all else None,
            "by_category_3d": {k: aggregate_3d(v) for k, v in sorted(rows_3d_by_cat.items())} if rows_3d_all else None,
            "by_clip_3d": {k: aggregate_3d(v) for k, v in sorted(rows_3d_by_clip.items())} if rows_3d_all else None,
            "temporal": eval_temporal(samples, preds),
        }

    # Paired comparisons
    # 1. Anti-contamination: original 10 frames vs transformed 10 frames
    ac_samples = [s for s in samples if s["category"] == "anti_contamination"]
    ac_comp = {}
    for mname in ["vitpose_huge", "yolo11x_pose", "nlf_large", "astra_pure_single"]:
        if mname not in per_model_2d:
            continue
        orig_rows, trans_rows = [], []
        for s in ac_samples:
            src_id = s["source_sample_id"]
            if src_id in per_model_2d[mname] and s["sample_id"] in per_model_2d[mname]:
                orig_rows.append(per_model_2d[mname][src_id])
                trans_rows.append(per_model_2d[mname][s["sample_id"]])
        if orig_rows:
            ac_comp[mname] = {
                "n_pairs": len(orig_rows),
                "orig_mean_px": round(float(np.mean([r["mean_px"] for r in orig_rows])), 2),
                "trans_mean_px": round(float(np.mean([r["mean_px"] for r in trans_rows])), 2),
                "orig_pck_bbox_010": round(float(np.mean([r["pck_bbox_010"] for r in orig_rows])), 1),
                "trans_pck_bbox_010": round(float(np.mean([r["pck_bbox_010"] for r in trans_rows])), 1),
                "orig_oks": round(float(np.mean([r["oks"] for r in orig_rows])), 1),
                "trans_oks": round(float(np.mean([r["oks"] for r in trans_rows])), 1),
            }
    summary["paired_comparisons"]["anti_contamination"] = ac_comp

    # 2. Pure Single vs Pure Video (paired on 60 video frames)
    if "astra_pure_single" in per_model_2d and "astra_pure_video" in per_model_2d:
        common = [s["sample_id"] for s in samples if s["has_3d"] and s["sample_id"] in per_model_2d["astra_pure_single"] and s["sample_id"] in per_model_2d["astra_pure_video"]]
        summary["paired_comparisons"]["single_vs_video_60f"] = {
            "n_common": len(common),
            "single_2d": aggregate_2d([per_model_2d["astra_pure_single"][sid] for sid in common]),
            "video_2d": aggregate_2d([per_model_2d["astra_pure_video"][sid] for sid in common]),
            "single_3d": aggregate_3d([per_model_3d["astra_pure_single"][sid] for sid in common if sid in per_model_3d["astra_pure_single"]]),
            "video_3d": aggregate_3d([per_model_3d["astra_pure_video"][sid] for sid in common if sid in per_model_3d["astra_pure_video"]]),
        }

    # 3. Pure Single vs Agentic Self-Check (paired on the 14 hardest frames)
    if "astra_pure_single" in per_model_2d and "astra_agentic" in per_model_2d:
        common = [sid for sid in per_model_2d["astra_agentic"] if sid in per_model_2d["astra_pure_single"]]
        summary["paired_comparisons"]["pure_vs_agentic"] = {
            "n_common": len(common),
            "sample_ids": common,
            "pure_2d": aggregate_2d([per_model_2d["astra_pure_single"][sid] for sid in common]),
            "agentic_2d": aggregate_2d([per_model_2d["astra_agentic"][sid] for sid in common]),
            "vitpose_on_same": aggregate_2d([per_model_2d["vitpose_huge"][sid] for sid in common if sid in per_model_2d.get("vitpose_huge", {})]),
            "per_sample": {
                sid: {
                    "pure_px": round(per_model_2d["astra_pure_single"][sid]["mean_px"], 2),
                    "agentic_px": round(per_model_2d["astra_agentic"][sid]["mean_px"], 2),
                    "vitpose_px": round(per_model_2d["vitpose_huge"][sid]["mean_px"], 2) if sid in per_model_2d.get("vitpose_huge", {}) else None,
                    "pure_oks": round(per_model_2d["astra_pure_single"][sid]["oks"], 1),
                    "agentic_oks": round(per_model_2d["astra_agentic"][sid]["oks"], 1),
                } for sid in common
            }
        }

    # 4. Failure ranking for Astra Pure Single (worst 10 and best 10 frames!)
    if "astra_pure_single" in per_model_2d:
        ranked = sorted(
            [
                {
                    "sample_id": sid,
                    "category": by_id[sid]["category"],
                    "clip_id": by_id[sid]["clip_id"],
                    "tag": by_id[sid]["tag"],
                    "astra_px": round(r["mean_px"], 2),
                    "astra_oks": round(r["oks"], 1),
                    "astra_lr_swap": round(r["lr_swap_rate"], 1),
                    "vitpose_px": round(per_model_2d["vitpose_huge"][sid]["mean_px"], 2) if sid in per_model_2d.get("vitpose_huge", {}) else None,
                    "yolo_px": round(per_model_2d["yolo11x_pose"][sid]["mean_px"], 2) if sid in per_model_2d.get("yolo11x_pose", {}) else None,
                    "nlf_px": round(per_model_2d["nlf_large"][sid]["mean_px"], 2) if sid in per_model_2d.get("nlf_large", {}) else None,
                }
                for sid, r in per_model_2d["astra_pure_single"].items()
            ],
            key=lambda x: x["astra_px"],
            reverse=True,
        )
        summary["astra_worst_10"] = ranked[:10]
        summary["astra_best_10"] = ranked[-10:][::-1]

    summary["per_sample_2d"] = per_model_2d
    summary["per_sample_3d"] = per_model_3d

    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Saved full evaluation summary to {OUT_PATH}\n")

    # Pretty console report
    print("=" * 105)
    print(f"{'Model':<20} | {'N':>3} | {'OKS':>6} | {'PCK@.1':>7} | {'PCK@.05':>7} | {'MeanPx':>7} | {'L/R Swp':>7} | {'MPJPE':>7} | {'PA-MPJPE':>8} | {'DOA%':>6} | {'Lat(s)':>6}")
    print("-" * 105)
    for mname, d in summary["models"].items():
        o2 = d["overall_2d"]
        o3 = d["overall_3d"] or {}
        mpjpe = f"{o3['mpjpe_mm']['mean']:.1f}" if o3 else "  -  "
        pampjpe = f"{o3['pa_mpjpe_mm']['mean']:.1f}" if o3 else "   -   "
        doa = f"{o3['depth_ordering_acc_pct']['mean']:.1f}" if o3 else "  - "
        print(
            f"{mname:<20} | {o2['n_frames']:>3} | {o2['oks']['mean']:>6.1f} | {o2['pck_bbox_010']['mean']:>6.1f}% | "
            f"{o2['pck_bbox_005']['mean']:>6.1f}% | {o2['mean_px']['mean']:>6.1f} | {o2['lr_swap_rate_pct']:>6.1f}% | "
            f"{mpjpe:>7} | {pampjpe:>8} | {doa:>6} | {d['mean_latency_s'] or 0:>6.2f}"
        )
    print("=" * 105)


if __name__ == "__main__":
    main()
