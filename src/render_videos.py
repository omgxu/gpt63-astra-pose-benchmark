#!/usr/bin/env python3
"""
Render studio-grade showcase MP4 videos for X (16:9, 1920x1080) and Xiaohongshu (9:16, 1080x1920):
  1. visuals/x_showcase_2d_sidebyside.mp4  — 3-column 2D comparison (GT MoCap | GPT-6.3 Astra Zero-Tools | ViTPose-Huge SOTA)
  2. visuals/x_showcase_3d_turntable.mp4   — 3D rotating skeleton comparison (RGB | GT vs Astra 3D | GT vs NLF-Large 3D SOTA)
  3. visuals/xhs_showcase_vertical.mp4     — 9:16 vertical Chinese showcase video with hook, 2D, 3D, failure cases & verdict
"""

import json
import math
from pathlib import Path

import cv2
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/data/xujinhao/projects/astra")
MANIFEST_PATH = ROOT / "data/benchmark/manifest.json"
PRED_DIR = ROOT / "outputs/predictions"
METRICS_PATH = ROOT / "outputs/metrics_summary.json"
VISUALS_DIR = ROOT / "visuals"

FONT_BOLD = "/data/xujinhao/projects/astra/.cache/fonts/NotoSansCJKsc-Bold.otf"
FONT_REG = "/data/xujinhao/projects/astra/.cache/fonts/NotoSansCJKsc-Regular.otf"

# BODY12 indices:
# 0:L_sho, 1:R_sho, 2:L_elb, 3:R_elb, 4:L_wri, 5:R_wri,
# 6:L_hip, 7:R_hip, 8:L_kne, 9:R_kne, 10:L_ank, 11:R_ank
BODY12_EDGES = [
    (0, 1), (0, 6), (1, 7), (6, 7),   # torso
    (0, 2), (2, 4),                   # left arm
    (1, 3), (3, 5),                   # right arm
    (6, 8), (8, 10),                  # left leg
    (7, 9), (9, 11),                  # right leg
]

# Palette (RGB)
BG_DARK = (13, 17, 23)
PANEL_BG = (22, 27, 34)
BORDER_COL = (48, 54, 61)
TEXT_MAIN = (240, 246, 252)
TEXT_MUTED = (139, 148, 158)

COL_GT = (16, 185, 129)       # Emerald green
COL_ASTRA = (249, 115, 22)    # Electric orange
COL_VITPOSE = (6, 182, 212)   # Cyan
COL_NLF = (56, 189, 248)      # Sky blue
COL_RED = (239, 68, 68)       # Alert red


def get_font(size, bold=True):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def draw_skeleton_cv2(img_rgb, pts2d, color_rgb, radius=5, thickness=3, alpha=1.0, gt_ghost=None):
    """Draw crisp anti-aliased skeleton on RGB numpy image."""
    out = img_rgb.copy()
    if gt_ghost is not None:
        g = np.asarray(gt_ghost, dtype=np.float64)
        overlay = out.copy()
        for a, b in BODY12_EDGES:
            if np.isfinite(g[a]).all() and np.isfinite(g[b]).all():
                cv2.line(overlay, (int(g[a, 0]), int(g[a, 1])), (int(g[b, 0]), int(g[b, 1])), COL_GT, max(1, thickness - 1), cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)

    p = np.asarray(pts2d, dtype=np.float64)
    layer = out.copy()
    for a, b in BODY12_EDGES:
        if np.isfinite(p[a]).all() and np.isfinite(p[b]).all():
            cv2.line(layer, (int(p[a, 0]), int(p[a, 1])), (int(p[b, 0]), int(p[b, 1])), color_rgb, thickness, cv2.LINE_AA)
    for j in range(len(p)):
        if np.isfinite(p[j]).all():
            cv2.circle(layer, (int(p[j, 0]), int(p[j, 1])), radius + 1, (15, 15, 20), -1, cv2.LINE_AA)
            cv2.circle(layer, (int(p[j, 0]), int(p[j, 1])), radius, color_rgb, -1, cv2.LINE_AA)
    if alpha < 1.0:
        out = cv2.addWeighted(layer, alpha, out, 1.0 - alpha, 0)
    else:
        out = layer
    return out


def crop_to_person_aspect(img_rgb, pts_list, bbox_xyxy, target_w, target_h, pad=0.45):
    """Zoom nicely around person bbox while keeping exact target aspect ratio, returning transformed image & pts."""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = x2 - x1, y2 - y1
    aspect = target_w / target_h
    ch = max(bh * (1.0 + 2 * pad), bw * (1.0 + 2 * pad) / aspect)
    cw = ch * aspect
    cw = min(cw, w)
    ch = min(ch, h)
    if cw / ch > aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    x0 = int(round(np.clip(cx - cw / 2.0, 0, w - cw)))
    y0 = int(round(np.clip(cy - ch / 2.0, 0, h - ch)))
    cw, ch = int(round(cw)), int(round(ch))
    crop = img_rgb[y0:y0 + ch, x0:x0 + cw]
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sx, sy = target_w / cw, target_h / ch
    new_pts = []
    for pts in pts_list:
        p = np.array(pts, dtype=np.float64).copy()
        p[:, 0] = (p[:, 0] - x0) * sx
        p[:, 1] = (p[:, 1] - y0) * sy
        new_pts.append(p)
    return resized, new_pts


def procrustes_align_3d(pred, gt):
    mu_p, mu_g = pred.mean(0, keepdims=True), gt.mean(0, keepdims=True)
    P, G = pred - mu_p, gt - mu_g
    denom = float(np.sum(P ** 2))
    if denom < 1e-8:
        return gt.copy()
    H = P.T @ G
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    scale = float(np.trace(R @ H) / denom)
    return scale * (P @ R.T) + mu_g


def render_3d_panel(gt_rel_mm, pred_rel_mm, pred_color_hex, title, elev, azim, width_px, height_px, align_pa=False):
    """Render a crisp dark-mode 3D skeleton overlay (GT green + Pred orange/cyan) to RGB numpy array."""
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#161b22")
    ax = fig.add_subplot(111, projection="3d", facecolor="#161b22")

    # Convert OpenCV (+X right, +Y down, +Z forward) to matplotlib (+X right, +Y depth, +Z up)
    def to_mpl(pts):
        p = np.array(pts, dtype=np.float64) / 1000.0  # meters
        return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])

    gt_m = to_mpl(gt_rel_mm)
    pr_use = procrustes_align_3d(np.array(pred_rel_mm), np.array(gt_rel_mm)) if align_pa else np.array(pred_rel_mm)
    pr_m = to_mpl(pr_use)

    for a, b in BODY12_EDGES:
        ax.plot([gt_m[a, 0], gt_m[b, 0]], [gt_m[a, 1], gt_m[b, 1]], [gt_m[a, 2], gt_m[b, 2]],
                color="#10b981", lw=3.5, alpha=0.85)
        ax.plot([pr_m[a, 0], pr_m[b, 0]], [pr_m[a, 1], pr_m[b, 1]], [pr_m[a, 2], pr_m[b, 2]],
                color=pred_color_hex, lw=3.0, alpha=0.95, linestyle="-")

    ax.scatter(gt_m[:, 0], gt_m[:, 1], gt_m[:, 2], color="#10b981", s=28, depthshade=False)
    ax.scatter(pr_m[:, 0], pr_m[:, 1], pr_m[:, 2], color=pred_color_hex, s=34, edgecolors="#0d1117", linewidths=0.7, depthshade=False)

    lim = 0.85
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.view_init(elev=elev, azim=azim)

    # Dark styling
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    ax.xaxis.pane.set_facecolor("#0d1117")
    ax.yaxis.pane.set_facecolor("#0d1117")
    ax.zaxis.pane.set_facecolor("#111827")
    ax.xaxis.pane.set_edgecolor("#30363d")
    ax.yaxis.pane.set_edgecolor("#30363d")
    ax.zaxis.pane.set_edgecolor("#30363d")
    ax.grid(True, color="#262c36", linewidth=0.6)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.tick_params(length=0)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def save_mp4(frames, out_path, fps=20):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        quality=None,
        ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    for fr in frames:
        writer.append_data(fr)
    writer.close()
    print(f"Saved {out_path} ({len(frames)} frames @ {fps}fps = {len(frames)/fps:.1f}s)")


def draw_pill(draw, xy, text, font, bg_col, text_col=TEXT_MAIN, pad_x=16, pad_y=8):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = xy
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=10, fill=bg_col)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=text_col)
    return tw + 2 * pad_x


def render_x_2d_video(manifest, preds, metrics):
    """1920x1080 16:9 3-column 2D comparison video for X/Twitter."""
    W, H = 1920, 1080
    fps = 20
    hold_per_frame = 4  # 5 fps playback of 5fps real motion -> 1.0x real-time speed!
    samples_by_id = {s["sample_id"]: s for s in manifest["samples"]}

    clips_spec = [
        ("aspset_outdoor_jump",   "01 / OUTDOOR SPORTS (ASPset-510 Optical MoCap)", "Fast Turn & Jump — Natural Outdoor Lighting"),
        ("aist_krump_fast",       "02 / HIGH-DYNAMIC DANCE (AIST++ Multi-View GT)", "Explosive Krump Motion — Oblique Camera View"),
        ("aspset_outdoor_stride", "03 / OUTDOOR SPORTS DRILL (ASPset-510 MoCap)",   "Astra Beats YOLO11x-Pose Zero-Shot"),
        ("aist_breakdance_inv",   "04 / EXTREME ACROBATICS (AIST++ Breakdance)",    "Upside-Down Floor Freeze — 0.0% Left/Right Swaps"),
    ]

    frames_out = []
    f_title = get_font(38, bold=True)
    f_sub = get_font(22, bold=False)
    f_card = get_font(24, bold=True)
    f_metric = get_font(21, bold=True)
    f_small = get_font(18, bold=False)
    f_hero = get_font(56, bold=True)

    # Opening Hook (2.2s)
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw.text((110, 260), "Can a General-Purpose LLM Beat Dedicated Pose Models?", font=f_hero, fill=TEXT_MAIN)
    draw.text((110, 350), "GPT-6.3 Astra (Zero Tools, Pure Vision)  vs  ViTPose-Huge & YOLO11x-Pose", font=get_font(34, True), fill=COL_ASTRA)
    draw.text((110, 440), "Evaluated against real optical & multi-view MoCap ground truth (ASPset-510 + AIST++ + COCO-Hard)", font=get_font(26, False), fill=TEXT_MUTED)
    draw_pill(draw, (110, 540), "100% Pure Visual Perception (0 Tool Calls)", get_font(24, True), (30, 58, 138))
    draw_pill(draw, (650, 540), "Same Target BBox & Exact MoCap GT", get_font(24, True), (6, 78, 59))
    draw_pill(draw, (1140, 540), "Full 2D + 3D + Failure Audit", get_font(24, True), (124, 45, 18))
    hook_arr = np.array(canvas)
    for _ in range(int(fps * 2.2)):
        frames_out.append(hook_arr)

    pw, ph = 590, 660
    xs = [45, 665, 1285]
    py = 175

    for clip_id, clip_title, clip_sub in clips_spec:
        clip_samples = [samples_by_id[f"{clip_id}_f{i:02d}"] for i in range(12)]
        # Play each clip twice (2.4s x 2 = 4.8s) so viewer can absorb all 3 panels!
        for loop_idx in range(2):
            for idx, s in enumerate(clip_samples):
                sid = s["sample_id"]
                img_bgr = cv2.imread(s["image_path"])
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                gt2d = s["gt_2d_body12"]
                astra2d = preds["astra_pure_video"][sid]["joints_2d_body12"]
                vit2d = preds["vitpose_huge"][sid]["joints_2d_body12"]

                crop_img, (gt_c, astra_c, vit_c) = crop_to_person_aspect(
                    img_rgb, [gt2d, astra2d, vit2d], s["bbox_xyxy"], pw, ph, pad=0.35
                )

                p_gt = draw_skeleton_cv2(crop_img, gt_c, COL_GT, radius=6, thickness=4)
                p_astra = draw_skeleton_cv2(crop_img, astra_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)
                p_vit = draw_skeleton_cv2(crop_img, vit_c, COL_VITPOSE, radius=6, thickness=4, gt_ghost=gt_c)

                canvas = Image.new("RGB", (W, H), BG_DARK)
                draw = ImageDraw.Draw(canvas)

                # Header
                draw.text((45, 30), clip_title, font=f_title, fill=TEXT_MAIN)
                draw.text((45, 82), f"{clip_sub}   |   Frame {idx+1:02d}/12 (t={s['timestamp_s']:.2f}s)", font=f_sub, fill=TEXT_MUTED)
                draw_pill(draw, (1560, 42), "ZERO TOOLS • PURE VISION", get_font(20, True), (154, 52, 18))

                # Panels
                m_a = metrics["per_sample_2d"]["astra_pure_video"][sid]
                m_v = metrics["per_sample_2d"]["vitpose_huge"][sid]
                m_y = metrics["per_sample_2d"]["yolo11x_pose"][sid]

                panel_meta = [
                    (p_gt,    "GROUND TRUTH (MoCap)",             COL_GT,      "Optical / Multi-View 3D->2D GT"),
                    (p_astra, "GPT-6.3 ASTRA (General LLM)",      COL_ASTRA,   f"Err: {m_a['mean_px']:.1f}px  |  OKS: {m_a['oks']:.1f}  |  Faint green = GT"),
                    (p_vit,   "ViTPose-Huge (Dedicated 2D SOTA)", COL_VITPOSE, f"Err: {m_v['mean_px']:.1f}px  |  OKS: {m_v['oks']:.1f}  |  Faint green = GT"),
                ]
                for pi, (arr, label, col, subtxt) in enumerate(panel_meta):
                    x = xs[pi]
                    draw.rounded_rectangle([x - 4, py - 46, x + pw + 4, py + ph + 52], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                    draw.rectangle([x, py - 42, x + pw, py - 36], fill=col)
                    draw.text((x + 12, py - 32), label, font=f_card, fill=col)
                    canvas.paste(Image.fromarray(arr), (x, py))
                    draw.text((x + 12, py + ph + 14), subtxt, font=f_metric, fill=TEXT_MAIN)

                # Bottom summary strip
                by = 925
                draw.rounded_rectangle([45, by, W - 45, H - 32], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                c_a = metrics["models"]["astra_pure_video"]["by_clip_2d"][clip_id]
                c_v = metrics["models"]["vitpose_huge"]["by_clip_2d"][clip_id]
                c_y = metrics["models"]["yolo11x_pose"]["by_clip_2d"][clip_id]
                summary_line = (
                    f"Clip Avg (12 frames)  —  "
                    f"GPT-6.3 Astra: OKS {c_a['oks']['mean']:.1f} ({c_a['mean_px']['mean']:.1f}px)    |    "
                    f"ViTPose-Huge: OKS {c_v['oks']['mean']:.1f} ({c_v['mean_px']['mean']:.1f}px)    |    "
                    f"YOLO11x-Pose: OKS {c_y['oks']['mean']:.1f} ({c_y['mean_px']['mean']:.1f}px)"
                )
                draw.text((75, by + 22), summary_line, font=get_font(23, True), fill=TEXT_MAIN)
                draw.text((75, by + 64), "960x720 broadcast crop • 12 universal anatomical body joints • Full audit logs: 0 shell/code/ML tools called", font=f_small, fill=TEXT_MUTED)

                fr_arr = np.array(canvas)
                for _ in range(hold_per_frame):
                    frames_out.append(fr_arr)

    save_mp4(frames_out, VISUALS_DIR / "x_showcase_2d_sidebyside.mp4", fps=fps)


def render_x_3d_turntable(manifest, preds, metrics):
    """1920x1080 16:9 rotating 3D skeleton comparison (RGB | GT vs Astra 3D | GT vs NLF-Large 3D SOTA)."""
    W, H = 1920, 1080
    fps = 20
    samples_by_id = {s["sample_id"]: s for s in manifest["samples"]}

    showcase_frames = [
        ("aspset_outdoor_stride_f05", "OUTDOOR SPORTS STRIDE (ASPset-510)", "Astra 3D hits 54mm PA-MPJPE & 96.6% Depth-Ordering Accuracy!"),
        ("aspset_outdoor_jump_f05",   "OUTDOOR JUMP & TURN (ASPset-510)",   "Full-Body 3D Spatial Reasoning From Monocular RGB Only"),
        ("aist_breakdance_inv_f04",   "UPSIDE-DOWN BREAKDANCE (AIST++)",     "Where Dedicated 3D SOTA (NLF-Large) Still Leads by ~2.5x"),
    ]

    frames_out = []
    f_title = get_font(36, True)
    f_sub = get_font(22, False)
    f_card = get_font(24, True)
    f_metric = get_font(21, True)

    pw, ph = 590, 650
    xs = [45, 665, 1285]
    py = 180

    n_rot = 60  # 3.0s smooth turntable per pose -> 9.0s x 2? Let's do 90 frames = 4.5s per pose (13.5s total, 240 deg sweep!)
    n_rot = 90

    for sid, title, subtitle in showcase_frames:
        s = samples_by_id[sid]
        img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
        gt2d = s["gt_2d_body12"]
        astra2d = preds["astra_pure_video"][sid]["joints_2d_body12"]
        crop_img, (gt_c, astra_c) = crop_to_person_aspect(img_rgb, [gt2d, astra2d], s["bbox_xyxy"], pw, ph, pad=0.35)
        p_rgb = draw_skeleton_cv2(crop_img, astra_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)

        gt3d = np.array(s["gt_3d_body12_mm"])
        gt_rel = gt3d - 0.5 * (gt3d[6] + gt3d[7])
        astra_rel = np.array(preds["astra_pure_video"][sid]["joints_3d_rel_pelvis_mm"])
        astra_rel = astra_rel - 0.5 * (astra_rel[6] + astra_rel[7])
        nlf_rel = np.array(preds["nlf_large"][sid]["joints_3d_rel_pelvis_mm"])
        nlf_rel = nlf_rel - 0.5 * (nlf_rel[6] + nlf_rel[7])

        m_a = metrics["per_sample_3d"]["astra_pure_video"][sid]
        m_n = metrics["per_sample_3d"]["nlf_large"][sid]

        for k in range(n_rot):
            azim = -75 + (k / n_rot) * 180.0
            elev = 16 + 6 * math.sin(k / n_rot * 2 * math.pi)
            p_3d_astra = render_3d_panel(gt_rel, astra_rel, "#f97316", "Astra 3D", elev, azim, pw, ph, align_pa=True)
            p_3d_nlf = render_3d_panel(gt_rel, nlf_rel, "#38bdf8", "NLF 3D", elev, azim, pw, ph, align_pa=True)

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw.text((45, 30), f"3D MONOCULAR POSE TEST  —  {title}", font=f_title, fill=TEXT_MAIN)
            draw.text((45, 80), f"{subtitle}   |   Camera Azimuth: {azim:+.0f}°", font=f_sub, fill=TEXT_MUTED)
            draw_pill(draw, (1480, 42), "GREEN = MoCap 3D GT", get_font(20, True), (6, 95, 70))

            panels = [
                (p_rgb,      "INPUT RGB + 2D OVERLAY",              COL_GT,    "Orange = Astra 2D  |  Green = MoCap GT"),
                (p_3d_astra, "GPT-6.3 ASTRA 3D (Zero Tools)",       COL_ASTRA, f"PA-MPJPE: {m_a['pa_mpjpe_mm']:.1f}mm  |  Depth Ord: {m_a['depth_ordering_acc_pct']:.0f}%"),
                (p_3d_nlf,   "NLF-Large (NeurIPS'24 3D SOTA)",      COL_NLF,   f"PA-MPJPE: {m_n['pa_mpjpe_mm']:.1f}mm  |  Depth Ord: {m_n['depth_ordering_acc_pct']:.0f}%"),
            ]
            for pi, (arr, label, col, sub) in enumerate(panels):
                x = xs[pi]
                draw.rounded_rectangle([x - 4, py - 46, x + pw + 4, py + ph + 52], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.rectangle([x, py - 42, x + pw, py - 36], fill=col)
                draw.text((x + 12, py - 32), label, font=f_card, fill=col)
                canvas.paste(Image.fromarray(arr), (x, py))
                draw.text((x + 12, py + ph + 14), sub, font=f_metric, fill=TEXT_MAIN)

            by = 925
            draw.rounded_rectangle([45, by, W - 45, H - 32], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
            o3_a = metrics["models"]["astra_pure_video"]["overall_3d"]
            o3_n = metrics["models"]["nlf_large"]["overall_3d"]
            draw.text((75, by + 22),
                      f"60-Frame 3D Video Avg  —  GPT-6.3 Astra: PA-MPJPE {o3_a['pa_mpjpe_mm']['mean']:.1f}mm, Depth Ordering {o3_a['depth_ordering_acc_pct']['mean']:.1f}%   |   "
                      f"NLF-Large 3D SOTA: PA-MPJPE {o3_n['pa_mpjpe_mm']['mean']:.1f}mm, Depth Ordering {o3_n['depth_ordering_acc_pct']['mean']:.1f}%",
                      font=get_font(22, True), fill=TEXT_MAIN)
            draw.text((75, by + 64), "3D skeletons shown after Procrustes rigid+scale alignment (PA-MPJPE); raw pelvis-aligned MPJPE: Astra 131.9mm vs NLF-Large 66.2mm",
                      font=get_font(18, False), fill=TEXT_MUTED)
            frames_out.append(np.array(canvas))

    save_mp4(frames_out, VISUALS_DIR / "x_showcase_3d_turntable.mp4", fps=fps)


def render_xhs_vertical_video(manifest, preds, metrics):
    """1080x1920 9:16 vertical Chinese showcase video tailored for Xiaohongshu."""
    W, H = 1080, 1920
    fps = 20
    samples_by_id = {s["sample_id"]: s for s in manifest["samples"]}
    frames_out = []

    # --- Segment 1: Hook (2.8s) ---
    s_hook = samples_by_id["aspset_outdoor_jump_f05"]
    img_h = cv2.cvtColor(cv2.imread(s_hook["image_path"]), cv2.COLOR_BGR2RGB)
    gt_h = s_hook["gt_2d_body12"]
    as_h = preds["astra_pure_video"]["aspset_outdoor_jump_f05"]["joints_2d_body12"]
    crop_h, (gt_hc, as_hc) = crop_to_person_aspect(img_h, [gt_h, as_h], s_hook["bbox_xyxy"], 960, 820, pad=0.35)
    hook_vis = draw_skeleton_cv2(crop_h, as_hc, COL_ASTRA, radius=8, thickness=5, gt_ghost=gt_hc)

    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_pill(draw, (60, 110), "硬核实测 • 真实动捕真值量化", get_font(28, True), (154, 52, 18))
    draw.text((60, 195), "GPT-6.3 Astra 做姿态估计", font=get_font(64, True), fill=TEXT_MAIN)
    draw.text((60, 285), "居然能硬刚专用 SOTA？", font=get_font(64, True), fill=COL_ASTRA)
    draw.text((60, 385), "0 工具纯视觉看图  vs  ViTPose-Huge / YOLO11x / NLF-3D", font=get_font(30, False), fill=TEXT_MUTED)
    canvas.paste(Image.fromarray(hook_vis), (60, 470))
    draw.rounded_rectangle([60, 1340, W - 60, 1740], radius=22, fill=PANEL_BG, outline=BORDER_COL, width=2)
    draw.text((100, 1380), "实测亮点先看结论：", font=get_font(34, True), fill=COL_GT)
    draw.text((100, 1445), "• 2D 视频姿态：误差仅 5~11px，多场景逼平/反超 YOLO11x", font=get_font(30, True), fill=TEXT_MAIN)
    draw.text((100, 1505), "• 倒立霹雳舞：0% 左右肢体反转，空间方向感惊人", font=get_font(30, True), fill=TEXT_MAIN)
    draw.text((100, 1565), "• 单目 3D 骨架：深度前后排序 88%~97% 正确", font=get_font(30, True), fill=TEXT_MAIN)
    draw.text((100, 1625), "• 真实局限：3D 精度差 2.5 倍、重遮挡会飘、速度慢 300 倍", font=get_font(30, False), fill=(252, 165, 165))
    hook_arr = np.array(canvas)
    for _ in range(int(fps * 2.8)):
        frames_out.append(hook_arr)

    # --- Segment 2: 2D Side-by-Side (3 dynamic clips: Outdoor Jump, Krump, Breakdance) ---
    xhs_2d_clips = [
        ("aspset_outdoor_jump",   "场景 1/3：户外体育运动（真实光学动捕真值）", "自然光转身跳跃 · 误差仅 5.8px！"),
        ("aist_krump_fast",       "场景 2/3：高动态街舞 Krump（斜角多视角真值）", "极速挥臂遮挡 · 误差仅 6.4px！"),
        ("aist_breakdance_inv",   "场景 3/3：倒立霹雳舞（极限非典型姿态）",     "全身倒置地板动作 · 左右肢体 0 错位！"),
    ]
    pw2, ph2 = 468, 600
    for clip_id, ctitle, csub in xhs_2d_clips:
        clip_samples = [samples_by_id[f"{clip_id}_f{i:02d}"] for i in range(12)]
        c_a = metrics["models"]["astra_pure_video"]["by_clip_2d"][clip_id]
        c_v = metrics["models"]["vitpose_huge"]["by_clip_2d"][clip_id]
        c_y = metrics["models"]["yolo11x_pose"]["by_clip_2d"][clip_id]
        for idx, s in enumerate(clip_samples):
            sid = s["sample_id"]
            img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
            gt2d = s["gt_2d_body12"]
            as2d = preds["astra_pure_video"][sid]["joints_2d_body12"]
            vp2d = preds["vitpose_huge"][sid]["joints_2d_body12"]

            crop_img, (gt_c, as_c, vp_c) = crop_to_person_aspect(img_rgb, [gt2d, as2d, vp2d], s["bbox_xyxy"], pw2, ph2, pad=0.35)
            p_as = draw_skeleton_cv2(crop_img, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)
            p_vp = draw_skeleton_cv2(crop_img, vp_c, COL_VITPOSE, radius=6, thickness=4, gt_ghost=gt_c)

            # Top big GT vs Astra close-up
            crop_big, (gt_b, as_b) = crop_to_person_aspect(img_rgb, [gt2d, as2d], s["bbox_xyxy"], 960, 560, pad=0.30)
            p_big = draw_skeleton_cv2(crop_big, gt_b, COL_GT, radius=5, thickness=3)
            p_big = draw_skeleton_cv2(p_big, as_b, COL_ASTRA, radius=6, thickness=3)

            m_a = metrics["per_sample_2d"]["astra_pure_video"][sid]
            m_v = metrics["per_sample_2d"]["vitpose_huge"][sid]

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw_pill(draw, (60, 75), "2D 姿态估计实测 • 纯视觉 0 工具", get_font(26, True), (30, 58, 138))
            draw.text((60, 145), ctitle, font=get_font(40, True), fill=TEXT_MAIN)
            draw.text((60, 205), f"{csub}  (第 {idx+1:02d}/12 帧)", font=get_font(28, False), fill=COL_ASTRA)

            # Top big overlay panel
            draw.rounded_rectangle([56, 265, W - 56, 875], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
            draw.text((76, 278), "真实动捕真值（绿） vs  GPT-6.3 Astra 预测（橙）直接叠画", font=get_font(26, True), fill=TEXT_MAIN)
            canvas.paste(Image.fromarray(p_big), (60, 315))

            # Bottom 2-column comparison
            y2 = 915
            for pi, (arr, lbl, col, stat) in enumerate([
                (p_as, "GPT-6.3 Astra (通用大模型)", COL_ASTRA, f"当前帧 {m_a['mean_px']:.1f}px | OKS {m_a['oks']:.1f}"),
                (p_vp, "ViTPose-Huge (专用SOTA)",   COL_VITPOSE, f"当前帧 {m_v['mean_px']:.1f}px | OKS {m_v['oks']:.1f}"),
            ]):
                x = 60 if pi == 0 else 552
                draw.rounded_rectangle([x - 4, y2 - 4, x + pw2 + 4, y2 + ph2 + 100], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.rectangle([x, y2, x + pw2, y2 + 6], fill=col)
                draw.text((x + 14, y2 + 14), lbl, font=get_font(25, True), fill=col)
                canvas.paste(Image.fromarray(arr), (x, y2 + 54))
                draw.text((x + 14, y2 + ph2 + 62), stat, font=get_font(23, True), fill=TEXT_MAIN)

            # Score bar at bottom
            draw.rounded_rectangle([60, 1650, W - 60, 1835], radius=18, fill=PANEL_BG, outline=BORDER_COL, width=2)
            draw.text((90, 1675), "本段 12 帧平均成绩（OKS 越高越好 / 像素误差越低越好）", font=get_font(25, False), fill=TEXT_MUTED)
            draw.text((90, 1722), f"Astra(0工具): OKS {c_a['oks']['mean']:.1f} ({c_a['mean_px']['mean']:.1f}px)", font=get_font(28, True), fill=COL_ASTRA)
            draw.text((90, 1768), f"ViTPose-H: {c_v['oks']['mean']:.1f} ({c_v['mean_px']['mean']:.1f}px)   |   YOLO11x: {c_y['oks']['mean']:.1f} ({c_y['mean_px']['mean']:.1f}px)",
                      font=get_font(26, True), fill=COL_VITPOSE)

            fr = np.array(canvas)
            for _ in range(4):  # 5fps = real-time
                frames_out.append(fr)

    # --- Segment 3: 3D Rotating Skeleton Comparison (6.0s across 2 poses) ---
    for sid, label_cn in [
        ("aspset_outdoor_stride_f05", "户外大步跑动：深度排序 96.6% 正确！"),
        ("aist_breakdance_inv_f04",   "倒立霹雳舞：复杂空间角度仍落后专用 3D 模型"),
    ]:
        s = samples_by_id[sid]
        img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
        crop_rgb, (gt_c, as_c) = crop_to_person_aspect(img_rgb, [s["gt_2d_body12"], preds["astra_pure_video"][sid]["joints_2d_body12"]], s["bbox_xyxy"], 960, 560, pad=0.35)
        p_rgb = draw_skeleton_cv2(crop_rgb, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)

        gt3d = np.array(s["gt_3d_body12_mm"])
        gt_rel = gt3d - 0.5 * (gt3d[6] + gt3d[7])
        as_rel = np.array(preds["astra_pure_video"][sid]["joints_3d_rel_pelvis_mm"])
        as_rel -= 0.5 * (as_rel[6] + as_rel[7])
        nl_rel = np.array(preds["nlf_large"][sid]["joints_3d_rel_pelvis_mm"])
        nl_rel -= 0.5 * (nl_rel[6] + nl_rel[7])

        m_a = metrics["per_sample_3d"]["astra_pure_video"][sid]
        m_n = metrics["per_sample_3d"]["nlf_large"][sid]

        n_rot = 65
        for k in range(n_rot):
            azim = -65 + (k / n_rot) * 160.0
            elev = 16 + 5 * math.sin(k / n_rot * 2 * math.pi)
            p_3a = render_3d_panel(gt_rel, as_rel, "#f97316", "Astra", elev, azim, 468, 560, align_pa=True)
            p_3n = render_3d_panel(gt_rel, nl_rel, "#38bdf8", "NLF", elev, azim, 468, 560, align_pa=True)

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw_pill(draw, (60, 75), "进阶测试：单目 3D 人体骨架估计", get_font(26, True), (6, 95, 70))
            draw.text((60, 145), "纯看 2D 画面，它真的懂三维空间吗？", font=get_font(44, True), fill=TEXT_MAIN)
            draw.text((60, 210), label_cn, font=get_font(28, False), fill=COL_ASTRA)

            canvas.paste(Image.fromarray(p_rgb), (60, 275))

            y3 = 885
            for pi, (arr, lbl, col, st1, st2) in enumerate([
                (p_3a, "GPT-6.3 Astra 3D (橙)", COL_ASTRA, f"PA-MPJPE: {m_a['pa_mpjpe_mm']:.1f} mm", f"深度前后排序: {m_a['depth_ordering_acc_pct']:.0f}%"),
                (p_3n, "NLF-Large SOTA (蓝)",   COL_NLF,   f"PA-MPJPE: {m_n['pa_mpjpe_mm']:.1f} mm", f"深度前后排序: {m_n['depth_ordering_acc_pct']:.0f}%"),
            ]):
                x = 60 if pi == 0 else 552
                draw.rounded_rectangle([x - 4, y3 - 4, x + 468 + 4, y3 + 675], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.rectangle([x, y3, x + 468, y3 + 6], fill=col)
                draw.text((x + 16, y3 + 16), f"{lbl} vs 真值(绿)", font=get_font(25, True), fill=col)
                canvas.paste(Image.fromarray(arr), (x, y3 + 56))
                draw.text((x + 16, y3 + 622), f"{st1}  |  {st2}", font=get_font(22, True), fill=TEXT_MAIN)

            draw.rounded_rectangle([60, 1615, W - 60, 1835], radius=18, fill=PANEL_BG, outline=BORDER_COL, width=2)
            o3_a = metrics["models"]["astra_pure_video"]["overall_3d"]
            o3_n = metrics["models"]["nlf_large"]["overall_3d"]
            draw.text((90, 1645), "60 帧真实动捕 3D 统计结论（绿=真实动捕，旋转视角对比）", font=get_font(26, True), fill=COL_GT)
            draw.text((90, 1700), f"GPT-6.3 Astra：PA-MPJPE {o3_a['pa_mpjpe_mm']['mean']:.1f}mm  |  深度排序 {o3_a['depth_ordering_acc_pct']['mean']:.1f}%", font=get_font(27, True), fill=COL_ASTRA)
            draw.text((90, 1755), f"NLF-Large 3D SOTA：PA-MPJPE {o3_n['pa_mpjpe_mm']['mean']:.1f}mm  |  深度排序 {o3_n['depth_ordering_acc_pct']['mean']:.1f}%", font=get_font(27, True), fill=COL_NLF)
            frames_out.append(np.array(canvas))

    # --- Segment 4: Honest Limitations & Final Takeaway Card (4.5s) ---
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_pill(draw, (60, 130), "如实报告 • 局限与结论", get_font(28, True), (153, 27, 27))
    draw.text((60, 220), "别只看惊艳，局限同样真实", font=get_font(56, True), fill=TEXT_MAIN)

    cards = [
        ("1. 速度慢 ~300 倍，无法实时", "YOLO11x 仅 44ms/帧，ViTPose 120ms/帧；\nAstra 多帧批处理仍需 ~14 秒/帧，适合离线精析而非实时追踪。", COL_RED),
        ("2. 3D 毫米级精度仍有 ~2.5 倍差距", "Astra 懂三维前后关系（深度排序 88%），但 3D 关节位置\nPA-MPJPE 约 92mm，距离专用 3D SOTA（37mm）仍有明显代差。", COL_ASTRA),
        ("3. 极端遮挡 / 极速模糊仍会漂移", "在多人重度交叠和完全遮挡关节上，通用大模型仍会出现\n局部估计偏移，不能完全替代工业级专用管线。", COL_ASTRA),
        ("一句话总结", "通用大模型的 2D 空间视觉已跨过“玩具期”——\n零样本零工具逼平专用姿态 SOTA，3D 也已初具几何直觉！", COL_GT),
    ]
    y = 350
    for title_c, body_c, col_c in cards:
        draw.rounded_rectangle([60, y, W - 60, y + 310], radius=22, fill=PANEL_BG, outline=col_c, width=3)
        draw.text((100, y + 34), title_c, font=get_font(38, True), fill=col_c)
        draw.text((100, y + 106), body_c, font=get_font(28, False), fill=TEXT_MAIN, spacing=14)
        y += 350

    end_arr = np.array(canvas)
    for _ in range(int(fps * 4.2)):
        frames_out.append(end_arr)

    save_mp4(frames_out, VISUALS_DIR / "xhs_showcase_vertical.mp4", fps=fps)


def main():
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    metrics = json.loads(METRICS_PATH.read_text())
    preds = {}
    for name in ["vitpose_huge", "yolo11x_pose", "nlf_large", "astra_pure_video", "astra_pure_single", "astra_agentic"]:
        p = PRED_DIR / f"{name}.json"
        if p.exists():
            preds[name] = json.loads(p.read_text())["predictions"]

    render_x_2d_video(manifest, preds, metrics)
    render_x_3d_turntable(manifest, preds, metrics)
    render_xhs_vertical_video(manifest, preds, metrics)


if __name__ == "__main__":
    main()
