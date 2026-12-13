#!/usr/bin/env python3
"""
Render silky-smooth, 100% RAW UN-INTERPOLATED 15fps showcase MP4 videos for X (16:9) & Xiaohongshu (9:16).
Every single video frame in the 2D motion segments is a genuine raw GPT-6.3 Astra prediction (0 tools, 0 interpolation).
"""

import json
import math
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw

from evaluate import eval_2d_frame, eval_3d_frame
from render_videos import (
    BG_DARK, PANEL_BG, BORDER_COL, TEXT_MAIN, TEXT_MUTED,
    COL_GT, COL_ASTRA, COL_VITPOSE, COL_NLF, COL_RED,
    get_font, draw_skeleton_cv2, crop_to_person_aspect,
    draw_pill, render_3d_panel,
)

ROOT = Path("/data/xujinhao/projects/astra")
DENSE_MANIFEST = ROOT / "data/benchmark_dense15/manifest.json"
DENSE_PRED_DIR = ROOT / "outputs/predictions_dense15"
MAIN_METRICS_PATH = ROOT / "outputs/metrics_summary.json"
VISUALS_DIR = ROOT / "visuals"


def save_mp4(frames, out_path, fps=15):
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


def compute_dense_metrics(manifest, preds):
    """Exact per-frame and per-clip metrics on all 72 dense 15fps frames."""
    per_sample_2d = {m: {} for m in preds}
    per_sample_3d = {m: {} for m in ("astra_pure_video", "nlf_large") if m in preds}
    by_clip_2d = {m: {} for m in preds}
    by_clip_3d = {m: {} for m in per_sample_3d}

    for s in manifest["samples"]:
        sid, cid = s["sample_id"], s["clip_id"]
        for m, pmap in preds.items():
            r2 = eval_2d_frame(s, pmap[sid]["joints_2d_body12"])
            per_sample_2d[m][sid] = r2
            by_clip_2d[m].setdefault(cid, []).append(r2)
            if m in per_sample_3d and "joints_3d_rel_pelvis_mm" in pmap[sid]:
                r3 = eval_3d_frame(s, pmap[sid]["joints_3d_rel_pelvis_mm"])
                if r3 is not None:
                    per_sample_3d[m][sid] = r3
                    by_clip_3d[m].setdefault(cid, []).append(r3)

    clip_summary_2d = {}
    for m, cmap in by_clip_2d.items():
        clip_summary_2d[m] = {
            cid: {
                "oks": float(np.mean([r["oks"] for r in rows])),
                "mean_px": float(np.mean([r["mean_px"] for r in rows])),
                "pck10": float(np.mean([r["pck_bbox_010"] for r in rows])),
                "lr_swap": float(np.mean([r["lr_swap_rate"] for r in rows])),
            } for cid, rows in cmap.items()
        }

    clip_summary_3d = {}
    for m, cmap in by_clip_3d.items():
        clip_summary_3d[m] = {
            cid: {
                "mpjpe": float(np.mean([r["mpjpe_mm"] for r in rows])),
                "pa_mpjpe": float(np.mean([r["pa_mpjpe_mm"] for r in rows])),
                "doa": float(np.mean([r["depth_ordering_acc_pct"] for r in rows])),
            } for cid, rows in cmap.items()
        }

    print("\n=== DENSE 15 FPS (72 RAW UN-INTERPOLATED FRAMES) METRICS ===")
    for cid in ["aspset_outdoor_jump", "aist_krump_fast", "aist_breakdance_inv"]:
        a = clip_summary_2d["astra_pure_video"][cid]
        v = clip_summary_2d["vitpose_huge"][cid]
        y = clip_summary_2d["yolo11x_pose"][cid]
        a3 = clip_summary_3d["astra_pure_video"][cid]
        n3 = clip_summary_3d["nlf_large"][cid]
        print(f"  {cid:<22} | Astra: OKS {a['oks']:4.1f} ({a['mean_px']:4.1f}px, LR {a['lr_swap']:.1f}%) | ViTPose: {v['oks']:4.1f} ({v['mean_px']:4.1f}px) | YOLO: {y['oks']:4.1f} ({y['mean_px']:4.1f}px) | 3D PA: Astra {a3['pa_mpjpe']:.1f}mm (DOA {a3['doa']:.1f}%) vs NLF {n3['pa_mpjpe']:.1f}mm")

    all_a2 = [r for rows in by_clip_2d["astra_pure_video"].values() for r in rows]
    all_v2 = [r for rows in by_clip_2d["vitpose_huge"].values() for r in rows]
    all_y2 = [r for rows in by_clip_2d["yolo11x_pose"].values() for r in rows]
    print(f"  OVERALL 72F DENSE     | Astra: OKS {np.mean([r['oks'] for r in all_a2]):.1f} ({np.mean([r['mean_px'] for r in all_a2]):.1f}px, PCK@.1 {np.mean([r['pck_bbox_010'] for r in all_a2]):.1f}%) | ViTPose: {np.mean([r['oks'] for r in all_v2]):.1f} ({np.mean([r['mean_px'] for r in all_v2]):.1f}px) | YOLO: {np.mean([r['oks'] for r in all_y2]):.1f} ({np.mean([r['mean_px'] for r in all_y2]):.1f}px)")

    out = {
        "per_sample_2d": per_sample_2d,
        "per_sample_3d": per_sample_3d,
        "clip_summary_2d": clip_summary_2d,
        "clip_summary_3d": clip_summary_3d,
    }
    (ROOT / "outputs/metrics_dense15.json").write_text(json.dumps(out, indent=2))
    return out


def render_x_2d_dense(manifest, preds, dmet):
    """1920x1080 native 15fps 3-column video (100% raw un-interpolated predictions per frame)."""
    W, H = 1920, 1080
    fps = 15
    by_id = {s["sample_id"]: s for s in manifest["samples"]}

    clips_spec = [
        ("aspset_outdoor_jump", "01 / OUTDOOR SPORTS JUMP (ASPset-510 Optical MoCap)", "15 fps Native Raw Predictions • Zero Interpolation • Zero Tools"),
        ("aist_krump_fast",     "02 / HIGH-DYNAMIC KRUMP (AIST++ Multi-View GT)",      "15 fps Native Raw Predictions • Oblique Camera View"),
        ("aist_breakdance_inv", "03 / UPSIDE-DOWN BREAKDANCE (AIST++ Floor Moves)",     "15 fps Native Raw Predictions • Extreme Acrobatics"),
    ]

    frames_out = []
    # 2.0s crisp opening hook
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw.text((110, 250), "Can a General-Purpose LLM Match Dedicated Pose SOTA?", font=get_font(54, True), fill=TEXT_MAIN)
    draw.text((110, 340), "GPT-6.3 Astra (Zero Tools, 15 FPS Raw Output)  vs  ViTPose-Huge & YOLO11x", font=get_font(33, True), fill=COL_ASTRA)
    draw.text((110, 430), "Every single frame below is a raw, un-interpolated GPT-6.3 Astra prediction vs real MoCap GT.", font=get_font(26, False), fill=TEXT_MUTED)
    draw_pill(draw, (110, 530), "100% Pure Vision (0 Tool Calls)", get_font(24, True), (30, 58, 138))
    draw_pill(draw, (575, 530), "15 FPS Raw Un-Interpolated", get_font(24, True), (6, 78, 59))
    draw_pill(draw, (1015, 530), "Real Optical & Multi-View MoCap GT", get_font(24, True), (124, 45, 18))
    hook_arr = np.array(canvas)
    for _ in range(int(fps * 2.0)):
        frames_out.append(hook_arr)

    pw, ph = 590, 660
    xs = [45, 665, 1285]
    py = 175

    for clip_id, clip_title, clip_sub in clips_spec:
        clip_samples = [by_id[f"{clip_id}_f{i:02d}"] for i in range(24)]
        c_a = dmet["clip_summary_2d"]["astra_pure_video"][clip_id]
        c_v = dmet["clip_summary_2d"]["vitpose_huge"][clip_id]
        c_y = dmet["clip_summary_2d"]["yolo11x_pose"][clip_id]

        # Pre-render the 24 unique frames, then play 2x (3.2s per clip) at native 15fps -> silky smooth!
        rendered_clip = []
        for idx, s in enumerate(clip_samples):
            sid = s["sample_id"]
            img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
            gt2d = s["gt_2d_body12"]
            as2d = preds["astra_pure_video"][sid]["joints_2d_body12"]
            vp2d = preds["vitpose_huge"][sid]["joints_2d_body12"]

            crop_img, (gt_c, as_c, vp_c) = crop_to_person_aspect(img_rgb, [gt2d, as2d, vp2d], s["bbox_xyxy"], pw, ph, pad=0.35)
            p_gt = draw_skeleton_cv2(crop_img, gt_c, COL_GT, radius=6, thickness=4)
            p_as = draw_skeleton_cv2(crop_img, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)
            p_vp = draw_skeleton_cv2(crop_img, vp_c, COL_VITPOSE, radius=6, thickness=4, gt_ghost=gt_c)

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw.text((45, 30), clip_title, font=get_font(38, True), fill=TEXT_MAIN)
            draw.text((45, 82), f"{clip_sub}   |   Frame {idx+1:02d}/24 (t={s['timestamp_s']:.2f}s)", font=get_font(22, False), fill=TEXT_MUTED)
            draw_pill(draw, (1475, 42), "15 FPS RAW • 0 TOOLS • 0 INTERP", get_font(19, True), (154, 52, 18))

            m_a = dmet["per_sample_2d"]["astra_pure_video"][sid]
            m_v = dmet["per_sample_2d"]["vitpose_huge"][sid]

            for pi, (arr, label, col, subtxt) in enumerate([
                (p_gt, "GROUND TRUTH (MoCap)",             COL_GT,      "Real Optical / Multi-View 3D->2D GT"),
                (p_as, "GPT-6.3 ASTRA (General LLM)",      COL_ASTRA,   f"Err: {m_a['mean_px']:.1f}px  |  OKS: {m_a['oks']:.1f}  |  Faint green = GT"),
                (p_vp, "ViTPose-Huge (Dedicated 2D SOTA)", COL_VITPOSE, f"Err: {m_v['mean_px']:.1f}px  |  OKS: {m_v['oks']:.1f}  |  Faint green = GT"),
            ]):
                x = xs[pi]
                draw.rounded_rectangle([x - 4, py - 46, x + pw + 4, py + ph + 52], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.rectangle([x, py - 42, x + pw, py - 36], fill=col)
                draw.text((x + 12, py - 32), label, font=get_font(24, True), fill=col)
                canvas.paste(Image.fromarray(arr), (x, py))
                draw.text((x + 12, py + ph + 14), subtxt, font=get_font(21, True), fill=TEXT_MAIN)

            by = 925
            draw.rounded_rectangle([45, by, W - 45, H - 32], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
            draw.text((75, by + 22),
                      f"Dense 24-Frame Avg  —  GPT-6.3 Astra: OKS {c_a['oks']:.1f} ({c_a['mean_px']:.1f}px)    |    "
                      f"ViTPose-Huge: OKS {c_v['oks']:.1f} ({c_v['mean_px']:.1f}px)    |    "
                      f"YOLO11x-Pose: OKS {c_y['oks']:.1f} ({c_y['mean_px']:.1f}px)",
                      font=get_font(23, True), fill=TEXT_MAIN)
            draw.text((75, by + 64), "Every single frame is a direct raw GPT-6.3 Astra prediction (zero temporal smoothing or interpolation) • Audit: 0 tool calls",
                      font=get_font(18, False), fill=TEXT_MUTED)
            rendered_clip.append(np.array(canvas))

        # Play smoothly twice (1.0x real-time x 2 loops = 3.2s)
        frames_out.extend(rendered_clip)
        frames_out.extend(rendered_clip)

    save_mp4(frames_out, VISUALS_DIR / "x_showcase_2d_sidebyside.mp4", fps=fps)


def render_x_3d_dense(manifest, preds, dmet, main_metrics):
    """1920x1080 15fps LIVE ANIMATED 3D motion comparison across all 3 dense clips (slowly orbiting camera while person moves!)."""
    W, H = 1920, 1080
    fps = 15
    by_id = {s["sample_id"]: s for s in manifest["samples"]}
    frames_out = []

    pw, ph = 590, 650
    xs = [45, 665, 1285]
    py = 180

    o3_a = main_metrics["models"]["astra_pure_video"]["overall_3d"]
    o3_n = main_metrics["models"]["nlf_large"]["overall_3d"]

    for clip_id, title, subtitle in [
        ("aspset_outdoor_jump", "LIVE 3D MOTION — OUTDOOR JUMP & SPIN (ASPset-510)", "15 fps Live Monocular 3D Skeletons While Camera Slowly Orbits"),
        ("aist_krump_fast",     "LIVE 3D MOTION — EXPLOSIVE KRUMP DANCE (AIST++)",   "15 fps Raw 3D Predictions (Orange) vs MoCap GT (Green) vs NLF-Large (Blue)"),
        ("aist_breakdance_inv", "LIVE 3D MOTION — UPSIDE-DOWN BREAKDANCE (AIST++)",  "Extreme 3D Acrobatics: Where Dedicated 3D SOTA Still Leads ~2.5x"),
    ]:
        clip_samples = [by_id[f"{clip_id}_f{i:02d}"] for i in range(24)]
        # Play 2 loops (48 frames = 3.2s per clip) while smoothly orbiting camera azimuth from -70 to +60 deg!
        for loop_i in range(2):
            for idx, s in enumerate(clip_samples):
                sid = s["sample_id"]
                step_global = loop_i * 24 + idx
                azim = -70.0 + (step_global / 48.0) * 130.0
                elev = 16.0 + 4.0 * math.sin(step_global / 48.0 * 2 * math.pi)

                img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
                crop_img, (gt_c, as_c) = crop_to_person_aspect(
                    img_rgb, [s["gt_2d_body12"], preds["astra_pure_video"][sid]["joints_2d_body12"]],
                    s["bbox_xyxy"], pw, ph, pad=0.35
                )
                p_rgb = draw_skeleton_cv2(crop_img, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)

                gt3d = np.array(s["gt_3d_body12_mm"])
                gt_rel = gt3d - 0.5 * (gt3d[6] + gt3d[7])
                as_rel = np.array(preds["astra_pure_video"][sid]["joints_3d_rel_pelvis_mm"])
                as_rel -= 0.5 * (as_rel[6] + as_rel[7])
                nl_rel = np.array(preds["nlf_large"][sid]["joints_3d_rel_pelvis_mm"])
                nl_rel -= 0.5 * (nl_rel[6] + nl_rel[7])

                p_3a = render_3d_panel(gt_rel, as_rel, "#f97316", "Astra 3D", elev, azim, pw, ph, align_pa=True)
                p_3n = render_3d_panel(gt_rel, nl_rel, "#38bdf8", "NLF 3D", elev, azim, pw, ph, align_pa=True)

                m_a = dmet["per_sample_3d"]["astra_pure_video"][sid]
                m_n = dmet["per_sample_3d"]["nlf_large"][sid]

                canvas = Image.new("RGB", (W, H), BG_DARK)
                draw = ImageDraw.Draw(canvas)
                draw.text((45, 30), title, font=get_font(35, True), fill=TEXT_MAIN)
                draw.text((45, 80), f"{subtitle}   |   Frame {idx+1:02d}/24  •  Orbit {azim:+.0f}°", font=get_font(21, False), fill=TEXT_MUTED)
                draw_pill(draw, (1480, 42), "GREEN = MoCap 3D GT", get_font(20, True), (6, 95, 70))

                for pi, (arr, label, col, sub) in enumerate([
                    (p_rgb, "INPUT RGB + 2D OVERLAY",         COL_GT,    "Orange = Astra 2D  |  Green = MoCap GT"),
                    (p_3a,  "GPT-6.3 ASTRA 3D (Zero Tools)",  COL_ASTRA, f"PA-MPJPE: {m_a['pa_mpjpe_mm']:.1f}mm  |  Depth Ord: {m_a['depth_ordering_acc_pct']:.0f}%"),
                    (p_3n,  "NLF-Large (NeurIPS'24 3D SOTA)", COL_NLF,   f"PA-MPJPE: {m_n['pa_mpjpe_mm']:.1f}mm  |  Depth Ord: {m_n['depth_ordering_acc_pct']:.0f}%"),
                ]):
                    x = xs[pi]
                    draw.rounded_rectangle([x - 4, py - 46, x + pw + 4, py + ph + 52], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                    draw.rectangle([x, py - 42, x + pw, py - 36], fill=col)
                    draw.text((x + 12, py - 32), label, font=get_font(24, True), fill=col)
                    canvas.paste(Image.fromarray(arr), (x, py))
                    draw.text((x + 12, py + ph + 14), sub, font=get_font(21, True), fill=TEXT_MAIN)

                by = 925
                draw.rounded_rectangle([45, by, W - 45, H - 32], radius=14, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.text((75, by + 22),
                          f"60-Frame Full Benchmark 3D Avg  —  GPT-6.3 Astra: PA-MPJPE {o3_a['pa_mpjpe_mm']['mean']:.1f}mm, Depth Ordering {o3_a['depth_ordering_acc_pct']['mean']:.1f}%   |   "
                          f"NLF-Large: PA-MPJPE {o3_n['pa_mpjpe_mm']['mean']:.1f}mm, Depth Ordering {o3_n['depth_ordering_acc_pct']['mean']:.1f}%",
                          font=get_font(21, True), fill=TEXT_MAIN)
                draw.text((75, by + 64), "15 fps live raw 3D motion (zero interpolation) • Procrustes-aligned view; raw pelvis-relative MPJPE: Astra 131.9mm vs NLF-Large 66.2mm",
                          font=get_font(18, False), fill=TEXT_MUTED)
                frames_out.append(np.array(canvas))

    save_mp4(frames_out, VISUALS_DIR / "x_showcase_3d_turntable.mp4", fps=fps)


def render_xhs_vertical_dense(manifest, preds, dmet, main_metrics):
    """1080x1920 silky-smooth 15fps vertical Chinese showcase video for Xiaohongshu (zero interpolation)."""
    W, H = 1080, 1920
    fps = 15
    by_id = {s["sample_id"]: s for s in manifest["samples"]}
    frames_out = []

    o3_a = main_metrics["models"]["astra_pure_video"]["overall_3d"]
    o3_n = main_metrics["models"]["nlf_large"]["overall_3d"]

    # --- Segment 1: Hook (2.4s) ---
    s_hook = by_id["aspset_outdoor_jump_f10"]
    img_h = cv2.cvtColor(cv2.imread(s_hook["image_path"]), cv2.COLOR_BGR2RGB)
    crop_h, (gt_hc, as_hc) = crop_to_person_aspect(
        img_h, [s_hook["gt_2d_body12"], preds["astra_pure_video"]["aspset_outdoor_jump_f10"]["joints_2d_body12"]],
        s_hook["bbox_xyxy"], 960, 820, pad=0.35
    )
    hook_vis = draw_skeleton_cv2(crop_h, as_hc, COL_ASTRA, radius=8, thickness=5, gt_ghost=gt_hc)

    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_pill(draw, (60, 110), "15fps 逐帧原生直出 • 零插值 • 0 工具", get_font(27, True), (154, 52, 18))
    draw.text((60, 195), "GPT-6.3 Astra 做姿态估计", font=get_font(64, True), fill=TEXT_MAIN)
    draw.text((60, 285), "居然能硬刚专用 SOTA？", font=get_font(64, True), fill=COL_ASTRA)
    draw.text((60, 385), "真实动捕真值对比 ViTPose-Huge / YOLO11x / NLF-3D", font=get_font(30, False), fill=TEXT_MUTED)
    canvas.paste(Image.fromarray(hook_vis), (60, 470))
    draw.rounded_rectangle([60, 1340, W - 60, 1740], radius=22, fill=PANEL_BG, outline=BORDER_COL, width=2)
    draw.text((100, 1380), "82 帧全量实测先看结论：", font=get_font(34, True), fill=COL_GT)
    draw.text((100, 1445), "• 2D 视频姿态：OKS 92.4，户外运动直接反超 YOLO11x", font=get_font(29, True), fill=TEXT_MAIN)
    draw.text((100, 1505), "• 倒立霹雳舞：0% 左右肢体反转，空间方向感惊人", font=get_font(29, True), fill=TEXT_MAIN)
    draw.text((100, 1565), "• 单目 3D 骨架：深度前后排序 87.9% 正确（最高 96.6%）", font=get_font(29, True), fill=TEXT_MAIN)
    draw.text((100, 1625), "• 真实局限：3D 精度差 2.5 倍、重遮挡会飘、速度慢 300 倍", font=get_font(28, False), fill=(252, 165, 165))
    hook_arr = np.array(canvas)
    for _ in range(int(fps * 2.4)):
        frames_out.append(hook_arr)

    # --- Segment 2: Smooth 15fps 2D Side-by-Side (3 hero clips x 2 loops = 9.6s total) ---
    pw2, ph2 = 468, 600
    for clip_id, ctitle, csub in [
        ("aspset_outdoor_jump", "场景 1/3：户外体育跳跃（真实光学动捕）", "15fps 逐帧原始预测 · 零插值"),
        ("aist_krump_fast",     "场景 2/3：高动态街舞 Krump（斜角机位）", "15fps 极速挥臂遮挡 · 流畅锁点"),
        ("aist_breakdance_inv", "场景 3/3：倒立霹雳舞（极限地板动作）",   "15fps 全身倒置 · 左右肢体不反转"),
    ]:
        clip_samples = [by_id[f"{clip_id}_f{i:02d}"] for i in range(24)]
        c_a = dmet["clip_summary_2d"]["astra_pure_video"][clip_id]
        c_v = dmet["clip_summary_2d"]["vitpose_huge"][clip_id]
        c_y = dmet["clip_summary_2d"]["yolo11x_pose"][clip_id]

        rendered_24 = []
        for idx, s in enumerate(clip_samples):
            sid = s["sample_id"]
            img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
            gt2d = s["gt_2d_body12"]
            as2d = preds["astra_pure_video"][sid]["joints_2d_body12"]
            vp2d = preds["vitpose_huge"][sid]["joints_2d_body12"]

            crop_img, (gt_c, as_c, vp_c) = crop_to_person_aspect(img_rgb, [gt2d, as2d, vp2d], s["bbox_xyxy"], pw2, ph2, pad=0.35)
            p_as = draw_skeleton_cv2(crop_img, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)
            p_vp = draw_skeleton_cv2(crop_img, vp_c, COL_VITPOSE, radius=6, thickness=4, gt_ghost=gt_c)

            crop_big, (gt_b, as_b) = crop_to_person_aspect(img_rgb, [gt2d, as2d], s["bbox_xyxy"], 960, 560, pad=0.30)
            p_big = draw_skeleton_cv2(crop_big, gt_b, COL_GT, radius=5, thickness=3)
            p_big = draw_skeleton_cv2(p_big, as_b, COL_ASTRA, radius=6, thickness=3)

            m_a = dmet["per_sample_2d"]["astra_pure_video"][sid]
            m_v = dmet["per_sample_2d"]["vitpose_huge"][sid]

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw_pill(draw, (60, 75), "2D 姿态实测 • 15fps 逐帧原始直出（无插值）", get_font(25, True), (30, 58, 138))
            draw.text((60, 145), ctitle, font=get_font(40, True), fill=TEXT_MAIN)
            draw.text((60, 205), f"{csub}  (第 {idx+1:02d}/24 帧)", font=get_font(27, False), fill=COL_ASTRA)

            draw.rounded_rectangle([56, 265, W - 56, 875], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
            draw.text((76, 278), "真实动捕真值（绿） vs  GPT-6.3 Astra 预测（橙）直接叠画", font=get_font(26, True), fill=TEXT_MAIN)
            canvas.paste(Image.fromarray(p_big), (60, 315))

            y2 = 915
            for pi, (arr, lbl, col, stat) in enumerate([
                (p_as, "GPT-6.3 Astra (通用大模型)", COL_ASTRA,   f"当前帧 {m_a['mean_px']:.1f}px | OKS {m_a['oks']:.1f}"),
                (p_vp, "ViTPose-Huge (专用SOTA)",   COL_VITPOSE, f"当前帧 {m_v['mean_px']:.1f}px | OKS {m_v['oks']:.1f}"),
            ]):
                x = 60 if pi == 0 else 552
                draw.rounded_rectangle([x - 4, y2 - 4, x + pw2 + 4, y2 + ph2 + 100], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.rectangle([x, y2, x + pw2, y2 + 6], fill=col)
                draw.text((x + 14, y2 + 14), lbl, font=get_font(25, True), fill=col)
                canvas.paste(Image.fromarray(arr), (x, y2 + 54))
                draw.text((x + 14, y2 + ph2 + 62), stat, font=get_font(23, True), fill=TEXT_MAIN)

            draw.rounded_rectangle([60, 1650, W - 60, 1835], radius=18, fill=PANEL_BG, outline=BORDER_COL, width=2)
            draw.text((90, 1675), "本段 24 帧 (15fps) 实测均值（无平滑、0 工具）", font=get_font(25, False), fill=TEXT_MUTED)
            draw.text((90, 1722), f"Astra(0工具): OKS {c_a['oks']:.1f} ({c_a['mean_px']:.1f}px)", font=get_font(28, True), fill=COL_ASTRA)
            draw.text((90, 1768), f"ViTPose-H: {c_v['oks']:.1f} ({c_v['mean_px']:.1f}px)   |   YOLO11x: {c_y['oks']:.1f} ({c_y['mean_px']:.1f}px)",
                      font=get_font(26, True), fill=COL_VITPOSE)
            rendered_24.append(np.array(canvas))

        frames_out.extend(rendered_24)
        frames_out.extend(rendered_24)

    # --- Segment 3: Live Animated 15fps 3D Motion (Outdoor Jump + Breakdance, 6.4s total) ---
    for clip_id, label_cn in [
        ("aspset_outdoor_jump", "实时动态 3D 骨架：户外转身跳跃（镜头缓慢环绕）"),
        ("aist_breakdance_inv", "实时动态 3D 骨架：倒立霹雳舞（复杂旋转仍落后专用 3D）"),
    ]:
        clip_samples = [by_id[f"{clip_id}_f{i:02d}"] for i in range(24)]
        for loop_i in range(2):
            for idx, s in enumerate(clip_samples):
                sid = s["sample_id"]
                sg = loop_i * 24 + idx
                azim = -65.0 + (sg / 48.0) * 130.0
                elev = 16.0 + 4.0 * math.sin(sg / 48.0 * 2 * math.pi)

                img_rgb = cv2.cvtColor(cv2.imread(s["image_path"]), cv2.COLOR_BGR2RGB)
                crop_rgb, (gt_c, as_c) = crop_to_person_aspect(
                    img_rgb, [s["gt_2d_body12"], preds["astra_pure_video"][sid]["joints_2d_body12"]],
                    s["bbox_xyxy"], 960, 560, pad=0.35
                )
                p_rgb = draw_skeleton_cv2(crop_rgb, as_c, COL_ASTRA, radius=6, thickness=4, gt_ghost=gt_c)

                gt3d = np.array(s["gt_3d_body12_mm"])
                gt_rel = gt3d - 0.5 * (gt3d[6] + gt3d[7])
                as_rel = np.array(preds["astra_pure_video"][sid]["joints_3d_rel_pelvis_mm"])
                as_rel -= 0.5 * (as_rel[6] + as_rel[7])
                nl_rel = np.array(preds["nlf_large"][sid]["joints_3d_rel_pelvis_mm"])
                nl_rel -= 0.5 * (nl_rel[6] + nl_rel[7])

                p_3a = render_3d_panel(gt_rel, as_rel, "#f97316", "Astra", elev, azim, 468, 560, align_pa=True)
                p_3n = render_3d_panel(gt_rel, nl_rel, "#38bdf8", "NLF", elev, azim, 468, 560, align_pa=True)

                m_a = dmet["per_sample_3d"]["astra_pure_video"][sid]
                m_n = dmet["per_sample_3d"]["nlf_large"][sid]

                canvas = Image.new("RGB", (W, H), BG_DARK)
                draw = ImageDraw.Draw(canvas)
                draw_pill(draw, (60, 75), "进阶测试：15fps 动态单目 3D 骨架", get_font(26, True), (6, 95, 70))
                draw.text((60, 145), "纯看 2D 视频，它真的懂三维空间吗？", font=get_font(44, True), fill=TEXT_MAIN)
                draw.text((60, 210), label_cn, font=get_font(27, False), fill=COL_ASTRA)

                canvas.paste(Image.fromarray(p_rgb), (60, 275))

                y3 = 885
                for pi, (arr, lbl, col, st1, st2) in enumerate([
                    (p_3a, "GPT-6.3 Astra 3D (橙)", COL_ASTRA, f"PA-MPJPE: {m_a['pa_mpjpe_mm']:.1f} mm", f"深度排序: {m_a['depth_ordering_acc_pct']:.0f}%"),
                    (p_3n, "NLF-Large SOTA (蓝)",   COL_NLF,   f"PA-MPJPE: {m_n['pa_mpjpe_mm']:.1f} mm", f"深度排序: {m_n['depth_ordering_acc_pct']:.0f}%"),
                ]):
                    x = 60 if pi == 0 else 552
                    draw.rounded_rectangle([x - 4, y3 - 4, x + 468 + 4, y3 + 675], radius=16, fill=PANEL_BG, outline=BORDER_COL, width=2)
                    draw.rectangle([x, y3, x + 468, y3 + 6], fill=col)
                    draw.text((x + 16, y3 + 16), f"{lbl} vs 真值(绿)", font=get_font(25, True), fill=col)
                    canvas.paste(Image.fromarray(arr), (x, y3 + 56))
                    draw.text((x + 16, y3 + 622), f"{st1}  |  {st2}", font=get_font(22, True), fill=TEXT_MAIN)

                draw.rounded_rectangle([60, 1615, W - 60, 1835], radius=18, fill=PANEL_BG, outline=BORDER_COL, width=2)
                draw.text((90, 1645), "全量 60 帧真实动捕 3D 统计结论（绿=真实动捕）", font=get_font(26, True), fill=COL_GT)
                draw.text((90, 1700), f"GPT-6.3 Astra：PA-MPJPE {o3_a['pa_mpjpe_mm']['mean']:.1f}mm  |  深度排序 {o3_a['depth_ordering_acc_pct']['mean']:.1f}%", font=get_font(26, True), fill=COL_ASTRA)
                draw.text((90, 1755), f"NLF-Large 3D SOTA：PA-MPJPE {o3_n['pa_mpjpe_mm']['mean']:.1f}mm  |  深度排序 {o3_n['depth_ordering_acc_pct']['mean']:.1f}%", font=get_font(26, True), fill=COL_NLF)
                frames_out.append(np.array(canvas))

    # --- Segment 4: Honest Limitations & Final Takeaway Card (3.6s) ---
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_pill(draw, (60, 130), "如实报告 • 局限与结论", get_font(28, True), (153, 27, 27))
    draw.text((60, 220), "别只看惊艳，局限同样真实", font=get_font(56, True), fill=TEXT_MAIN)

    cards = [
        ("1. 速度慢 ~300 倍，无法实时", "YOLO11x 仅 44ms/帧，ViTPose 120ms/帧；\nAstra 多帧批处理仍需 ~14 秒/帧，适合离线精析而非实时追踪。", COL_RED),
        ("2. 3D 毫米级精度仍有 ~2.5 倍差距", "Astra 懂三维前后关系（深度排序 88%），但 3D 关节位置\nPA-MPJPE 约 92mm，距离专用 3D SOTA（37mm）仍有明显代差。", COL_ASTRA),
        ("3. 极端遮挡 / 拥挤多人仍会漂移", "在 COCO 重度多人交叠样本上（OKS 35.9 vs ViTPose 47.5），\n容易把旁边人的肢体认成目标，暂无法替代工业级专用管线。", COL_ASTRA),
        ("一句话总结", "通用大模型的 2D 空间视觉已跨过“玩具期”——\n零工具 15fps 逐帧直出逼平专用 SOTA，3D 也已初具几何直觉！", COL_GT),
    ]
    y = 350
    for title_c, body_c, col_c in cards:
        draw.rounded_rectangle([60, y, W - 60, y + 310], radius=22, fill=PANEL_BG, outline=col_c, width=3)
        draw.text((100, y + 34), title_c, font=get_font(38, True), fill=col_c)
        draw.text((100, y + 106), body_c, font=get_font(28, False), fill=TEXT_MAIN, spacing=14)
        y += 350

    end_arr = np.array(canvas)
    for _ in range(int(fps * 3.6)):
        frames_out.append(end_arr)

    save_mp4(frames_out, VISUALS_DIR / "xhs_showcase_vertical.mp4", fps=fps)


def main():
    manifest = json.loads(DENSE_MANIFEST.read_text())
    main_metrics = json.loads(MAIN_METRICS_PATH.read_text())
    preds = {}
    for name in ["vitpose_huge", "yolo11x_pose", "nlf_large", "astra_pure_video"]:
        preds[name] = json.loads((DENSE_PRED_DIR / f"{name}.json").read_text())["predictions"]

    dmet = compute_dense_metrics(manifest, preds)
    render_x_2d_dense(manifest, preds, dmet)
    render_x_3d_dense(manifest, preds, dmet, main_metrics)
    render_xhs_vertical_dense(manifest, preds, dmet, main_metrics)


if __name__ == "__main__":
    main()
