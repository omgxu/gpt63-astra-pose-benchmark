# GPT-6.3 Astra Human Pose Estimation Benchmark (2D + 3D + Audit)

> **Can a general-purpose frontier VLM (`gpt-6.3-astra`), operating with ZERO tools, ZERO code, and ZERO pose-specific training, rival dedicated human pose SOTA?**
>
> **中文简介：** 零工具、零代码、纯视觉直出！使用真实光学/多视角动捕真值（ASPset-510 + AIST++ + COCO-Hard），系统评测 **GPT-6.3 Astra** 在 2D/3D 人体姿态估计上的真实上限与硬伤，同台对比 **ViTPose-Plus-Huge**、**YOLO11x-Pose** 与 **NLF-Large (NeurIPS'24 3D SOTA)**，并附完整 0 工具调用 JSONL 审计日志与 60fps Remotion + Three.js 可视化视频工程源码。

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-82_GT_Frames_%2B_72_Dense_15fps-orange.svg)](report/TECHNICAL_REPORT.md)
[![Tool Audit](https://img.shields.io/badge/Pure_Vision_Audit-0_Tool_Calls_Verified-brightgreen.svg)](outputs/audit_logs)
[![Release Videos](https://img.shields.io/badge/60fps_Showcase_Videos-v1.0.0_Release-38bdf8.svg)](https://github.com/omgxu/gpt63-astra-pose-benchmark/releases/tag/v1.0.0)

<p align="center">
  <img src="visuals/x_hero_chart_2d_3d.png" alt="GPT-6.3 Astra 2D & 3D Pose Benchmark Summary" width="100%" />
</p>

---

## Key Findings / 核心实测结论

1. **Dense 15 FPS Continuous Video (72 Raw Un-Interpolated Frames, 0 Tools):**
   - **GPT-6.3 Astra:** **OKS 95.5** | **PCK@0.1 99.7%** | **7.5 px** mean error | **0.0%** L/R anatomical flips
   - **YOLO11x-Pose:** **OKS 95.5** (7.1 px) — **exact tie** (Astra outperforms YOLO11x on dynamic breakdance: **91.4 vs 90.6**)
   - **ViTPose-Plus-Huge (2D SOTA):** **OKS 97.1** (5.5 px) — only **2.0 px** ahead on average!
2. **Full 82-Frame GT Benchmark (Single-Frame, 0 Tools):**
   - Astra achieves **OKS 83.6 / PCK@0.1 89.0% / 15.6 px**, closely tracking **YOLO11x-Pose (84.2)** and **NLF-Large (84.3)** and landing within 3.4 OKS of **ViTPose-Huge (87.0)**.
   - On **ASPset-510 Outdoor Sports (n=24, Optical MoCap GT)**, Astra-Video reaches **OKS 98.0 (6.0 px, 100% PCK@0.1)** — beating YOLO11x-Pose (**97.0**).
3. **Monocular 3D Spatial Understanding (60 Video Frames, 3D MoCap GT):**
   - Without camera intrinsics or 3D training, Astra predicts raw camera-space 3D joint coordinates with **87.9% Depth-Ordering Accuracy** (peaking at **96.6%** and **54.0 mm PA-MPJPE** on outdoor stride).
   - Dedicated NeurIPS'24 3D SOTA **NLF-Large** remains **~2.5× more accurate in metric 3D** (**37.3 mm** vs **92.5 mm** PA-MPJPE; **98.7%** DOA).
4. **Anti-Contamination & Audit Verification:**
   - **0 tool calls** across 100% of pure-vision runs verified in raw JSONL logs ([outputs/audit_logs/](outputs/audit_logs)).
   - **Anti-Contamination (10 paired H-flip + L/R swap + ±14° rotation):** Astra drops only **-0.9 OKS** (`91.0 → 90.1`, `0.0%` L/R swap), ruling out dataset memorization.
   - **Agentic Visual Self-Check (14 hardest frames, PIL-only audited, 0 ML imports):** Cuts L/R swap rate by **40%** (`6.0% → 3.6%`, lower than ViTPose-Huge's `4.8%` on the exact same 14 frames).
5. **Honest Limitations / 如实报告三大硬伤:**
   - **~325× slower than real-time:** `14.4 s/frame` (6-frame video batch) vs `44 ms/frame` (YOLO11x-Pose) and `120 ms/frame` (ViTPose-Huge).
   - **~2.5× metric 3D gap:** `92.5 mm` vs `37.3 mm` PA-MPJPE (NLF-Large).
   - **Heavy multi-person overlap (`COCO-Hard`, n=12):** Drops to **OKS 35.9** vs ViTPose-Huge **47.5** (can latch onto an overlapping person's limbs, e.g., parent holding child).

<p align="center">
  <img src="visuals/x_failure_and_agentic.png" alt="Anti-Contamination, Agentic Self-Check, and Honest Failure Cases" width="100%" />
</p>

---

## Summary Tables / 核心数据总表

### Overall Benchmark (82 GT Frames + 60 Video Frames)

| Model | N | 2D OKS (↑) | PCK@0.1 (↑) | Mean Err (px ↓) | L/R Swap (↓) | 3D PA-MPJPE (mm ↓) | 3D Depth Order (↑) | Latency (s/frame) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViTPose-Plus-Huge** (2D SOTA) | 82 | **87.0** | **91.2%** | **12.1** | 2.2% | — | — | 0.12 |
| **YOLO11x-Pose** (Real-Time) | 82 | 84.2 | 89.1% | 13.8 | 3.5% | — | — | **0.044** |
| **NLF-Large** (NeurIPS'24 3D) | 82 | 84.3 | 88.6% | 14.3 | **2.1%** | **37.3** | **98.7%** | 1.20 |
| **GPT-6.3 Astra Single (0-Tool)** | 82 | 83.6 | 89.0% | 15.6 | 3.5% | 90.9 | 87.1% | 52.76 |
| **GPT-6.3 Astra Video (0-Tool)** | 60* | **92.4** | **97.9%** | **9.6** | **0.0%** | 92.5 | 87.9% | 14.36 |

### Dense 15 FPS Continuous Motion (72 Raw Un-Interpolated Frames, 0 Tools)

| Clip (24 frames @ 15 fps) | Astra 2D OKS / px / L-R | ViTPose-Huge OKS / px | YOLO11x OKS / px | Astra 3D PA-MPJPE / DOA | NLF-Large 3D PA-MPJPE |
|---|---|---|---|---|---|
| `aspset_outdoor_jump` (Optical MoCap) | **98.5** / 6.0 px / **0.0%** | 99.5 / 3.4 px | 99.2 / 4.2 px | **48.9 mm / 94.2%** | 23.7 mm |
| `aist_krump_fast` (AIST++ Dance) | **96.5** / 6.2 px / **0.0%** | 97.4 / 5.3 px | 96.5 / 5.9 px | 97.5 mm / **93.6%** | 37.2 mm |
| `aist_breakdance_inv` (AIST++ Breakdance) | **91.4** / 10.3 px / **0.0%** | 94.6 / 7.9 px | 90.6 / 11.3 px | 97.8 mm / **91.5%** | 42.9 mm |
| **Overall (72 dense raw frames)** | **95.5 / 7.5 px / PCK 99.7%** | **97.1 / 5.5 px** | **95.5 / 7.1 px** | **81.4 mm / 93.1%** | **34.6 mm** |

See the full statistical breakdown (including 95% bootstrap CIs, GT forensics notes, and ablation studies) in **[report/TECHNICAL_REPORT.md](report/TECHNICAL_REPORT.md)**.

---

## Flagship 60 FPS Showcase Videos & Remotion + Three.js Studio

Watch or download both 60fps broadcast showcase videos (Chinese 9:16 vertical for Xiaohongshu + English 16:9 horizontal for X) from the **[v1.0.0 GitHub Release](https://github.com/omgxu/gpt63-astra-pose-benchmark/releases/tag/v1.0.0)**:
- `xhs_astra_flagship_9x16.mp4` — 1080×1920 @ 60fps (Chinese narration + custom BGM/SFX + Three.js 3D studio)
- `x_astra_flagship_16x9.mp4` — 1920×1080 @ 60fps (English narration + custom BGM/SFX + Three.js 3D studio)

The complete programmatic video engine (built with **Remotion + React Three Fiber / Three.js + Audio-First TTS/BGM/SFX pipeline**) is included in [`video_studio/`](video_studio/).

---

## Repository Structure

```text
├── report/
│   └── TECHNICAL_REPORT.md         # Full 82-frame + 72-dense-frame evaluation report
├── src/
│   ├── build_dataset.py            # Benchmark & anti-contamination dataset builder
│   ├── run_astra.py                # Zero-tool pure-vision & PIL-only agentic Astra runner
│   ├── run_dense_15fps.py          # Native 15fps 72-frame continuous motion runner
│   ├── run_baselines.py            # Local A100 ViTPose-Huge, YOLO11x-Pose, NLF-Large baselines
│   ├── evaluate.py                 # 2D (OKS, PCK, NME, L/R swap) & 3D (MPJPE, PA-MPJPE, DOA) metrics
│   └── render_graphics.py          # Publication-grade PNG summary charts & Xiaohongshu cards
├── outputs/
│   ├── metrics_summary.json        # Full 82-frame metrics with 95% bootstrap CIs
│   ├── metrics_dense15.json        # Per-frame & per-clip 72-frame 15fps metrics
│   ├── predictions/                # Raw model predictions (all baselines + Astra modes)
│   ├── predictions_dense15/        # Raw 15fps un-interpolated predictions
│   └── audit_logs/                 # Complete JSONL execution audit logs (0 tool calls verified)
├── visuals/                        # High-resolution benchmark charts & Xiaohongshu info cards
└── video_studio/                   # 60fps Remotion + Three.js programmatic showcase studio
    ├── src/                        # React/TypeScript 6-scene compositions & Three.js 3D studio
    └── scripts/                    # Stabilized asset prep, audio-first TTS/BGM/SFX & renderers
```

---

## Reproducibility & Datasets

Third-party benchmark media (`data/`) and pretrained baseline weights (`models/`) are excluded to respect upstream licenses and repository size limits. To reproduce from scratch:

1. **Datasets:** Download official test/val splits from [ASPset-510](https://github.com/anibali/aspset-510), [AIST++](https://google.github.io/aistplusplus_dataset/), and [COCO 2017](https://cocodataset.org/), then run `python src/build_dataset.py`.
2. **Audit existing predictions without re-running models:** All raw prediction JSONs and 0-tool JSONL audit logs are included directly under `outputs/`.
3. **Render the 60fps Remotion + Three.js videos:**
   ```bash
   cd video_studio
   npm install
   python scripts/prepare_assets.py
   python scripts/generate_audio.py
   node scripts/render_full.mjs both swiftshader
   ```

## License

Code, reports, and original benchmark analysis are released under the [MIT License](LICENSE). Third-party datasets (ASPset-510, AIST++, COCO) and baseline models (ViTPose, YOLO11, NLF) remain subject to their respective licenses.
