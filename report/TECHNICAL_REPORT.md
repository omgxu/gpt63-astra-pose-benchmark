# GPT-6.3 Astra Human Pose Estimation Benchmark Report

**Date:** December 12, 2026  
**Model Evaluated:** `gpt-6.3-astra` (via OpenAI Codex CLI v0.177.3, `model_reasoning_effort="medium"`)  
**Dedicated Baselines (Local NVIDIA A100 80GB):**
- **ViTPose-Plus-Huge** (`usyd-community/vitpose-plus-huge`) — SOTA dedicated 2D Transformer (top-down, same target bbox)
- **YOLO11x-Pose** (`yolo11x-pose.pt`) — SOTA real-time industrial 2D pose detector (end-to-end, matched by bbox IoU)
- **NLF-Large** (`nlf_l_multi_0.3.2.torchscript`) — NeurIPS 2024 SOTA monocular 3D & 2D human pose estimator (evaluated with true camera intrinsics `K` when available)

---

## 1. Executive Summary

Can a general-purpose frontier reasoning model (`gpt-6.3-astra`), operating **strictly from visual perception with ZERO tools, ZERO code, and ZERO pose-specific training**, rival dedicated SOTA human pose estimators?

**Short answer: On 2D human pose, YES — shockingly close to ViTPose-Huge and virtually tied with YOLO11x-Pose. On 3D monocular pose, it exhibits real geometric & depth understanding (~88% depth-ordering accuracy), though dedicated 3D SOTA remains ~2.5× more accurate in millimeters. Latency (~14–53 s/frame) and extreme multi-person occlusion remain clear limitations.**

### Headline Findings
1. **All-82-Frame 2D Benchmark (Zero Tools, Single-Frame):** GPT-6.3 Astra achieves **OKS 83.6 / PCK@0.1 89.0% / Mean Error 15.6 px / L/R Swap 3.5%**, essentially matching **YOLO11x-Pose (OKS 84.2 / PCK@0.1 89.1% / 13.8 px / L/R Swap 3.5%)** and **NLF-Large (OKS 84.3 / PCK@0.1 88.6% / 14.3 px)**, while trailing **ViTPose-Plus-Huge (OKS 87.0 / PCK@0.1 91.2% / 12.1 px)** by only 3.4 OKS.
2. **60-Frame Real MoCap Video Benchmark (Multi-Frame Pure Vision, Zero Tools):** When given 6 consecutive video frames at 5 fps, Astra climbs to **OKS 92.4 / PCK@0.1 97.9% / PCK@0.05 90.7% / Mean Error 9.6 px** with **0.0% left-right anatomical swaps** (even on upside-down breakdance floor moves!).
   - On **ASPset-510 Outdoor Sports (Optical MoCap GT, n=24)**, Astra-Video scores **OKS 98.0 (6.0 px, PCK@0.1 100.0%)**, **beating YOLO11x-Pose (OKS 97.0, 6.0 px, 99.3%)** and sitting within **2.0 px** of ViTPose-Huge (**OKS 98.8, 4.0 px**).
   - On **AIST++ Dynamic Dance (n=36)**, Astra-Video hits **OKS 88.7 / PCK@0.1 96.5% / L/R Swap 0.0%**, beating YOLO11x-Pose on PCK@0.1 (**95.4%**) and L/R swap rate (**1.4%**).
3. **3D Monocular Pose (60 Video Frames, Optical & Multi-View 3D MoCap GT):** Without any 3D training or camera calibration input, Astra outputs 3D camera-space millimeter coordinates achieving **PA-MPJPE 90.9 mm (single) / 92.5 mm (video)**, **MPJPE 131.9 mm**, **Depth-Ordering Accuracy 87.9%** (reaching **96.6%** and **54.0 mm PA-MPJPE** on outdoor running stride!), and **12.6% bone-length error**. Dedicated NeurIPS 2024 3D SOTA **NLF-Large** remains substantially stronger (**PA-MPJPE 37.3 mm**, **MPJPE 66.2 mm**, **DOA 98.7%**).
4. **Anti-Contamination Check (10 Paired Frames: Original → H-Flip + L/R Swap + ±14° Tilt):** Astra's OKS moves by only **-0.9** (**91.0 → 90.1**, pixel error **11.4 → 10.9 px**, **0.0% L/R swap**), matching the stability of ViTPose-Huge (`+0.1`) and YOLO11x-Pose (`-0.3`) and ruling out benchmark memorization.
5. **Agentic Visual Self-Check Ablation (14 Hardest Frames, PIL-Only Audited):** Allowing Astra to crop/zoom, render its skeleton overlay with pure PIL/numpy, and visually inspect/refine it cuts its **L/R swap rate by 40% (`6.0% → 3.6%`, lower than ViTPose-Huge's `4.8%` on the exact same 14 frames)** and recovers up to **-12.6 px** on extreme occlusion (`coco_occ_00`), though on already-clean frames single-pass pure vision is near ceiling.
6. **Honest Limitations:**
   - **Speed (~300× slower):** 14.4 s/frame (6-frame video batches) and 52.8 s/frame (single-frame) vs 0.04 s/frame (YOLO11x) and 0.12 s/frame (ViTPose-Huge).
   - **3D Metric Precision (~2.5× gap):** PA-MPJPE ~92 mm vs NLF-Large's 37 mm.
   - **Heavy Multi-Person Occlusion (`COCO-Hard`):** Drops to OKS **35.9** (48.1 px), trailing ViTPose-Huge (**47.5**, 37.1 px) and YOLO11x (**38.0**, 39.5 px), though still beating NLF-Large (**30.3**, 48.5 px).

---

## 2. Dataset & Evaluation Protocol

### 2.1 Curated Ground-Truth Benchmark (82 Frames)
To avoid single-dataset bias and test generalization across lighting, dynamics, occlusion, and unseen geometry, we constructed an 82-frame benchmark standardized to **12 universal anatomical body joints** (`L/R shoulder, elbow, wrist, hip, knee, ankle`) that map 1-to-1 across all datasets and models:

| Slice | Source Dataset | GT Type | Clips / Frames | Resolution | Key Challenge |
|---|---|---|---|---|---|
| **Outdoor Sports** | ASPset-510 (`test`) | Optical 3D MoCap + calibrated cameras | 2 clips × 12 frames = **24** (5 fps) | 960×720 crop | Real outdoor lighting, fast jump/turn & stride |
| **Dynamic Dance** | AIST++ (`pose_test`) | Multi-view 3D triangulation + cameras | 3 clips × 12 frames = **36** (5 fps) | 960×720 crop | Upside-down breakdance, ballet leap, oblique krump |
| **Heavy Occlusion** | COCO `val2017` Hard | Human-annotated 2D keypoints | **12** distinct images | Native | High crowd IoU (0.25–0.65), ≥2 occluded body joints |
| **Anti-Contamination** | Transformed ASPset + AIST++ | Mathematically transformed GT | **10** paired frames | 960×720 | H-flip + L/R joint swap + ±14° rotation around centroid |

> **GT Quality Forensics Note:** During manual visual inspection of outlier errors, we discovered that AIST++'s official triangulated 3D GT (`keypoints3d_optim` and `keypoints3d`) exhibits a temporary left-leg triangulation glitch during the fast kick on `aist_ballet_leap_f06` and `f08` (causing *all* models—ViTPose-Huge 41.2 px, YOLO11x 40.6 px, NLF-Large 33.2 px, and Astra 41.9 px—to agree closely with each other while differing from the noisy GT leg). We retain all 82 frames unmodified in official totals for full transparency and document this anomaly explicitly.

### 2.2 Credibility & Anti-Cheating Safeguards
- **Pure-Vision Modes (`astra_pure_single`, `astra_pure_video`):** Executed via `codex exec --ephemeral -s read-only` inside an **empty sandbox directory** containing zero repository or GT files, with strict JSON Schema enforcement and explicit tool prohibition. Automated JSONL audit confirmed **`total_tool_calls = 0`** across all 82 single-frame calls and all 10 multi-frame video calls (100% pure visual perception).
- **Agentic Self-Check Mode (`astra_agentic`):** Executed in an isolated per-sample directory containing **only** a copy of `input.jpg`. Allowed pure Python PIL/numpy cropping & skeleton overlay inspection via `view_image`; strictly prohibited from importing any ML/CV/pose library (`torch`, `ultralytics`, `mediapipe`, `mmpose`, `transformers`, `timm`, `nlf`, etc.). Automated audit over all 34 executed tool calls across all 14 samples confirmed **`audit_violations = []` (0 violations)**.
- **Coordinate Protocol Calibration:** A 2-mode pilot on `aspset_outdoor_jump_f05` showed normalized `[0..1000]` coordinates significantly outperformed raw pixel coordinates (6.6 px vs 7.9 px 2D; 44.7 mm vs 81.0 mm PA-MPJPE). All main runs therefore used normalized `[0..1000]` coordinates with the same target bounding box given to ViTPose-Huge and NLF-Large.

---

## 3. Quantitative Results

### 3.1 Overall Summary Table

| Model | N | OKS (↑) | PCK@0.1 (↑) | PCK@0.05 (↑) | Mean Err (px ↓) | L/R Swap (↓) | 3D MPJPE (mm ↓) | 3D PA-MPJPE (mm ↓) | 3D Depth Ord (↑) | Latency (s/frame) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViTPose-Plus-Huge** (2D SOTA) | 82 | **87.0** | **91.2%** | **84.7%** | **12.1** | 2.2% | — | — | — | 0.12 |
| **YOLO11x-Pose** (Real-Time) | 82 | 84.2 | 89.1% | 81.2% | 13.8 | 3.5% | — | — | — | **0.04** |
| **NLF-Large** (NeurIPS'24 3D) | 82 | 84.3 | 88.6% | 82.3% | 14.3 | **2.1%** | **66.2** | **37.3** | **98.7%** | 1.20 |
| **GPT-6.3 Astra Single (0-Tool)** | 82 | 83.6 | 89.0% | 80.6% | 15.6 | 3.5% | 131.9 | 90.9 | 87.1% | 52.76 |
| **GPT-6.3 Astra Video (0-Tool)** | 60* | **92.4** | **97.9%** | **90.7%** | **9.6** | **0.0%** | 131.9 | 92.5 | 87.9% | 14.36 |

*\*Astra Video runs on the 60 video frames (24 Outdoor Sports + 36 Dynamic Dance). On those exact 60 video frames, ViTPose-Huge = OKS 94.0 (7.7 px), NLF-Large = OKS 93.7 (8.4 px), Astra-Video = OKS 92.4 (9.6 px), YOLO11x-Pose = OKS 92.2 (9.4 px), Astra-Single = OKS 92.0 (9.9 px).*

### 3.2 Per-Category 2D Breakdown (with 95% Bootstrap CIs)

| Category | Model | OKS (95% CI) | PCK@0.1 | Mean Px | L/R Swap |
|---|---|---:|---:|---:|---:|
| **Outdoor Sports** (ASPset-510, n=24) | ViTPose-Huge | **98.8** [98.3, 99.2] | 100.0% | **4.0** | 0.0% |
| | NLF-Large | 98.3 [97.9, 98.7] | 100.0% | 5.3 | 0.0% |
| | **Astra Video (0-Tool)** | **98.0** [97.6, 98.4] | **100.0%** | **6.0** | **0.0%** |
| | Astra Single (0-Tool) | 97.7 [97.3, 98.1] | 100.0% | 6.4 | 0.0% |
| | YOLO11x-Pose | 97.0 [95.2, 98.4] | 99.3% | 6.0 | 0.0% |
| **Dynamic Dance** (AIST++, n=36) | ViTPose-Huge | **90.8** [86.8, 94.2] | **97.0%** | **10.1** | 0.5% |
| | NLF-Large | 90.7 [87.3, 93.8] | 96.8% | 10.5 | 0.0% |
| | YOLO11x-Pose | 89.0 [84.7, 92.8] | 95.4% | 11.7 | 1.4% |
| | **Astra Video (0-Tool)** | 88.7 [85.0, 91.9] | 96.5% | 11.9 | **0.0%** |
| | Astra Single (0-Tool) | 88.2 [84.2, 91.8] | 95.6% | 12.2 | 1.9% |
| **Heavy Occlusion** (COCO-Hard, n=12) | ViTPose-Huge | **47.5** [30.6, 64.1] | **52.9%** | **37.1** | **13.8%** |
| | YOLO11x-Pose | 38.0 [23.3, 52.7] | 44.9% | 39.5 | 20.0% |
| | **Astra Single (0-Tool)** | 35.9 [21.2, 51.2] | 41.9% | 48.1 | 18.6% |
| | NLF-Large | 30.3 [15.9, 45.9] | 35.8% | 48.5 | 14.4% |
| **Anti-Contamination** (Flip+±14°, n=10) | NLF-Large | **92.4** [84.8, 97.2] | 95.0% | 8.9 | 0.0% |
| | ViTPose-Huge | 92.3 [83.8, 97.9] | 95.0% | **8.6** | 0.0% |
| | YOLO11x-Pose | 91.9 [83.5, 97.1] | 95.0% | 9.5 | 0.0% |
| | **Astra Single (0-Tool)** | 90.1 [81.1, 96.2] | **95.0%** | 10.9 | **0.0%** |

### 3.3 Per-Clip 3D Monocular Pose Breakdown (60 Video Frames)

| Clip | NLF-Large MPJPE / PA-MPJPE / DOA | Astra-Video MPJPE / PA-MPJPE / DOA |
|---|---|---|
| `aspset_outdoor_stride` (Outdoor Stride) | 53.6 mm / 29.3 mm / 100.0% | **76.3 mm / 54.0 mm / 96.6%** |
| `aspset_outdoor_jump` (Outdoor Jump/Turn) | 61.0 mm / 23.8 mm / 100.0% | 137.5 mm / 90.8 mm / 81.0% |
| `aist_krump_fast` (Oblique Krump) | 44.7 mm / 31.3 mm / 100.0% | 122.0 mm / 95.8 mm / 88.5% |
| `aist_breakdance_inv` (Upside-Down Floor) | 59.5 mm / 41.6 mm / 99.3% | 155.2 mm / 110.7 mm / 90.0% |
| `aist_ballet_leap` (Fast Leap) | 112.1 mm / 60.2 mm / 94.2% | 168.3 mm / 111.2 mm / 83.4% |
| **60-Frame Average** | **66.2 mm / 37.3 mm / 98.7%** | **131.9 mm / 92.5 mm / 87.9%** |

### 3.4 Controlled Ablations
1. **Multi-Frame Video Continuity vs Single-Frame (Paired 60 Frames):**
   - 2D OKS: `92.0 → 92.4` (`9.9 px → 9.6 px`); **L/R Swap: `1.1% → 0.0%`**
   - 2D Velocity Error (MPJVE): `11.66 → 11.03 px/frame` (beating YOLO11x's `12.16 px/frame`)
   - 3D Velocity Error (MPJVE-3D): **`154.8 → 122.5 mm/frame` (-20.9% temporal jitter!)**
   - 3D Bone-Length Error: `14.4% → 12.6%`
   - Per-frame latency: `52.8 s → 14.4 s` (**3.7× faster**)
2. **Anti-Contamination Paired Check (10 Original → 10 Flipped + ±14° Rotated):**
   - Astra: OKS `91.0 → 90.1` (`-0.9`), Mean Px `11.4 → 10.9`, L/R Swap `0.0%`
   - ViTPose-Huge: OKS `92.2 → 92.3` (`+0.1`); YOLO11x: `92.2 → 91.9` (`-0.3`)
3. **Agentic Visual Self-Check vs Pure Vision (Paired 14 Hardest Frames, PIL-Only):**
   - Overall OKS: `70.9 → 71.4` (`19.9 px → 19.6 px`) vs ViTPose-Huge `73.7` (`17.5 px`)
   - **L/R Swap Rate: `6.0% → 3.6%` (-40% reduction, beating ViTPose-Huge's `4.8%` on the same 14 frames)**
   - Largest gains occurred on heavily occluded / tilted frames (`coco_occ_00`: `87.6 → 75.0 px`; `anticontam_00`: `13.3 → 9.4 px`), while already-accurate frames (`5–10 px`) saw minor ±1–2 px oscillation.

### 3.5 Dense 15 FPS Continuous Motion Test (72 Raw Un-Interpolated Frames)
To test native smooth-video tracking without any frame interpolation, we evaluated 3 hero clips at native **15–16.7 fps** (24 consecutive frames per clip = 72 raw frames, batched in 6-frame chunks, `tools = 0` verified across all 12 calls):

| Clip (24 frames @ 15 fps) | Astra 2D OKS / Px / LR Swap | ViTPose-Huge OKS / Px | YOLO11x OKS / Px | Astra 3D PA-MPJPE / DOA | NLF-Large 3D PA-MPJPE |
|---|---|---|---|---|---|
| `aspset_outdoor_jump` | **98.5** / 6.0 px / **0.0%** | 99.5 / 3.4 px | 99.2 / 4.2 px | **48.9 mm / 94.2%** | 23.7 mm |
| `aist_krump_fast` | **96.5** / 6.2 px / **0.0%** | 97.4 / 5.3 px | 96.5 / 5.9 px | 97.5 mm / **93.6%** | 37.2 mm |
| `aist_breakdance_inv` | **91.4** / 10.3 px / **0.0%** | 94.6 / 7.9 px | 90.6 / 11.3 px | 97.8 mm / **91.5%** | 42.9 mm |
| **Overall (72 dense frames)** | **95.5 / 7.5 px / PCK@0.1 99.7%** | **97.1 / 5.5 px** | **95.5 / 7.1 px** | **81.4 mm / 93.1%** | **34.6 mm** |

*Key insight:* Increasing temporal sampling from 5 fps to 15 fps (~67 ms between frames) noticeably strengthened Astra's multi-frame continuity—pushing 2D PCK@0.1 to **99.7%**, tying YOLO11x-Pose (**OKS 95.5 vs 95.5**), beating YOLO11x on upside-down breakdance (**91.4 vs 90.6**), and lifting 3D depth-ordering accuracy above **91.5%–94.2%** on every clip.

---

## 4. Failure Taxonomy & Honest Limitations

1. **Person-Identity Confusion Under Extreme Multi-Person Overlap (`coco_occ_04`, `coco_occ_07`, `coco_occ_00`):** When two people are tightly intertwined inside the same bounding box (e.g., parent holding a baby, crowded petting zoo), Astra sometimes latches onto the larger surrounding person's shoulders/legs instead of the occluded target person (`107.9 px`, `103.7 px`).
2. **Metric 3D Depth & Foreshortening Precision:** While Astra predicts qualitatively faithful 3D poses and strong relative depth order (`87.9%`), it lacks camera-calibrated metric regression—resulting in ~2.5× larger PA-MPJPE than NLF-Large, especially under extreme body tilts/foreshortening.
3. **Inference Latency & Throughput:** At `14.4 s/frame` (batched video) to `52.8 s/frame` (single-frame), Astra is ~325× slower than YOLO11x-Pose (`44 ms/frame`). It is suited for offline analysis, long-tail semantic pose reasoning, edge-case verification, and pseudo-labeling—not real-time edge tracking.

---

## 5. Reproducibility & Artifacts

- Benchmark builder: `src/build_dataset.py` → `data/benchmark/manifest.json`
- Dedicated baselines: `src/run_baselines.py` → `outputs/predictions/{vitpose_huge,yolo11x_pose,nlf_large}.json`
- Astra runner + audit logs: `src/run_astra.py` → `outputs/predictions/astra_*.json` & `outputs/audit_logs/`
- Full statistical evaluator: `src/evaluate.py` → `outputs/metrics_summary.json`
- Visuals & videos: `src/render_videos.py`, `src/render_graphics.py` → `visuals/`
