#!/usr/bin/env python3
"""
Audio-First Studio Pipeline (v2 — Tighter ~39s Pacing, 100% Truthful Copy, Strictly Non-Overlapping Captions):
1. Synthesizes crisp neural voiceovers (Chinese for 9:16 XHS, English for 16:9 X).
2. Applies studio vocal mastering via FFmpeg (highpass, warmth/presence EQ, dynamic compression).
3. Synthesizes custom 116 BPM minimalist tech-ambient electronic BGM + precision SFX.
4. Enforces strict non-overlapping caption frames (gap >= 3 frames) and omits duplicate
   caption on Outro so the on-screen Bento CTA shines cleanly.
"""

import asyncio
import json
import math
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path("/data/xujinhao/projects/astra")
AUDIO_OUT = ROOT / "video_studio/public/audio"
DATA_OUT = ROOT / "video_studio/public/data"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 48000
FPS = 60

SCRIPTS = {
    "zh": {
        "voice": "zh-CN-YunxiNeural",
        "rate": "+22%",
        "pitch": "-1Hz",
        "segments": [
            {
                "id": "hook",
                "lead_in": 0.22,
                "tail_pad": 0.22,
                "sfx": ["scan", "sub_drop"],
                "text": "零工具纯看图，通用大模型，真的能硬刚 YOLO 吗？",
                "captions": [
                    "真实光学动捕盲测 · 15fps 原生直出",
                ],
            },
            {
                "id": "compare2d",
                "lead_in": 0.16,
                "tail_pad": 0.24,
                "sfx": ["whoosh", "tick"],
                "text": "真实动捕做裁判，七十二帧零插值实测：GPT-6.3 Astra 正面打平 YOLO11x，离专用顶配 ViTPose，仅差两像素！",
                "captions": [
                    "真实光学动捕真值 · 15fps 逐帧零插值",
                    "72 帧实测：Astra 正面打平 YOLO11x",
                    "距专用顶配 ViTPose-Huge 仅差 2.0 px！",
                ],
            },
            {
                "id": "breakdance",
                "lead_in": 0.16,
                "tail_pad": 0.24,
                "sfx": ["whoosh", "tick"],
                "text": "换成极速街舞和低身地板霹雳舞，全程零次左右手脚反转，在霹雳舞片段甚至反超了 YOLO11x。",
                "captions": [
                    "极速街舞 + 低身地板霹雳舞极限压测",
                    "全程 0.0% 左右反转 · 霹雳舞反超 YOLO11x",
                ],
            },
            {
                "id": "studio3d",
                "lead_in": 0.18,
                "tail_pad": 0.28,
                "sfx": ["sub_drop"],
                "text": "更意外的是三维空间。只看单目画面直出 3D 骨架，深度前后排序平均正确率近八成八，户外跑动高达百分之九十六点六！",
                "captions": [
                    "单目 2D 直出 3D 骨架 · 真懂三维空间？",
                    "60 帧深度排序均准 87.9% · 峰值 96.6%！",
                ],
            },
            {
                "id": "limits",
                "lead_in": 0.18,
                "tail_pad": 0.24,
                "sfx": ["alert"],
                "text": "先别吹爆，三大硬伤同样真实：速度慢三百二十五倍，3D 毫米精度差两倍半，多人紧贴重遮挡，依然会飘。",
                "captions": [
                    "先别吹爆 · 如实报告三大硬伤",
                    "慢 325× · 3D 精度差 2.5× · 重遮挡漂移",
                ],
            },
            {
                "id": "outro",
                "lead_in": 0.16,
                "tail_pad": 0.55,
                "sfx": ["whoosh"],
                "text": "通用大模型二维视觉已跨过玩具期。你觉得两年内，它会取代 YOLO 吗？完整榜单见评论区。",
                "captions": [],  # Clean Bento CTA on screen without redundant caption bar!
            },
        ],
    },
    "en": {
        "voice": "en-US-AndrewNeural",
        "rate": "+18%",
        "pitch": "-1Hz",
        "segments": [
            {
                "id": "hook",
                "lead_in": 0.22,
                "tail_pad": 0.22,
                "sfx": ["scan", "sub_drop"],
                "text": "Zero tools. Pure vision. Can a general LLM actually rival YOLO?",
                "captions": [
                    "Blind test on real optical MoCap · Native 15 fps raw",
                ],
            },
            {
                "id": "compare2d",
                "lead_in": 0.16,
                "tail_pad": 0.24,
                "sfx": ["whoosh", "tick"],
                "text": "Benchmarked against real MoCap at native fifteen fps. Across seventy-two raw frames, GPT-6.3 Astra ties YOLO11x outright—just two pixels behind ViTPose-Huge.",
                "captions": [
                    "Real optical MoCap GT · Native 15 fps raw",
                    "72-frame test: Astra ties YOLO11x (95.5 OKS)",
                    "Only 2.0 px avg gap behind ViTPose-Huge",
                ],
            },
            {
                "id": "breakdance",
                "lead_in": 0.16,
                "tail_pad": 0.24,
                "sfx": ["whoosh", "tick"],
                "text": "On explosive krump and low floor-work breakdance, it hits zero percent left-right flips—even beating YOLO11x on dynamic breakdance.",
                "captions": [
                    "Explosive krump & low floor-work breakdance",
                    "0.0% L/R swaps · Beats YOLO11x (91.4 vs 90.6)",
                ],
            },
            {
                "id": "studio3d",
                "lead_in": 0.18,
                "tail_pad": 0.28,
                "sfx": ["sub_drop"],
                "text": "Even wilder: from monocular video alone, its raw 3D skeleton gets depth ordering right eighty-eight percent of the time—peaking at ninety-six point six percent.",
                "captions": [
                    "Monocular 2D → Raw 3D Camera-Space Skeleton",
                    "60F avg 87.9% depth ordering · 96.6% peak",
                ],
            },
            {
                "id": "limits",
                "lead_in": 0.18,
                "tail_pad": 0.24,
                "sfx": ["alert"],
                "text": "Now the honest limits: three hundred twenty-five times slower, two point five times behind in metric 3D, and still drifts on crowded overlap.",
                "captions": [
                    "Honest limitations — no blind hype",
                    "325× slower · 2.5× 3D gap · Crowd overlap drift",
                ],
            },
            {
                "id": "outro",
                "lead_in": 0.16,
                "tail_pad": 0.55,
                "sfx": ["whoosh"],
                "text": "Frontier VLMs just crossed the 2D spatial threshold. Will they replace YOLO? Full eighty-two frame benchmark below.",
                "captions": [],  # Clean Bento CTA on screen without redundant caption bar!
            },
        ],
    },
}


async def synth_segment_tts(text: str, voice: str, rate: str, pitch: str, out_mp3: Path):
    for attempt in range(4):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
            audio_bytes = bytearray()
            async for ch in comm.stream():
                if ch["type"] == "audio":
                    audio_bytes.extend(ch["data"])
            if len(audio_bytes) > 1000:
                out_mp3.write_bytes(bytes(audio_bytes))
                return
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(0.8 * (attempt + 1))


def decode_and_master_vocal(mp3_path: Path, wav_path: Path) -> np.ndarray:
    af = (
        "highpass=f=85,"
        "equalizer=f=180:width_type=q:width=1.0:g=1.8,"
        "equalizer=f=3200:width_type=q:width=1.2:g=2.4,"
        "equalizer=f=9000:width_type=q:width=0.9:g=1.2,"
        "acompressor=threshold=-18dB:ratio=2.8:attack=8:release=110:makeup=2.2,"
        "alimiter=limit=0.92"
    )
    subprocess.run(
        [FFMPEG, "-y", "-i", str(mp3_path), "-af", af, "-ar", str(SR), "-ac", "1", str(wav_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    y, _ = sf.read(str(wav_path), dtype="float32")
    nz = np.where(np.abs(y) > 0.008)[0]
    if len(nz) > 0:
        end_idx = min(len(y), int(nz[-1] + 0.07 * SR))
        start_idx = max(0, int(nz[0] - 0.015 * SR))
        y = y[start_idx:end_idx]
    return y


def synth_sfx(kind: str) -> np.ndarray:
    rng = np.random.default_rng(42)
    if kind == "sub_drop":
        dur = 0.72
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        freq = 92.0 * np.exp(-3.4 * t) + 34.0
        phase = 2 * np.pi * np.cumsum(freq) / SR
        env = np.minimum(1.0, t / 0.012) * np.exp(-4.0 * t)
        sig = np.tanh(1.6 * np.sin(phase)) * env * 0.42
        return np.column_stack([sig, sig]).astype(np.float32)

    if kind == "whoosh":
        dur = 0.34
        n = int(SR * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        noise = rng.standard_normal(n)
        sos_lo = butter(3, [220, 2600], btype="bandpass", fs=SR, output="sos")
        filt = sosfilt(sos_lo, noise)
        env = np.sin(np.pi * t / dur) ** 1.6
        pan_l = np.linspace(0.85, 0.45, n)
        pan_r = np.linspace(0.45, 0.85, n)
        sig = filt * env * 0.22
        return np.column_stack([sig * pan_l, sig * pan_r]).astype(np.float32)

    if kind == "scan":
        dur = 0.82
        n = int(SR * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        f1 = np.linspace(420, 1480, n)
        f2 = np.linspace(630, 2220, n)
        p1 = 2 * np.pi * np.cumsum(f1) / SR
        p2 = 2 * np.pi * np.cumsum(f2) / SR
        env = np.sin(np.pi * t / dur) ** 1.4 * 0.10
        sig = (np.sin(p1) + 0.45 * np.sin(p2)) * env
        return np.column_stack([sig * 0.9, sig * 1.0]).astype(np.float32)

    if kind == "tick":
        dur = 0.075
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        sig = (np.sin(2 * np.pi * 2400 * t) + 0.5 * np.sin(2 * np.pi * 4800 * t)) * np.exp(-55 * t) * 0.18
        return np.column_stack([sig, sig]).astype(np.float32)

    if kind == "alert":
        dur = 0.30
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        env = np.minimum(1.0, t / 0.006) * np.exp(-9.5 * t)
        sig = (np.sin(2 * np.pi * 520 * t) + 0.5 * np.sin(2 * np.pi * 390 * t)) * env * 0.18
        return np.column_stack([sig, sig]).astype(np.float32)

    return np.zeros((100, 2), dtype=np.float32)


def synth_cinematic_bgm(total_dur: float, limits_start: float, limits_end: float) -> np.ndarray:
    n = int(math.ceil(total_dur * SR))
    bpm = 116.0
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * 4.0

    chords = [
        [146.83, 220.00, 261.63, 329.63],
        [116.54, 174.61, 220.00, 293.66],
        [174.61, 220.00, 261.63, 329.63],
        [130.81, 196.00, 246.94, 293.66],
    ]
    roots = [73.42, 58.27, 87.31, 65.41]

    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    bass = np.zeros(n, dtype=np.float64)
    arp_l = np.zeros(n, dtype=np.float64)
    arp_r = np.zeros(n, dtype=np.float64)
    perc = np.zeros(n, dtype=np.float64)

    n_bars = int(math.ceil(total_dur / bar_dur))
    for b in range(n_bars):
        i0 = int(b * bar_dur * SR)
        i1 = min(n, int((b + 1) * bar_dur * SR))
        if i1 <= i0:
            break
        seg_t = np.linspace(0, (i1 - i0) / SR, i1 - i0, endpoint=False)
        chord = chords[b % len(chords)]
        root = roots[b % len(roots)]

        env = np.minimum(1.0, seg_t / 0.25) * np.minimum(1.0, (seg_t[-1] - seg_t + 1e-4) / 0.25)
        for f in chord:
            pad_l[i0:i1] += (np.sin(2 * np.pi * (f * 0.9985) * seg_t) + 0.25 * np.sin(2 * np.pi * (f * 2.0) * seg_t)) * env
            pad_r[i0:i1] += (np.sin(2 * np.pi * (f * 1.0015) * seg_t) + 0.25 * np.sin(2 * np.pi * (f * 2.0) * seg_t)) * env

        beat_phase = (seg_t % beat_dur) / beat_dur
        pump = np.clip((beat_phase - 0.04) / 0.22, 0.0, 1.0) * np.exp(-1.1 * beat_phase)
        bass[i0:i1] += (np.sin(2 * np.pi * root * seg_t) + 0.25 * np.sin(2 * np.pi * root * 2 * seg_t)) * pump

        eighth = beat_dur / 2.0
        for e in range(8):
            e0 = i0 + int(e * eighth * SR)
            e1 = min(i1, e0 + int(0.32 * SR))
            if e1 <= e0:
                continue
            et = np.linspace(0, (e1 - e0) / SR, e1 - e0, endpoint=False)
            note = chord[(e + b) % len(chord)] * 2.0
            pluck = (np.sin(2 * np.pi * note * et) + 0.3 * np.sin(2 * np.pi * note * 3.0 * et) * np.exp(-22 * et)) * np.exp(-9.5 * et)
            pan = 0.35 if (e % 2 == 0) else 0.65
            arp_l[e0:e1] += pluck * (1.0 - pan) * 0.42
            arp_r[e0:e1] += pluck * pan * 0.42

        for k in range(4):
            k0 = i0 + int(k * beat_dur * SR)
            k1 = min(i1, k0 + int(0.14 * SR))
            if k1 <= k0:
                continue
            kt = np.linspace(0, (k1 - k0) / SR, k1 - k0, endpoint=False)
            kfreq = 110.0 * np.exp(-28 * kt) + 46.0
            kphase = 2 * np.pi * np.cumsum(kfreq) / SR
            amp = 0.26 if (k % 2 == 0) else 0.14
            perc[k0:k1] += np.sin(kphase) * np.exp(-18 * kt) * amp

    sos_pad = butter(3, 950, btype="lowpass", fs=SR, output="sos")
    pad_l = sosfilt(sos_pad, pad_l) * 0.085
    pad_r = sosfilt(sos_pad, pad_r) * 0.085

    sos_arp = butter(2, [450, 2600], btype="bandpass", fs=SR, output="sos")
    arp_l = sosfilt(sos_arp, arp_l) * 0.14
    arp_r = sosfilt(sos_arp, arp_r) * 0.14

    bass = bass * 0.20
    perc = perc * 0.26

    lim_mask = np.ones(n, dtype=np.float64)
    ls, le = int(limits_start * SR), min(n, int(limits_end * SR))
    if le > ls:
        lim_mask[ls:le] = 0.35
    lim_mask = sosfilt(butter(2, 3.0, btype="lowpass", fs=SR, output="sos"), lim_mask)

    left = pad_l + bass + arp_l * lim_mask + perc * lim_mask
    right = pad_r + bass + arp_r * lim_mask + perc * lim_mask

    fi = int(0.35 * SR)
    fo = int(1.0 * SR)
    left[:fi] *= np.linspace(0, 1, fi)
    right[:fi] *= np.linspace(0, 1, fi)
    left[-fo:] *= np.linspace(1, 0, fo)
    right[-fo:] *= np.linspace(1, 0, fo)

    return np.column_stack([left, right]).astype(np.float32)


async def build_language_track(lang: str):
    cfg = SCRIPTS[lang]
    tmp_dir = AUDIO_OUT / f"_tmp_{lang}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    segments_info = []
    vocal_parts = []
    sfx_events = []
    cursor_s = 0.0

    for seg in cfg["segments"]:
        sid = seg["id"]
        mp3_p = tmp_dir / f"{sid}.mp3"
        wav_p = tmp_dir / f"{sid}.wav"
        await synth_segment_tts(seg["text"], cfg["voice"], cfg["rate"], cfg["pitch"], mp3_p)
        y_voc = decode_and_master_vocal(mp3_p, wav_p)
        voc_dur = len(y_voc) / SR

        seg_start = cursor_s
        voc_start = seg_start + seg["lead_in"]
        seg_end = voc_start + voc_dur + seg["tail_pad"]
        seg_dur = seg_end - seg_start

        for sfx_name in seg.get("sfx", []):
            if sfx_name == "scan":
                sfx_events.append((seg_start + 0.04, "scan"))
            elif sfx_name == "sub_drop":
                offset = 0.85 if sid == "hook" else 0.05
                sfx_events.append((seg_start + offset, "sub_drop"))
            elif sfx_name == "whoosh":
                sfx_events.append((max(0.0, seg_start - 0.05), "whoosh"))
            elif sfx_name == "tick":
                sfx_events.append((voc_start + voc_dur * 0.45, "tick"))
                sfx_events.append((voc_start + voc_dur * 0.80, "tick"))
            elif sfx_name == "alert":
                sfx_events.append((seg_start + 0.04, "alert"))
                sfx_events.append((voc_start + voc_dur * 0.35, "alert"))
                sfx_events.append((voc_start + voc_dur * 0.67, "alert"))

        # Strictly non-overlapping caption frames (gap >= 3 frames between consecutive captions!)
        caps = seg["captions"]
        caption_spans = []
        if caps:
            total_chars = sum(max(1, len(c)) for c in caps)
            seg_start_f = int(round(voc_start * FPS))
            seg_end_f = int(round((seg_end - 0.12) * FPS))
            avail_f = max(len(caps) * 15, seg_end_f - seg_start_f)
            f_cursor = seg_start_f
            for ci, ctext in enumerate(caps):
                frac = max(1, len(ctext)) / total_chars
                span_f = max(12, int(round(avail_f * frac)))
                c_start = f_cursor
                c_end = seg_end_f if ci == len(caps) - 1 else min(seg_end_f, c_start + span_f - 4)
                caption_spans.append({
                    "text": ctext,
                    "startFrame": c_start,
                    "endFrame": max(c_start + 8, c_end),
                })
                f_cursor = max(c_start + 8, c_end) + 4  # Guaranteed 4-frame clean separation!

        vocal_parts.append((voc_start, y_voc))
        segments_info.append({
            "id": sid,
            "startSec": round(seg_start, 3),
            "endSec": round(seg_end, 3),
            "durationSec": round(seg_dur, 3),
            "startFrame": int(round(seg_start * FPS)),
            "endFrame": int(round(seg_end * FPS)),
            "durationFrames": int(round(seg_end * FPS)) - int(round(seg_start * FPS)),
            "captions": caption_spans,
        })
        cursor_s = seg_end

    total_dur = cursor_s
    total_frames = int(round(total_dur * FPS))
    n_samples = int(math.ceil(total_dur * SR))

    voc_track = np.zeros(n_samples, dtype=np.float32)
    for v_start, y_v in vocal_parts:
        i0 = int(round(v_start * SR))
        i1 = min(n_samples, i0 + len(y_v))
        voc_track[i0:i1] += y_v[: i1 - i0]

    voc_abs = np.abs(voc_track)
    sos_env = butter(2, 4.5, btype="lowpass", fs=SR, output="sos")
    voc_env = np.clip(sosfilt(sos_env, voc_abs) * 6.0, 0.0, 1.0)
    duck_gain = 1.0 - 0.62 * voc_env

    lim_seg = next(s for s in segments_info if s["id"] == "limits")
    bgm = synth_cinematic_bgm(total_dur, lim_seg["startSec"], lim_seg["endSec"])
    bgm = bgm[:n_samples] * duck_gain[:, None]

    sfx_track = np.zeros((n_samples, 2), dtype=np.float32)
    sfx_cache = {}
    for ev_t, kind in sfx_events:
        if kind not in sfx_cache:
            sfx_cache[kind] = synth_sfx(kind)
        st = sfx_cache[kind]
        i0 = int(round(ev_t * SR))
        i1 = min(n_samples, i0 + len(st))
        if i1 > i0:
            sfx_track[i0:i1] += st[: i1 - i0]

    voc_stereo = np.column_stack([voc_track, voc_track]) * 0.88
    mix = voc_stereo + bgm * 0.72 + sfx_track * 0.85

    peak = float(np.max(np.abs(mix)))
    if peak > 0.94:
        mix = mix * (0.94 / peak)

    raw_wav = tmp_dir / f"master_{lang}.wav"
    out_mp3 = AUDIO_OUT / f"master_{lang}.mp3"
    sf.write(str(raw_wav), mix, SR, subtype="PCM_16")

    subprocess.run(
        [
            FFMPEG, "-y", "-i", str(raw_wav),
            "-af", "loudnorm=I=-14:TP=-1.2:LRA=9",
            "-b:a", "256k", "-ar", str(SR),
            str(out_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Built {out_mp3} ({total_dur:.2f}s / {total_frames} frames @ {FPS}fps)")

    return {
        "lang": lang,
        "audioFile": f"audio/master_{lang}.mp3",
        "fps": FPS,
        "durationSec": round(total_dur, 3),
        "totalFrames": total_frames,
        "segments": segments_info,
    }


async def main():
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    zh_tl = await build_language_track("zh")
    en_tl = await build_language_track("en")
    out_json = DATA_OUT / "audio_timeline.json"
    out_json.write_text(json.dumps({"zh": zh_tl, "en": en_tl}, ensure_ascii=False, indent=2))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    asyncio.run(main())
