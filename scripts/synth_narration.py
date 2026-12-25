#!/usr/bin/env python3
"""Generate natural Mandarin Chinese engineering narration segments for RadixPulse v2.1.

Primary engine: Gemini 3.8 Flash Lite TTS (`gemini-api tts -m gemini-3.8-flash-lite-tts -v Charon`)
with composed documentary broadcast pacing and zero mid-sentence silence stripping.
Falls back automatically to `edge-tts` (`zh-CN-YunxiNeural`, `-6%`) only if `gemini-api` is absent.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import re
import shutil
import subprocess
import wave

import numpy as np

WORK_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = WORK_DIR.parent / "qc_evidence" / "narration_v21_final"

GEMINI_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_VOICE = "Charon"
GEMINI_STYLE = "composed, clear broadcast documentary narrator, crisp steady pace"

FALLBACK_EDGE_VOICE = "zh-CN-YunxiNeural"
FALLBACK_EDGE_RATE = "-6%"

# Verbatim-verified Mandarin script aligned 1:1 with v2.1 results/benchmark_summary.json
# (P0-1 resident_in_l3, P0-2 2-hop L3 + interval bus, P0-3 10-scenario imperfect signal ablation,
# full 4/8/16/32 GiB capacity boundary, Leaf-Priority RadixLRU approx., 91 tests / 78 verified runs).
SEGMENTS = [
    {
        "id": "act1_hook",
        "start_pad_s": 0.45,
        "end_pad_s": 0.90,
        "text": (
            "魔搭 AI 公开赛 2027 推理经济性赛道，开源确定性三级 KV 缓存仿真器 RadixPulse。"
            "左侧叶优先 RadixLRU 近似基线，右侧因果状态机 PhaseGuard，正在生产潮汐负载上实时竞速。"
        ),
    },
    {
        "id": "act2_multiturn_scope",
        "start_pad_s": 0.45,
        "end_pad_s": 0.95,
        "text": (
            "切到多轮工具循环。补齐不可变块零重写与二跳回读后，左侧 RadixLRU 回读 32.2 GB，P95 达 2362.7 毫秒；"
            "右侧 PhaseGuard 借有界软锁与预取，将回读压到 0.19 GB，P95 降至 137.3 毫秒，降幅 94.2%。"
            "下方多级内存示波器全程零抖动。"
        ),
    },
    {
        "id": "act3_prune_curve",
        "start_pad_s": 0.45,
        "end_pad_s": 0.95,
        "text": (
            "投机剪枝场景中，PhaseGuard 原地回收 20.8 GB 死块，P95 降至 142.7 毫秒。"
            "下方帕累托与 4 到 32 GB 全容量边界诚实展示区间："
            "8 GB 生产潮汐 P95 从 2210.1 降至 150.0 毫秒，降幅 93.2%；16 与 32 GB 容量充裕后，各策略自然收敛至 145 毫秒。"
        ),
    },
    {
        "id": "act4_3p_10n_mooncake",
        "start_pad_s": 0.45,
        "end_pad_s": 0.95,
        "text": (
            "第四区账本呈现三组去钩子对照与十组非理想信号消融。"
            "去钩子后，PhaseGuard 与 S3 FIFO 前缀基线完全重合；"
            "百分之二十组合降级下仍保住百分之九十九点八二收益，百分之五十与百分之七十丢包平滑退化。"
            "支持 Mooncake 自回环，零共享反例严守零命中。"
        ),
    },
    {
        "id": "act5_cli_close",
        "start_pad_s": 0.45,
        "end_pad_s": 1.35,
        "text": (
            "内核采用纯 Python 标准库零依赖实现。91 项单测全通过，一条命令可复现 78 组每步守恒实验。"
            "当前硬件常数为假设基线，真机校准规划在二期。欢迎体验在线控制台 RadixPulse。"
        ),
    },
]


def find_ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration_s(media_path: pathlib.Path, ffmpeg_bin: str) -> float:
    proc = subprocess.run([ffmpeg_bin, "-i", str(media_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not probe duration for {media_path}: {proc.stderr[-400:]}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def synth_segment_gemini(gemini_bin: str, text: str, raw_wav: pathlib.Path) -> None:
    cmd = [
        gemini_bin,
        "tts",
        text,
        "-m",
        GEMINI_MODEL,
        "-v",
        GEMINI_VOICE,
        "--language",
        "zh-CN",
        "--style",
        GEMINI_STYLE,
        "--out",
        str(raw_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not raw_wav.exists() or raw_wav.stat().st_size == 0:
        raise RuntimeError(f"gemini-api tts failed ({proc.returncode}): {proc.stderr[-600:]}")


async def synth_segment_edge(text: str, raw_mp3: pathlib.Path) -> None:
    import edge_tts

    clean_text = text.replace("<short pause>", "，")
    comm = edge_tts.Communicate(clean_text, FALLBACK_EDGE_VOICE, rate=FALLBACK_EDGE_RATE)
    await comm.save(str(raw_mp3))


def resample_preserve_pauses(src_path: pathlib.Path, dst_wav: pathlib.Path, ffmpeg_bin: str, sr: int = 48000) -> None:
    """Resample cleanly to 48kHz mono PCM16 WITHOUT silenceremove so all natural breathing pauses remain intact."""
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-sample_fmt",
            "s16",
            str(dst_wav),
        ],
        check=True,
        capture_output=True,
    )


async def synth_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg()
    gemini_bin = shutil.which("gemini-api")
    use_gemini = bool(gemini_bin and os.environ.get("RADIXPULSE_TTS_ENGINE", "gemini") != "edge")
    engine_label = f"{GEMINI_MODEL} ({GEMINI_VOICE})" if use_gemini else f"edge-tts ({FALLBACK_EDGE_VOICE}, {FALLBACK_EDGE_RATE})"

    manifest = {
        "engine": engine_label,
        "voice": GEMINI_VOICE if use_gemini else FALLBACK_EDGE_VOICE,
        "style": GEMINI_STYLE if use_gemini else FALLBACK_EDGE_RATE,
        "segments": [],
    }
    sr = 48000
    full_chunks: list[np.ndarray] = []
    cursor_s = 0.0

    reuse_existing = os.environ.get("RADIXPULSE_TTS_REUSE", "0") == "1"
    print(f"[TTS] Synthesizing {len(SEGMENTS)} segments via {engine_label} (reuse_existing={reuse_existing})...")
    for seg in SEGMENTS:
        wav_path = OUT_DIR / f"{seg['id']}.wav"
        if reuse_existing and wav_path.exists() and wav_path.stat().st_size > 1000:
            pass
        elif use_gemini:
            raw_path = OUT_DIR / f"{seg['id']}_raw.wav"
            synth_segment_gemini(gemini_bin, seg["text"], raw_path)
            resample_preserve_pauses(raw_path, wav_path, ffmpeg_bin, sr=sr)
        else:
            raw_path = OUT_DIR / f"{seg['id']}_raw.mp3"
            await synth_segment_edge(seg["text"], raw_path)
            resample_preserve_pauses(raw_path, wav_path, ffmpeg_bin, sr=sr)

        speech_dur = probe_duration_s(wav_path, ffmpeg_bin)
        act_start = cursor_s
        speech_start = act_start + seg["start_pad_s"]
        act_dur = seg["start_pad_s"] + speech_dur + seg["end_pad_s"]
        cursor_s += act_dur

        with wave.open(str(wav_path), "rb") as wf:
            raw_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

        # Normalize each segment cleanly so loudness is balanced across acts before final mastering
        seg_rms = float(np.sqrt(np.mean(raw_pcm**2))) if len(raw_pcm) else 1e-6
        target_rms = 0.14
        if seg_rms > 1e-5:
            raw_pcm = np.clip(raw_pcm * min(2.2, target_rms / seg_rms), -0.95, 0.95)

        pad_before = np.zeros(int(round(seg["start_pad_s"] * sr)), dtype=np.float32)
        pad_after = np.zeros(int(round(seg["end_pad_s"] * sr)), dtype=np.float32)
        full_chunks.extend([pad_before, raw_pcm, pad_after])

        manifest["segments"].append(
            {
                "id": seg["id"],
                "text": seg["text"],
                "wav": str(wav_path),
                "act_start_s": round(act_start, 3),
                "speech_start_s": round(speech_start, 3),
                "speech_dur_s": round(speech_dur, 3),
                "act_dur_s": round(act_dur, 3),
                "act_end_s": round(cursor_s, 3),
            }
        )
        print(f"  {seg['id']:22s}: speech={speech_dur:5.2f}s | act=[{act_start:5.2f}s -> {cursor_s:5.2f}s] ({act_dur:5.2f}s)")

    manifest["total_dur_s"] = round(cursor_s, 3)
    stitched = np.concatenate(full_chunks)
    audition_wav = OUT_DIR / "narration_full_audition.wav"
    pcm16 = np.clip(np.round(stitched * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(audition_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    audition_mp3 = OUT_DIR / "narration_full_audition.mp3"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(audition_wav), "-c:a", "libmp3lame", "-b:a", "128k", str(audition_mp3)],
        check=True,
        capture_output=True,
    )
    manifest["audition_wav"] = str(audition_wav)
    manifest["audition_mp3"] = str(audition_mp3)
    (OUT_DIR / "vo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Engine={engine_label} | Total narrated duration: {cursor_s:.2f}s -> {audition_mp3}")


if __name__ == "__main__":
    asyncio.run(synth_all())
