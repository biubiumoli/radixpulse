#!/usr/bin/env python3
"""Generate natural Mandarin Chinese engineering narration segments for RadixPulse v3.0.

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
OUT_DIR = WORK_DIR.parent / "qc_evidence" / "narration_v30_final"

GEMINI_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_VOICE = "Charon"
GEMINI_STYLE = "composed, clear broadcast documentary narrator, crisp steady pace"

FALLBACK_EDGE_VOICE = "zh-CN-YunxiNeural"
FALLBACK_EDGE_RATE = "-6%"

# Verbatim-verified Mandarin script aligned 1:1 with v3.0 results/benchmark_summary.json
# and results/real_gpu_calibration.json (real NVIDIA A100-40GB + vLLM 0.6.3.post1 calibration).
SEGMENTS = [
    {
        "id": "act1_v3_race",
        "start_pad_s": 0.25,
        "end_pad_s": 0.50,
        "text": (
            "魔搭 AI 公开赛 2027 推理经济性赛道，开源确定性三级 KV 缓存仿真器 RadixPulse 三点零。"
            "左侧叶优先 RadixLRU 近似对照，右侧解析自适应引擎 PhaseGuard 三代，正在生产潮汐负载上实时竞速。"
        ),
    },
    {
        "id": "act2_analytical_v3",
        "start_pad_s": 0.25,
        "end_pad_s": 0.55,
        "text": (
            "新版以解析价值密度、在线阴影价格与预取三道门，消除静态容量与时长魔法数，"
            "策略代码瘦身百分之十五点四至一千零二行，单步提速百分之四十七。"
            "多轮循环 P95 降至 137.3 毫秒；4 到 32G 全容量边界中，8G 降幅 93.2%，16 与 32G 收敛至 145 毫秒。"
        ),
    },
    {
        "id": "act3_real_a100_gpu",
        "start_pad_s": 0.25,
        "end_pad_s": 0.55,
        "text": (
            "我们在真实 A100 显卡上实测 PCIe 与本地盘带宽，并运行真实 vLLM 七 B 多轮轨迹校准仿真器。"
            "开启前缀缓存后，真机恢复步提速百分之六十七点五五，仿真预测百分之六十七点五一，相对误差仅零点零四个百分点；"
            "同时诚实披露并发排队误差，并实证云盘低于 1.094 GB 每秒触发 L3 倒挂，旁路慢盘后 P95 再降百分之二十九点一五。"
        ),
    },
    {
        "id": "act4_cross_model_cost_3p10n",
        "start_pad_s": 0.25,
        "end_pad_s": 0.55,
        "text": (
            "同一解析框架免调阈值，横跨三十二 B、七 B 与轻 KV 高重算三类模型共十组泛化场景，"
            "八十一组静态帕累托网格差距在三点四毫秒内。"
            "代价账本透明审计短请求命中与预取阻塞；十组非理想信号消融在百分之二十丢包下保住百分之九十九点九八收益，"
            "零共享反例严守零偏差。"
        ),
    },
    {
        "id": "act5_cli_v3_close",
        "start_pad_s": 0.25,
        "end_pad_s": 0.85,
        "text": (
            "内核纯 Python 标准库零依赖，一百零一项单测全通过，一条命令复现全部实验与真卡校准。"
            "代码与报告已按 Apache 二点零开源，欢迎访问 RadixPulse 在线控制台。"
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
        print(f"  {seg['id']:28s}: speech={speech_dur:5.2f}s | act=[{act_start:5.2f}s -> {cursor_s:5.2f}s] ({act_dur:5.2f}s)")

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
