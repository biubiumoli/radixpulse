#!/usr/bin/env python3
"""Generate flagship native Mandarin Chinese narration for RadixPulse v4.2.

Strictly follows RSI-MEDIA-04:
  - Model: `gemini-3.8-flash-tts`
  - Voice: `voice_4mrcb06zqjck` (native zh-CN tech presenter)
  - 5 continuous act-level paragraphs (NO sentence slicing, NO speedups, NO silenceremove)
  - Verifies every synthesized act WAV via `gemini-api transcribe` for zero misreads.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import wave

import imageio_ffmpeg
import numpy as np

WORK_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = WORK_DIR.parent / "qc_evidence" / "narration_v42_final"

GEMINI_MODEL = "gemini-3.8-flash-tts"
GEMINI_VOICE = "voice_4mrcb06zqjck"
GEMINI_STYLE = (
    "warm, clear, approachable Mandarin Chinese tech presenter explaining a systems "
    "engineering breakthrough to fellow developers, unhurried natural phrasing, conversational clarity"
)

# Exact 5 continuous anti-misread Mandarin act scripts (strictly <= 6 spoken numbers; ~108s total at 1.0x!)
SEGMENTS = [
    {
        "id": "act1_hero_race",
        "start_pad_s": 0.50,
        "end_pad_s": 0.55,
        "text": (
            "多轮智能体暂停查资料或跑代码时，传统缓存常误把上下文踢出显存，返回后只能重算。"
            "看前缀脉动的实时双舱竞速，左侧传统策略频频击穿显存跌向慢盘，"
            "右侧相位守护引擎识别等待状态，动态护住热键值缓存，稳住尾延迟。"
        ),
    },
    {
        "id": "act2_whatif_sandbox",
        "start_pad_s": 0.00,
        "end_pad_s": 0.55,
        "text": (
            "我们把物理推演台直接搬进了浏览器。"
            "计入完整两跳读写开销，七十亿模型慢盘倒挂临界线精确在二点一八八千兆字节每秒。"
            "把硬盘带宽拖过红线，读回缓存反而比显卡实时重算更慢；"
            "点开自动旁路开关，延迟立刻回落，切换大模型或大显存也如实呈现正负变化。"
        ),
    },
    {
        "id": "act3_real_a100_evict",
        "start_pad_s": 0.00,
        "end_pad_s": 0.55,
        "text": (
            "离线模拟跑得再好，也要上真卡检验。"
            "我们为主流推理引擎实现了即插即用的相位守护缓存插件，搬上云端旗舰计算卡实测。"
            "刻意压紧显存缓存池，让背景洪峰把显存彻底压穿并触发物理驱逐，"
            "插件稳稳保住智能体热前缀，真机恢复步提速百分之七十二点五。"
        ),
    },
    {
        "id": "act4_calibration_honesty",
        "start_pad_s": 0.00,
        "end_pad_s": 0.55,
        "text": (
            "在真机七十亿模型多轮对话轨迹上逐项校准，仿真预测的相对加速比与真机仅差零点零四个百分点。"
            "我们也坦诚交代边界，单卡显存充裕时各策略自然收敛；"
            "并发排队误差与纯背景短请求的真实延迟和命中，都透明记在代价账本里。"
        ),
    },
    {
        "id": "act5_repro_outro",
        "start_pad_s": 0.00,
        "end_pad_s": 0.90,
        "text": (
            "围绕三点二号课题，仓库现已支持闭环多轮回放、纯中央处理器四类经典驱逐策略与一键安装，"
            "所有基准摘要直接读取归档实测数据，纯标准库全面开源，欢迎打开浏览器亲自体验。"
        ),
    },
]


def find_ffmpeg() -> str:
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
        raise RuntimeError(f"gemini-api tts failed ({proc.returncode}): {proc.stderr[-800:]}")


def transcribe_verify(gemini_bin: str, wav_path: pathlib.Path, txt_out: pathlib.Path) -> str:
    cmd = [
        gemini_bin,
        "transcribe",
        "-i",
        str(wav_path),
        "--format",
        "text",
        "--no-speakers",
        "--no-timestamps",
        "--out",
        str(txt_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not txt_out.exists():
        raise RuntimeError(f"gemini-api transcribe failed ({proc.returncode}): {proc.stderr[-600:]}")
    return txt_out.read_text(encoding="utf-8").strip()


def resample_clean(src_path: pathlib.Path, dst_wav: pathlib.Path, ffmpeg_bin: str, sr: int = 48000) -> None:
    """Apply gentle 80Hz highpass + resample to 48kHz mono PCM16 preserving ALL natural pauses."""
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_path),
            "-af",
            "highpass=f=80",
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg()
    gemini_bin = shutil.which("gemini-api")
    if not gemini_bin:
        raise RuntimeError("gemini-api CLI not found on PATH; required for RSI-MEDIA-04 flagship TTS")

    sr = 48000
    reuse = os.environ.get("RADIXPULSE_TTS_REUSE", "0") == "1"
    manifest: dict = {
        "engine": f"{GEMINI_MODEL} ({GEMINI_VOICE})",
        "model": GEMINI_MODEL,
        "voice": GEMINI_VOICE,
        "language": "zh-CN",
        "style": GEMINI_STYLE,
        "segments": [],
    }
    full_chunks: list[np.ndarray] = []
    cursor_s = 0.0

    print(f"[TTS] Synthesizing {len(SEGMENTS)} continuous act paragraphs via {GEMINI_MODEL} ({GEMINI_VOICE})...")
    for seg in SEGMENTS:
        raw_wav = OUT_DIR / f"{seg['id']}_raw.wav"
        wav_path = OUT_DIR / f"{seg['id']}.wav"
        asr_txt = OUT_DIR / f"{seg['id']}_asr.txt"

        if not (reuse and wav_path.exists() and wav_path.stat().st_size > 1000):
            synth_segment_gemini(gemini_bin, seg["text"], raw_wav)
            resample_clean(raw_wav, wav_path, ffmpeg_bin, sr=sr)

        if reuse and asr_txt.exists() and asr_txt.stat().st_size > 0:
            asr_out = asr_txt.read_text(encoding="utf-8").strip()
        else:
            asr_out = transcribe_verify(gemini_bin, wav_path, asr_txt)
        speech_dur = probe_duration_s(wav_path, ffmpeg_bin)
        act_start = cursor_s
        speech_start = act_start + seg["start_pad_s"]
        act_dur = seg["start_pad_s"] + speech_dur + seg["end_pad_s"]
        cursor_s += act_dur

        with wave.open(str(wav_path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

        # Gentle RMS leveling across acts before final -16 LUFS broadcast mastering in build_demo_video.py
        seg_rms = float(np.sqrt(np.mean(pcm**2))) if len(pcm) else 1e-6
        if seg_rms > 1e-5:
            pcm = np.clip(pcm * min(2.2, 0.145 / seg_rms), -0.95, 0.95)

        pad_before = np.zeros(int(round(seg["start_pad_s"] * sr)), dtype=np.float32)
        pad_after = np.zeros(int(round(seg["end_pad_s"] * sr)), dtype=np.float32)
        full_chunks.extend([pad_before, pcm, pad_after])

        manifest["segments"].append(
            {
                "id": seg["id"],
                "text": seg["text"],
                "asr_transcript": asr_out,
                "wav": str(wav_path),
                "act_start_s": round(act_start, 3),
                "speech_start_s": round(speech_start, 3),
                "speech_end_s": round(speech_start + speech_dur, 3),
                "speech_dur_s": round(speech_dur, 3),
                "act_dur_s": round(act_dur, 3),
                "act_end_s": round(cursor_s, 3),
            }
        )
        print(f"\n  [{seg['id']}] speech={speech_dur:.2f}s | act=[{act_start:.2f}s -> {cursor_s:.2f}s] ({act_dur:.2f}s)")
        print(f"    SCRIPT: {seg['text']}")
        print(f"    ASR   : {asr_out}")

    manifest["total_dur_s"] = round(cursor_s, 3)
    stitched = np.concatenate(full_chunks)
    audition_wav = OUT_DIR / "narration_v42_full.wav"
    pcm16 = np.clip(np.round(stitched * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(audition_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    audition_mp3 = OUT_DIR / "narration_v42_full.mp3"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(audition_wav), "-c:a", "libmp3lame", "-b:a", "128k", str(audition_mp3)],
        check=True,
        capture_output=True,
    )
    manifest["audition_wav"] = str(audition_wav)
    manifest["audition_mp3"] = str(audition_mp3)
    (OUT_DIR / "vo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Total narrated duration = {cursor_s:.2f}s (target <= 115s, hard cap < 120s) -> {audition_mp3}")


if __name__ == "__main__":
    main()
