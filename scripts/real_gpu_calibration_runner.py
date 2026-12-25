#!/usr/bin/env python3
"""Real NVIDIA GPU Hardware Calibration & in-process vLLM AsyncLLMEngine Agentic Validator.

Runs cleanly inside a single Vertex AI Spot A100-40GB CustomJob (zero HTTP/FastAPI/anyio stack):
  Phase 1 (Hardware Microbenchmarks — pure PyTorch + Linux uncached I/O):
    - Pinned Host<->Device PCIe H2D & D2H bandwidth + 4 MiB linear-fit intercept (3 repeat blocks)
    - Uncached local SSD seq/rand 4 MiB read/write bandwidth + 4 KiB random latency p50/p95
    - Concurrent H2D DMA vs BF16 Qwen2.5-7B-sized decode compute interference coefficient
  Phase 2 (Real vLLM AsyncLLMEngine + Qwen/Qwen2.5-7B-Instruct BF16 Multi-Turn Trace Replay):
    - Each vLLM run executes in a clean worker subprocess (`--vllm-worker`) so CUDA memory releases 100% cleanly:
      - Run A (Capacity-Wall, util=0.44, prefix_caching=ON) + microprobes (8-tok overhead, 2048-tok prefill, batch-1 ITL)
      - Run B (Abundant KV, util=0.85, prefix_caching=ON) on identical paired workload
      - Run C (Capacity-Wall, util=0.44, prefix_caching=OFF) pure cold recompute baseline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch


OUT_PATH = pathlib.Path(os.environ.get("CAL_OUTPUT_PATH", "/tmp/real_gpu_calibration.json"))
GCS_URI = os.environ.get("GCS_OUTPUT_URI", "").strip()
MODEL_ID = os.environ.get("CAL_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")


def log(msg: str) -> None:
    print(f"[CAL {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return float(s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo]))


def linear_fit_overhead_and_bw(size_bytes_list: list[int], median_ms_list: list[float]) -> tuple[float, float]:
    n = len(size_bytes_list)
    xs = [float(b) for b in size_bytes_list]
    ys = [float(m) for m in median_ms_list]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / max(sxx, 1e-12)
    intercept = max(0.0, my - slope * mx)
    bw = (1000.0 / slope) if slope > 0 else 0.0
    return intercept, bw


def save_checkpoint(payload: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if GCS_URI:
        if GCS_URI.startswith("gs://"):
            gcs_fuse = pathlib.Path("/gcs") / GCS_URI[5:]
            if gcs_fuse.parent.parent.exists():
                try:
                    gcs_fuse.parent.mkdir(parents=True, exist_ok=True)
                    gcs_fuse.write_text(OUT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
                    log(f"Checkpoint written via /gcs mount -> {gcs_fuse}")
                    return
                except Exception as exc:
                    log(f"[warn] /gcs write failed ({exc}); falling back to CLI...")
        for cmd in (["gcloud", "storage", "cp", str(OUT_PATH), GCS_URI], ["gsutil", "cp", str(OUT_PATH), GCS_URI]):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if res.returncode == 0:
                    log(f"Checkpoint uploaded -> {GCS_URI}")
                    return
            except FileNotFoundError:
                continue
        log(f"[warn] Could not upload checkpoint to {GCS_URI}; saved locally at {OUT_PATH}")


def collect_system_info() -> dict[str, Any]:
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    df_out = subprocess.check_output(["df", "-h", "/tmp"], text=True).strip()
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_smi": smi,
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gib": round(props.total_memory / (1024**3), 3),
        "sm": f"{props.major}.{props.minor}",
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "tmp_disk": df_out.splitlines()[-1] if df_out else "",
    }


def bench_pcie_pinned() -> dict[str, Any]:
    log("Phase 1A: Pinned PCIe H2D & D2H microbenchmark...")
    sizes_mib = [0.875, 4.0, 16.0, 64.0, 256.0]
    sizes_bytes = [int(round(s * 1024 * 1024)) for s in sizes_mib]
    res: dict[str, Any] = {"sizes_mib": sizes_mib, "h2d": {}, "d2h": {}}

    for direction in ("h2d", "d2h"):
        block_bws: list[float] = []
        block_ovs: list[float] = []
        per_size_summary: list[dict[str, Any]] = []
        all_medians_by_block: list[list[float]] = [[] for _ in range(3)]

        for sz_mib, sz_b in zip(sizes_mib, sizes_bytes):
            host = torch.empty(sz_b, dtype=torch.uint8, pin_memory=True)
            dev = torch.empty(sz_b, dtype=torch.uint8, device="cuda")
            host.fill_(42)
            torch.cuda.synchronize()

            for _ in range(5):
                if direction == "h2d":
                    dev.copy_(host, non_blocking=False)
                else:
                    host.copy_(dev, non_blocking=False)
            torch.cuda.synchronize()

            trials_all: list[float] = []
            for blk in range(3):
                blk_ms: list[float] = []
                for _ in range(15):
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    if direction == "h2d":
                        dev.copy_(host, non_blocking=True)
                    else:
                        host.copy_(dev, non_blocking=True)
                    ev_e.record()
                    torch.cuda.synchronize()
                    blk_ms.append(float(ev_s.elapsed_time(ev_e)))
                all_medians_by_block[blk].append(statistics.median(blk_ms))
                trials_all.extend(blk_ms)

            med_all = statistics.median(trials_all)
            per_size_summary.append(
                {
                    "size_mib": sz_mib,
                    "size_bytes": sz_b,
                    "median_ms": round(med_all, 5),
                    "p95_ms": round(pct(trials_all, 95.0), 5),
                    "eff_gb_s": round((sz_b / (med_all / 1000.0)) / 1e9, 3),
                }
            )
            del host, dev
            torch.cuda.empty_cache()

        for blk in range(3):
            ov_ms, bw = linear_fit_overhead_and_bw(sizes_bytes, all_medians_by_block[blk])
            block_ovs.append(ov_ms)
            block_bws.append(bw)

        res[direction] = {
            "per_size": per_size_summary,
            "bw_bytes_per_s_median": round(statistics.median(block_bws), 2),
            "bw_gb_s_median": round(statistics.median(block_bws) / 1e9, 3),
            "bw_gb_s_min": round(min(block_bws) / 1e9, 3),
            "bw_gb_s_max": round(max(block_bws) / 1e9, 3),
            "overhead_ms_median": round(statistics.median(block_ovs), 5),
            "overhead_ms_min": round(min(block_ovs), 5),
            "overhead_ms_max": round(max(block_ovs), 5),
        }
        log(
            f"  PCIe {direction.upper()}: bw={res[direction]['bw_gb_s_median']:.2f} GB/s "
            f"[{res[direction]['bw_gb_s_min']:.2f}, {res[direction]['bw_gb_s_max']:.2f}], "
            f"overhead={res[direction]['overhead_ms_median']:.4f} ms"
        )
    return res


def _drop_page_cache(fd: int, size_bytes: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        os.posix_fadvise(fd, 0, size_bytes, os.POSIX_FADV_DONTNEED)


def bench_local_ssd() -> dict[str, Any]:
    log("Phase 1B: Local SSD uncached I/O microbenchmark...")
    total_mib = 1024
    chunk_b = 4 * 1024 * 1024
    num_chunks = total_mib // 4
    total_bytes = num_chunks * chunk_b
    payload = os.urandom(chunk_b)

    with tempfile.NamedTemporaryFile(dir="/tmp", prefix="rp_ssd_", delete=True) as tf:
        path = tf.name
        write_bws: list[float] = []
        for _ in range(3):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            t0 = time.perf_counter()
            for _c in range(64):
                os.write(fd, payload)
            os.fsync(fd)
            dt = time.perf_counter() - t0
            os.close(fd)
            write_bws.append((64 * chunk_b) / dt)

        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        for _ in range(num_chunks):
            os.write(fd, payload)
        os.fsync(fd)
        _drop_page_cache(fd, total_bytes)
        os.close(fd)

        seq_read_bws: list[float] = []
        for _ in range(3):
            fd = os.open(path, os.O_RDONLY)
            _drop_page_cache(fd, total_bytes)
            t0 = time.perf_counter()
            read_total = 0
            while True:
                buf = os.read(fd, chunk_b)
                if not buf:
                    break
                read_total += len(buf)
            dt = time.perf_counter() - t0
            _drop_page_cache(fd, total_bytes)
            os.close(fd)
            seq_read_bws.append(read_total / dt)

        rng = random.Random(2027)
        rand4m_bws: list[float] = []
        rand4m_lat_ms: list[float] = []
        for _ in range(3):
            fd = os.open(path, os.O_RDONLY)
            _drop_page_cache(fd, total_bytes)
            offsets = [rng.randrange(num_chunks) * chunk_b for _ in range(64)]
            t0 = time.perf_counter()
            for off in offsets:
                ts = time.perf_counter()
                os.pread(fd, chunk_b, off)
                rand4m_lat_ms.append((time.perf_counter() - ts) * 1000.0)
            dt = time.perf_counter() - t0
            _drop_page_cache(fd, total_bytes)
            os.close(fd)
            rand4m_bws.append((len(offsets) * chunk_b) / dt)

        fd = os.open(path, os.O_RDONLY)
        _drop_page_cache(fd, total_bytes)
        rand4k_ms: list[float] = []
        for _ in range(300):
            off = rng.randrange(total_bytes // 4096) * 4096
            ts = time.perf_counter()
            os.pread(fd, 4096, off)
            rand4k_ms.append((time.perf_counter() - ts) * 1000.0)
        os.close(fd)

    out = {
        "seq_read_bw_bytes_per_s_median": round(statistics.median(seq_read_bws), 2),
        "seq_read_gb_s_median": round(statistics.median(seq_read_bws) / 1e9, 3),
        "seq_read_gb_s_min": round(min(seq_read_bws) / 1e9, 3),
        "seq_read_gb_s_max": round(max(seq_read_bws) / 1e9, 3),
        "rand_4mib_read_gb_s_median": round(statistics.median(rand4m_bws) / 1e9, 3),
        "rand_4mib_read_p50_ms": round(pct(rand4m_lat_ms, 50.0), 4),
        "rand_4mib_read_p95_ms": round(pct(rand4m_lat_ms, 95.0), 4),
        "seq_write_gb_s_median": round(statistics.median(write_bws) / 1e9, 3),
        "rand_4k_overhead_p50_ms": round(pct(rand4k_ms, 50.0), 4),
        "rand_4k_overhead_p95_ms": round(pct(rand4k_ms, 95.0), 4),
    }
    log(
        f"  SSD: seq_read={out['seq_read_gb_s_median']:.3f} GB/s, "
        f"rand_4MiB={out['rand_4mib_read_gb_s_median']:.3f} GB/s, "
        f"seq_write={out['seq_write_gb_s_median']:.3f} GB/s, "
        f"4K_p50={out['rand_4k_overhead_p50_ms']:.4f} ms"
    )
    return out


def bench_dma_compute_interference() -> dict[str, Any]:
    log("Phase 1C: Concurrent H2D DMA vs BF16 decode compute interference...")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    x = torch.randn((4, 3584), device="cuda", dtype=dtype)
    w1 = torch.randn((3584, 18944), device="cuda", dtype=dtype)
    w2 = torch.randn((18944, 3584), device="cuda", dtype=dtype)
    host_dma = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    dev_dma = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    s_comp = torch.cuda.Stream()
    s_dma = torch.cuda.Stream()

    def _run_decode_step() -> None:
        for _ in range(14):
            h = x @ w1
            _ = h @ w2

    with torch.cuda.stream(s_comp):
        for _ in range(5):
            _run_decode_step()
    torch.cuda.synchronize()

    solo_ms: list[float] = []
    for _ in range(30):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s_comp):
            ev0.record(s_comp)
            _run_decode_step()
            ev1.record(s_comp)
        s_comp.synchronize()
        solo_ms.append(float(ev0.elapsed_time(ev1)))

    conc_ms: list[float] = []
    for _ in range(30):
        with torch.cuda.stream(s_dma):
            dev_dma.copy_(host_dma, non_blocking=True)
            dev_dma.copy_(host_dma, non_blocking=True)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s_comp):
            ev0.record(s_comp)
            _run_decode_step()
            ev1.record(s_comp)
        s_comp.synchronize()
        s_dma.synchronize()
        conc_ms.append(float(ev0.elapsed_time(ev1)))

    del x, w1, w2, host_dma, dev_dma
    torch.cuda.empty_cache()

    solo_med = statistics.median(solo_ms)
    conc_med = statistics.median(conc_ms)
    slowdown_pct = ((conc_med - solo_med) / max(solo_med, 1e-6)) * 100.0
    out = {
        "solo_decode_proxy_p50_ms": round(solo_med, 4),
        "solo_decode_proxy_p95_ms": round(pct(solo_ms, 95.0), 4),
        "concurrent_h2d_decode_proxy_p50_ms": round(conc_med, 4),
        "concurrent_h2d_decode_proxy_p95_ms": round(pct(conc_ms, 95.0), 4),
        "dma_interference_slowdown_pct": round(slowdown_pct, 2),
    }
    log(f"  DMA interference: solo={solo_med:.3f}ms vs with_H2D={conc_med:.3f}ms ({slowdown_pct:+.2f}%)")
    return out


def install_vllm_and_deps() -> dict[str, Any]:
    log("Phase 2 prep: Installing vLLM & compatible transformers (zero HTTP stack needed)...")
    t0 = time.perf_counter()
    torch_ver = torch.__version__.split("+")[0]
    pkgs = ["huggingface_hub[hf_transfer]"]
    if torch_ver.startswith("2.4."):
        pkgs = ["vllm==0.6.3.post1", "transformers>=4.45.0,<4.48.0", "tokenizers>=0.20.0,<0.21.0", *pkgs]
    else:
        pkgs = ["vllm", *pkgs]
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary", *pkgs]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"vllm install failed: {res.stderr[-1200:]}")
    import transformers  # type: ignore[import-not-found]
    import vllm  # type: ignore[import-not-found]

    dt = time.perf_counter() - t0
    log(f"  vLLM {vllm.__version__} + transformers {transformers.__version__} ready in {dt:.1f}s")
    return {
        "vllm_version": str(vllm.__version__),
        "transformers_version": str(transformers.__version__),
        "install_sec": round(dt, 1),
    }


def _make_exact_token_text(tokenizer: Any, seed_label: str, target_tokens: int) -> str:
    rng = random.Random(seed_label)
    vocab_words = [
        "system", "kernel", "memory", "cache", "prefix", "block", "latency", "throughput",
        "tensor", "matrix", "stream", "worker", "queue", "scheduler", "budget", "signal",
        "trace", "metric", "vector", "bucket", "index", "layer", "graph", "agent",
        "branch", "verify", "module", "packet", "buffer", "channel", "window", "token",
    ]
    raw_words = [f"{seed_label}"] + [
        f"{vocab_words[rng.randrange(len(vocab_words))]}{rng.randrange(10, 999)}"
        for _ in range(int(target_tokens * 1.4))
    ]
    ids = tokenizer.encode(" ".join(raw_words), add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


async def _gen_one(engine: Any, prompt: str, max_tokens: int, req_id: str) -> dict[str, Any]:
    from vllm import SamplingParams  # type: ignore[import-not-found]

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    tok_times: list[float] = []
    last_tok_cnt = 0
    prompt_tokens = 0
    output_tokens = 0

    async for out in engine.generate(prompt, sp, req_id):
        if out.prompt_token_ids is not None:
            prompt_tokens = len(out.prompt_token_ids)
        if out.outputs:
            n_tok = len(out.outputs[0].token_ids)
            if n_tok > last_tok_cnt:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                tok_times.append(now)
                last_tok_cnt = n_tok
            output_tokens = n_tok

    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) if first_tok_t is not None else (t_end - t0)) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    itl_ms = ((tok_times[-1] - tok_times[0]) / (len(tok_times) - 1) * 1000.0) if len(tok_times) >= 2 else 0.0
    return {
        "ttft_ms": round(ttft_ms, 3),
        "total_ms": round(total_ms, 3),
        "itl_mean_ms": round(itl_ms, 3),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
    }


def _get_prefix_hit_rate_safe(engine: Any) -> float | None:
    try:
        inner = engine.engine
        sched = inner.scheduler[0] if isinstance(inner.scheduler, list) else inner.scheduler
        bm = sched.block_manager
        hr = bm.get_prefix_cache_hit_rate()
        if hr is not None and math.isfinite(float(hr)) and float(hr) >= 0.0:
            return round(float(hr), 6)
    except Exception:
        pass
    return None


async def _run_worker_async(
    run_tag: str,
    gpu_mem_util: float,
    enable_prefix_caching: bool,
    run_microprobes: bool,
    num_bg_scans: int,
    out_json: pathlib.Path,
) -> None:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
    from vllm import AsyncEngineArgs, AsyncLLMEngine  # type: ignore[import-not-found]

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    engine_args = AsyncEngineArgs(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=6144,
        max_num_seqs=16,
        gpu_memory_utilization=gpu_mem_util,
        block_size=16,
        enforce_eager=True,
        enable_prefix_caching=enable_prefix_caching,
        disable_log_requests=True,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    gpu_blocks = int(engine.engine.cache_config.num_gpu_blocks)
    kv_tokens_cap = gpu_blocks * 16
    kv_gib = round((kv_tokens_cap * 57_344) / (1024**3), 4)
    server_meta = {
        "gpu_memory_utilization": gpu_mem_util,
        "enable_prefix_caching": enable_prefix_caching,
        "allocated_gpu_blocks": gpu_blocks,
        "allocated_kv_tokens": kv_tokens_cap,
        "allocated_kv_gib": kv_gib,
    }
    log(f"  [worker:{run_tag}] AsyncLLMEngine ready: {server_meta}")

    # Warmup
    w_txt = _make_exact_token_text(tokenizer, f"warmup_{run_tag}", 64)
    for w_i in range(2):
        await _gen_one(engine, w_txt, 8, f"warm_{run_tag}_{w_i}")

    microprobes: dict[str, Any] | None = None
    if run_microprobes:
        log(f"  [worker:{run_tag}] Running microprobes (8-tok overhead + 2048-tok prefill + batch-1 ITL)...")
        tiny_ttfts: list[float] = []
        for i in range(10):
            txt = _make_exact_token_text(tokenizer, f"tiny_{i}", 8)
            r = await _gen_one(engine, txt, 1, f"tiny_{i}")
            tiny_ttfts.append(r["ttft_ms"])

        cold_ttfts: list[float] = []
        cold_itls: list[float] = []
        cold_ptoks: list[int] = []
        for i in range(8):
            txt = _make_exact_token_text(tokenizer, f"cold2k_{i}", 2048)
            r = await _gen_one(engine, txt, 32, f"cold2k_{i}")
            cold_ttfts.append(r["ttft_ms"])
            if r["itl_mean_ms"] > 0:
                cold_itls.append(r["itl_mean_ms"])
            cold_ptoks.append(r["prompt_tokens"])

        tiny_med = statistics.median(tiny_ttfts)
        cold_med = statistics.median(cold_ttfts)
        itl_med = statistics.median(cold_itls) if cold_itls else 0.0
        ptok_med = statistics.median(cold_ptoks)
        prefill_only_ms = max(1.0, cold_med - tiny_med)
        prefill_tps = (max(1.0, ptok_med - 8.0) / prefill_only_ms) * 1000.0
        engine_overhead_ms = max(0.0, tiny_med - itl_med)
        microprobes = {
            "tiny_8tok_ttft_p50_ms": round(tiny_med, 3),
            "tiny_8tok_ttft_p95_ms": round(pct(tiny_ttfts, 95.0), 3),
            "cold_2048tok_ttft_p50_ms": round(cold_med, 3),
            "cold_2048tok_ttft_p95_ms": round(pct(cold_ttfts, 95.0), 3),
            "cold_prompt_tokens_median": int(ptok_med),
            "measured_prefill_tokens_per_s": round(prefill_tps, 1),
            "measured_base_decode_step_ms": round(itl_med, 3),
            "measured_engine_http_overhead_ms": round(engine_overhead_ms, 3),
            "batch1_itl_p50_ms": round(itl_med, 3),
            "batch1_itl_p95_ms": round(pct(cold_itls, 95.0), 3),
        }
        log(f"  [worker:{run_tag}] Microprobes: {microprobes}")

    # Scale paired background scans from Run A's actual GPU KV capacity if num_bg_scans <= 0
    bg_n = num_bg_scans if num_bg_scans > 0 else max(28, min(60, int(kv_tokens_cap / 1536) + 12))
    num_sessions, num_turns = 8, 4
    log(f"  [worker:{run_tag}] Replaying {num_sessions}x{num_turns} agent turns + {bg_n} bg scans...")

    sys_prompt = _make_exact_token_text(tokenizer, f"{run_tag}_sys_shared", 1024)
    sess_tasks = [_make_exact_token_text(tokenizer, f"{run_tag}_s{s}_task", 512) for s in range(num_sessions)]
    sess_obs = [
        [_make_exact_token_text(tokenizer, f"{run_tag}_s{s}_t{t}_obs", 512) for t in range(num_turns)]
        for s in range(num_sessions)
    ]
    bg_prompts = [_make_exact_token_text(tokenizer, f"{run_tag}_bg_{i}", 1536) for i in range(bg_n)]

    rng = random.Random(2027)
    sess_start_delays = [round(i * 0.45, 3) for i in range(num_sessions)]
    sess_waits = [[round(rng.uniform(0.9, 1.8), 3) for _ in range(num_turns - 1)] for _ in range(num_sessions)]
    bg_delays = sorted(round(rng.uniform(0.6, 8.5), 3) for _ in range(bg_n))

    records: list[dict[str, Any]] = []
    t_epoch = time.perf_counter()

    async def _agent_session(s_idx: int) -> None:
        await asyncio.sleep(sess_start_delays[s_idx])
        prompt = sys_prompt + "\n" + sess_tasks[s_idx]
        prev_ptok = 0
        for turn in range(num_turns):
            submit_ms = (time.perf_counter() - t_epoch) * 1000.0
            r = await _gen_one(engine, prompt, 24, f"{run_tag}_s{s_idx:02d}_t{turn}")
            records.append(
                {
                    "req_id": f"s{s_idx:02d}_t{turn}",
                    "session_id": f"agent_{s_idx:02d}",
                    "turn": turn,
                    "is_background": False,
                    "submit_offset_ms": round(submit_ms, 2),
                    "expected_shared_prefix_tokens": 1024 if turn == 0 else prev_ptok,
                    **r,
                }
            )
            prev_ptok = r["prompt_tokens"]
            if turn < num_turns - 1:
                await asyncio.sleep(sess_waits[s_idx][turn])
                prompt = prompt + "\n" + sess_obs[s_idx][turn]

    async def _bg_scan(b_idx: int) -> None:
        await asyncio.sleep(bg_delays[b_idx])
        submit_ms = (time.perf_counter() - t_epoch) * 1000.0
        r = await _gen_one(engine, bg_prompts[b_idx], 16, f"{run_tag}_bg_{b_idx:02d}")
        records.append(
            {
                "req_id": f"bg_{b_idx:02d}",
                "session_id": f"bg_{b_idx:02d}",
                "turn": 0,
                "is_background": True,
                "submit_offset_ms": round(submit_ms, 2),
                "expected_shared_prefix_tokens": 0,
                **r,
            }
        )

    tasks = [asyncio.create_task(_agent_session(i)) for i in range(num_sessions)]
    tasks.extend(asyncio.create_task(_bg_scan(j)) for j in range(bg_n))
    await asyncio.gather(*tasks)

    records.sort(key=lambda r: r["submit_offset_ms"])
    all_ttft = [r["ttft_ms"] for r in records]
    res_ttft = [r["ttft_ms"] for r in records if (not r["is_background"] and r["turn"] > 0)]
    bg_ttft = [r["ttft_ms"] for r in records if r["is_background"]]
    hit_rate = _get_prefix_hit_rate_safe(engine)

    payload = {
        "server": server_meta,
        "microprobes": microprobes,
        "paired_bg_scans": bg_n,
        "run_tag": run_tag,
        "num_requests": len(records),
        "all_ttft_mean_ms": round(statistics.mean(all_ttft), 3),
        "all_ttft_p50_ms": round(pct(all_ttft, 50.0), 3),
        "all_ttft_p95_ms": round(pct(all_ttft, 95.0), 3),
        "agent_resume_ttft_mean_ms": round(statistics.mean(res_ttft), 3),
        "agent_resume_ttft_p50_ms": round(pct(res_ttft, 50.0), 3),
        "agent_resume_ttft_p95_ms": round(pct(res_ttft, 95.0), 3),
        "bg_scan_ttft_mean_ms": round(statistics.mean(bg_ttft), 3),
        "bg_scan_ttft_p95_ms": round(pct(bg_ttft, 95.0), 3),
        "vllm_prefix_cache_hit_rate": hit_rate,
        "requests": records,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(
        f"  [worker:{run_tag}] DONE: all_p95={payload['all_ttft_p95_ms']}ms, "
        f"resume_mean={payload['agent_resume_ttft_mean_ms']}ms, "
        f"resume_p95={payload['agent_resume_ttft_p95_ms']}ms, hit_rate={hit_rate}"
    )


def _invoke_worker(run_tag: str, util: float, prefix_on: bool, microprobes: bool, bg_scans: int) -> dict[str, Any]:
    out_file = pathlib.Path(f"/tmp/vllm_worker_{run_tag}.json")
    if out_file.exists():
        out_file.unlink()
    cmd = [
        sys.executable,
        __file__,
        "--vllm-worker",
        "--run-tag", run_tag,
        "--gpu-mem-util", f"{util:.2f}",
        "--num-bg-scans", str(bg_scans),
        "--worker-out", str(out_file),
    ]
    if prefix_on:
        cmd.append("--prefix-on")
    if microprobes:
        cmd.append("--microprobes")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"vLLM worker {run_tag} exited with code {res.returncode}")
    return json.loads(out_file.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-worker", action="store_true")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--gpu-mem-util", type=float, default=0.44)
    ap.add_argument("--prefix-on", action="store_true")
    ap.add_argument("--microprobes", action="store_true")
    ap.add_argument("--num-bg-scans", type=int, default=0)
    ap.add_argument("--worker-out", default="/tmp/worker_out.json")
    args = ap.parse_args()

    if args.vllm_worker:
        asyncio.run(
            _run_worker_async(
                args.run_tag,
                args.gpu_mem_util,
                args.prefix_on,
                args.microprobes,
                args.num_bg_scans,
                pathlib.Path(args.worker_out),
            )
        )
        return 0

    t_start = time.perf_counter()
    results: dict[str, Any] = {
        "schema_version": "radixpulse_real_gpu_calibration_v1",
        "model_id": MODEL_ID,
        "model_kv_bytes_per_token": 57_344,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system": collect_system_info(),
        "phase1_microbenchmarks": {},
        "phase2_vllm_validation": {},
        "errors": [],
    }
    log(f"System: {results['system']['gpu_smi']}")

    # Phase 1: Hardware microbenchmarks
    results["phase1_microbenchmarks"]["pcie_pinned"] = bench_pcie_pinned()
    results["phase1_microbenchmarks"]["local_ssd"] = bench_local_ssd()
    results["phase1_microbenchmarks"]["dma_compute_interference"] = bench_dma_compute_interference()
    save_checkpoint(results)

    # Phase 2: In-process vLLM AsyncLLMEngine worker subprocesses
    try:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        results["phase2_vllm_validation"]["install"] = install_vllm_and_deps()

        log("Phase 2A: Worker Run A (Capacity-Wall util=0.44, prefix_caching=ON + microprobes)...")
        run_a = _invoke_worker("wall_on", 0.44, True, True, 0)
        paired_bg = int(run_a.get("paired_bg_scans", 37))
        results["phase2_vllm_validation"]["engine_microprobes"] = run_a.pop("microprobes")
        results["phase2_vllm_validation"]["run_a_wall_prefix_on"] = run_a
        save_checkpoint(results)

        log(f"Phase 2B: Worker Run B (Abundant KV util=0.85, prefix_caching=ON, paired_bg={paired_bg})...")
        run_b = _invoke_worker("abundant_on", 0.85, True, False, paired_bg)
        run_b.pop("microprobes", None)
        results["phase2_vllm_validation"]["run_b_abundant_prefix_on"] = run_b
        save_checkpoint(results)

        log(f"Phase 2C: Worker Run C (Capacity-Wall util=0.44, prefix_caching=OFF, paired_bg={paired_bg})...")
        run_c = _invoke_worker("wall_off", 0.44, False, False, paired_bg)
        run_c.pop("microprobes", None)
        results["phase2_vllm_validation"]["run_c_wall_prefix_off"] = run_c
        save_checkpoint(results)
    except Exception as exc:
        log(f"[ERROR] Phase 2 failed: {exc}")
        results["errors"].append(str(exc))

    results["elapsed_total_sec"] = round(time.perf_counter() - t_start, 2)
    results["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_checkpoint(results)
    log(f"ALL DONE in {results['elapsed_total_sec']}s | errors={len(results['errors'])}")
    return 0 if not results["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
