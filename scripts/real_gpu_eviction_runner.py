#!/usr/bin/env python3
"""Real NVIDIA A100-40GB KV-Pool Saturation (>=95%) Eviction Proof:
Stock vLLM 0.6.3.post1 LRUEvictor vs RadixPulse PhaseGuardEvictor.

Runs on Vertex AI Spot a2-highgpu-1g (1x NVIDIA A100-SXM4-40GB, Qwen/Qwen2.5-7B-Instruct BF16)
using vLLM 0.6.3.post1 AsyncLLMEngine with deterministic KV pool wall
(`num_gpu_blocks_override=2048` -> 32,768 KV tokens = 1.750 GiB, exact token-equivalent wall
to Qwen2.5-32B @ 8 GiB, `enforce_eager=True`, `max_model_len=6144`, `max_num_seqs=16`).

Uses a clean 3-stage deterministic flood in balanced order across 4 isolated subprocesses
(`stock_lru` -> `phaseguard` -> `stock_lru` -> `phaseguard`), patching
`vllm.core.block.prefix_caching_block.make_evictor` BEFORE engine boot so zero split-brain occurs:
  - Stage 1 (Agent Establishment): 8 agents establish 2,400-tok prefixes (150 full blocks each
    = 1,200 blocks, ~58.6% of KV pool) and enter TOOL_WAIT simultaneously.
  - Stage 2 (Background Noise Flood): 32 unique 1,408-tok one-shot filler requests
    (2,816 unique blocks = 1.375x KV pool, concurrency <= 6) saturate 100% of KV pool.
  - Stage 3 (Phase Barrier -> Agent Resume): Wait for flood drain + 250ms barrier, then wake
    all 8 agents staggered by 250ms (+128 tool-output tokens) to measure pure resume TTFT
    with zero flood-queue contamination.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import torch

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
GPU_BLOCKS_OVERRIDE = 2048  # 2048 * 16 = 32,768 KV tokens = 1.750 GiB (exact token-equiv to 32B @ 8 GiB)
MAX_PROTECTED_BLOCKS = 1300  # ~63.5% of KV pool -> leaves 748 blocks (>6 concurrent fillers) free at all times
BLOCK_SIZE = 16
NUM_AGENTS = 8
AGENT_PREFIX_TOKENS = 2400  # 150 full 16-token blocks per agent (1,200 blocks total)
AGENT_TOOL_SUFFIX_TOKENS = 128
NUM_FILLERS = 32
FILLER_TOKENS = 1408  # 88 full 16-token blocks per filler (2,816 unique blocks = 1.375x KV pool)
FILLER_CONCURRENCY = 6
SEED = 2027


def log(msg: str) -> None:
    print(f"[EVICT {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (q / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return float(s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo]))


def save_checkpoint(payload: dict[str, Any]) -> None:
    local_out = pathlib.Path("/tmp/real_gpu_eviction_v4.json")
    local_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gcs_uri = os.environ.get("GCS_OUTPUT_URI", "").strip()
    if not gcs_uri:
        return
    if gcs_uri.startswith("gs://"):
        fuse_path = pathlib.Path("/gcs/" + gcs_uri[5:])
        try:
            fuse_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_out, fuse_path)
            log(f"Checkpoint synced via /gcs mount -> {fuse_path}")
            return
        except Exception as exc:
            log(f"  /gcs write fallback ({exc})")
    for cli in (
        ["gcloud", "storage", "cp", str(local_out), gcs_uri, "--quiet"],
        ["gsutil", "cp", str(local_out), gcs_uri],
    ):
        if shutil.which(cli[0]):
            r = subprocess.run(cli, capture_output=True, text=True)
            if r.returncode == 0:
                log(f"Checkpoint uploaded via {cli[0]} -> {gcs_uri}")
                return


def collect_system_info() -> dict[str, Any]:
    gpu_smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "gpu_smi_idle": gpu_smi,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "python_version": sys.version.split()[0],
    }


def query_vram_used_mib() -> int:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    try:
        return int(r.stdout.strip().splitlines()[0].strip())
    except Exception:
        return 0


def install_vllm_and_deps() -> dict[str, Any]:
    log("Installing vLLM 0.6.3.post1 & compatible transformers...")
    t0 = time.perf_counter()
    torch_ver = torch.__version__.split("+")[0]
    pkgs = ["huggingface_hub[hf_transfer]"]
    if torch_ver.startswith("2.4."):
        pkgs = [
            "vllm==0.6.3.post1",
            "transformers>=4.45.0,<4.48.0",
            "tokenizers>=0.20.0,<0.21.0",
            *pkgs,
        ]
    else:
        pkgs = ["vllm", *pkgs]
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary", *pkgs],
        capture_output=True,
        text=True,
    )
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


def _build_deterministic_token_ids(vocab_size: int, seed_int: int, length: int) -> list[int]:
    """Generate deterministic non-special token IDs directly (zero re-tokenization drift)."""
    rng = random.Random(seed_int)
    # Safe printable regular token range for Qwen2.5 tokenizer (1000..120000 avoids all special tokens)
    lo = 1000
    hi = min(120_000, max(2000, vocab_size - 1000))
    return [rng.randrange(lo, hi) for _ in range(length)]


def _get_prefix_hit_rate_gpu(engine: Any) -> float | None:
    try:
        from vllm.utils import Device  # type: ignore[import-not-found]

        inner = engine.engine
        sched = inner.scheduler[0] if isinstance(inner.scheduler, list) else inner.scheduler
        hr = sched.block_manager.get_prefix_cache_hit_rate(Device.GPU)
        if hr is not None and math.isfinite(float(hr)) and float(hr) >= 0.0:
            return round(float(hr), 6)
    except Exception:
        pass
    return None


def _read_gpu_kv_occupancy(alloc: Any, total_blocks: int) -> tuple[float, float, int]:
    """Return (active_usage_pct, total_filled_incl_cached_pct, evictable_blocks)."""
    try:
        free_total = int(alloc.get_num_free_blocks())
        evictable = int(alloc.evictor.num_blocks)
        active = max(0, total_blocks - free_total)
        # Never-filled unused blocks = max(0, free_total - evictable)
        filled = max(active, total_blocks - max(0, free_total - evictable))
        return (
            (active / max(1, total_blocks)) * 100.0,
            (filled / max(1, total_blocks)) * 100.0,
            evictable,
        )
    except Exception:
        return (0.0, 0.0, 0)


async def _gen_tokens(engine: Any, token_ids: list[int], max_tokens: int, req_id: str) -> dict[str, Any]:
    from vllm import SamplingParams  # type: ignore[import-not-found]

    try:
        from vllm.inputs import TokensPrompt  # type: ignore[import-not-found]

        prompt_input: Any = TokensPrompt(prompt_token_ids=token_ids)
    except Exception:
        prompt_input = {"prompt_token_ids": token_ids}

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    output_tokens = 0

    async for out in engine.generate(prompt_input, sp, req_id):
        if out.outputs:
            n_tok = len(out.outputs[0].token_ids)
            if n_tok > 0 and first_tok_t is None:
                first_tok_t = time.perf_counter()
            output_tokens = n_tok

    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) if first_tok_t is not None else (t_end - t0)) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    return {
        "req_id": req_id,
        "ttft_ms": round(ttft_ms, 3),
        "total_ms": round(total_ms, 3),
        "prompt_tokens": len(token_ids),
        "output_tokens": output_tokens,
    }


async def _run_single_replicate(
    mode: str,
    run_tag: str,
    gpu_blocks: int,
    out_json: pathlib.Path,
) -> None:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
    from vllm import AsyncEngineArgs, AsyncLLMEngine  # type: ignore[import-not-found]

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from vllm_evictor import (  # type: ignore[import-not-found]
        compute_vllm_block_hashes,
        locate_gpu_prefix_allocator,
        patch_vllm_make_evictor,
    )

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab_size = int(getattr(tokenizer, "vocab_size", 151_936))

    # Verify our pure-Python hash formula matches vLLM 0.6.3.post1 native PrefixCachingBlock.hash_block_tokens 100%!
    sample_toks = _build_deterministic_token_ids(vocab_size, SEED + 999, 64)
    h_pure = compute_vllm_block_hashes(sample_toks, block_size=BLOCK_SIZE, use_vllm_native=False)
    h_native = compute_vllm_block_hashes(sample_toks, block_size=BLOCK_SIZE, use_vllm_native=True)
    if h_pure != h_native:
        raise RuntimeError(f"Hash mismatch between pure-Python and vLLM native: {h_pure} != {h_native}")
    log(f"[{run_tag}] Verified 100% hash parity with vLLM native PrefixCachingBlock.hash_block_tokens")

    # Monkeypatch make_evictor BEFORE AsyncLLMEngine.from_engine_args -> ZERO split-brain!
    created_evictors, restore_make_evictor = patch_vllm_make_evictor(
        mode=mode,
        max_protected_blocks=MAX_PROTECTED_BLOCKS,
    )

    engine_args = AsyncEngineArgs(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=6144,
        max_num_seqs=16,
        gpu_memory_utilization=0.65,
        num_gpu_blocks_override=gpu_blocks,
        block_size=BLOCK_SIZE,
        enforce_eager=True,
        enable_prefix_caching=True,
        disable_log_requests=True,
    )
    t_boot = time.perf_counter()
    try:
        engine = AsyncLLMEngine.from_engine_args(engine_args)
    finally:
        restore_make_evictor()
    boot_sec = time.perf_counter() - t_boot

    alloc, alloc_loc = locate_gpu_prefix_allocator(engine)
    evictor = alloc.evictor
    if evictor not in created_evictors:
        raise RuntimeError(
            f"Live GPU evictor {type(evictor).__name__} was NOT created by patched make_evictor! "
            f"created={[type(e).__name__ for e in created_evictors]}"
        )
    actual_gpu_blocks = int(engine.engine.cache_config.num_gpu_blocks)
    vram_loaded_mib = query_vram_used_mib()
    log(
        f"[{run_tag}] Booted {boot_sec:.1f}s | gpu_blocks={actual_gpu_blocks} "
        f"({actual_gpu_blocks * BLOCK_SIZE} toks = {actual_gpu_blocks * 896 / (1024 * 1024):.3f} GiB) "
        f"| evictor={alloc_loc} -> {type(evictor).__name__}({evictor.telemetry()['inner_class']}) "
        f"| vram={vram_loaded_mib} MiB"
    )

    # Warmup request unique to run_tag
    warmup_toks = _build_deterministic_token_ids(vocab_size, SEED + abs(hash(run_tag)) % 10_000, 256)
    await _gen_tokens(engine, warmup_toks, max_tokens=8, req_id=f"warmup_{run_tag}")
    await asyncio.sleep(0.15)

    # Build deterministic Stage 1 Agent prefixes, Stage 2 Background fillers, and Stage 3 tool suffixes
    agent_prefixes: list[list[int]] = []
    agent_suffixes: list[list[int]] = []
    agent_hashes_list: list[list[int]] = []
    for a in range(NUM_AGENTS):
        pref = _build_deterministic_token_ids(vocab_size, SEED + 100 + a, AGENT_PREFIX_TOKENS)
        suff = _build_deterministic_token_ids(vocab_size, SEED + 200 + a, AGENT_TOOL_SUFFIX_TOKENS)
        hashes = compute_vllm_block_hashes(pref, block_size=BLOCK_SIZE, use_vllm_native=True)
        agent_prefixes.append(pref)
        agent_suffixes.append(suff)
        agent_hashes_list.append(hashes)
        # Register ground-truth agent hashes on passive observer for BOTH modes!
        evictor.register_agent_hashes(hashes)

    filler_prompts: list[list[int]] = [
        _build_deterministic_token_ids(vocab_size, SEED + 1000 + f, FILLER_TOKENS)
        for f in range(NUM_FILLERS)
    ]

    peak_active_pct = 0.0
    peak_filled_pct = 0.0
    peak_evictable_blocks = 0

    def _sample_kv() -> None:
        nonlocal peak_active_pct, peak_filled_pct, peak_evictable_blocks
        act_p, fill_p, ev_b = _read_gpu_kv_occupancy(alloc, actual_gpu_blocks)
        peak_active_pct = max(peak_active_pct, act_p)
        peak_filled_pct = max(peak_filled_pct, fill_p)
        peak_evictable_blocks = max(peak_evictable_blocks, ev_b)

    async def _poll_kv(stop_evt: asyncio.Event) -> None:
        while not stop_evt.is_set():
            _sample_kv()
            await asyncio.sleep(0.04)

    stop_poll = asyncio.Event()
    poller = asyncio.create_task(_poll_kv(stop_poll))
    t_wall0 = time.perf_counter()

    # =========================================================================
    # STAGE 1: Agent Establishment (8 agents -> enter TOOL_WAIT simultaneously)
    # =========================================================================
    t_s1 = time.perf_counter()
    stage1_recs: list[dict[str, Any]] = []
    for a in range(NUM_AGENTS):
        # In phaseguard mode, protect hashes BEFORE request finishes so when vLLM frees
        # its blocks into evictor.add(), they immediately land in _protected & increment protected_add_hits!
        if mode == "phaseguard":
            evictor.protect(agent_hashes_list[a], ttl_s=180.0)
        rec = await _gen_tokens(engine, agent_prefixes[a], max_tokens=16, req_id=f"{run_tag}_a{a}_s1")
        rec["agent_id"] = a
        rec["stage"] = "stage1_agent_init"
        stage1_recs.append(rec)
        _sample_kv()
    await asyncio.sleep(0.15)
    _sample_kv()
    stage1_sec = time.perf_counter() - t_s1
    t_after_s1 = evictor.telemetry()
    hit_after_s1 = _get_prefix_hit_rate_gpu(engine)

    # HARD SELF-CHECK GATE (abort immediately on zero hash match — zero false-negative GPU waste!)
    expected_agent_blocks = NUM_AGENTS * (AGENT_PREFIX_TOKENS // BLOCK_SIZE)
    if t_after_s1["agent_prefix_adds"] < int(expected_agent_blocks * 0.8):
        raise RuntimeError(
            f"[{run_tag}] HARD GATE FAIL: agent_prefix_adds={t_after_s1['agent_prefix_adds']} "
            f"< 80% of expected {expected_agent_blocks}! Token hashing did not align with vLLM!"
        )
    if mode == "phaseguard" and t_after_s1["protected_add_hits"] < int(expected_agent_blocks * 0.8):
        raise RuntimeError(
            f"[{run_tag}] HARD GATE FAIL: protected_add_hits={t_after_s1['protected_add_hits']} "
            f"< 80% of expected {expected_agent_blocks}! PhaseGuard protect() did not match live vLLM blocks!"
        )
    log(
        f"[{run_tag}] Stage 1 DONE ({stage1_sec:.2f}s) | agent_adds={t_after_s1['agent_prefix_adds']} "
        f"| protected_hits={t_after_s1['protected_add_hits']} | protected_blks={t_after_s1['num_protected_blocks']} "
        f"| peak_filled={peak_filled_pct:.1f}%"
    )

    # =========================================================================
    # STAGE 2: Background Noise Flood (32 unique 1,408-tok requests = 1.375x KV)
    # =========================================================================
    t_s2 = time.perf_counter()
    sem = asyncio.Semaphore(FILLER_CONCURRENCY)
    stage2_recs: list[dict[str, Any]] = []

    async def _run_filler(idx: int) -> None:
        async with sem:
            rec = await _gen_tokens(engine, filler_prompts[idx], max_tokens=16, req_id=f"{run_tag}_bg_{idx}")
            rec["filler_id"] = idx
            rec["stage"] = "stage2_bg_filler"
            stage2_recs.append(rec)
            _sample_kv()

    await asyncio.gather(*(_run_filler(i) for i in range(NUM_FILLERS)))
    stage2_sec = time.perf_counter() - t_s2

    # Clean phase barrier: ensure ZERO flood requests remain in scheduler before waking agents!
    await asyncio.sleep(0.25)
    _sample_kv()
    t_after_s2 = evictor.telemetry()
    log(
        f"[{run_tag}] Stage 2 DONE ({stage2_sec:.2f}s) | evict_tot={t_after_s2['evictions_total']} "
        f"| agent_evicts={t_after_s2['agent_prefix_evictions']} | filler_evicts={t_after_s2['filler_evictions']} "
        f"| saves={t_after_s2['protected_saves']} | peak_filled={peak_filled_pct:.1f}%"
    )

    # =========================================================================
    # STAGE 3: Staggered Agent Resume (+250ms stagger, zero flood queue noise!)
    # =========================================================================
    t_s3 = time.perf_counter()
    stage3_recs: list[dict[str, Any]] = []

    async def _resume_agent(a: int) -> None:
        await asyncio.sleep(a * 0.25)
        full_toks = agent_prefixes[a] + agent_suffixes[a]
        rec = await _gen_tokens(engine, full_toks, max_tokens=32, req_id=f"{run_tag}_a{a}_s3_resume")
        rec["agent_id"] = a
        rec["stage"] = "stage3_agent_resume"
        stage3_recs.append(rec)
        _sample_kv()

    await asyncio.gather(*(_resume_agent(a) for a in range(NUM_AGENTS)))
    stage3_sec = time.perf_counter() - t_s3
    wall_sec = time.perf_counter() - t_wall0

    stop_poll.set()
    await poller
    t_final = evictor.telemetry()
    hit_final = _get_prefix_hit_rate_gpu(engine)
    vram_peak_mib = query_vram_used_mib()

    s1_ttfts = [r["ttft_ms"] for r in stage1_recs]
    bg_ttfts = [r["ttft_ms"] for r in stage2_recs]
    res_ttfts = [r["ttft_ms"] for r in stage3_recs]
    total_prompt_toks = sum(r["prompt_tokens"] for r in stage1_recs + stage2_recs + stage3_recs)
    total_gen_toks = sum(r["output_tokens"] for r in stage1_recs + stage2_recs + stage3_recs)

    # Estimate recomputed agent prefix tokens directly from ground-truth evictions
    evicted_agent_blocks = int(t_after_s2["agent_prefix_evictions"])
    recomputed_agent_prefix_tokens_est = evicted_agent_blocks * BLOCK_SIZE

    result = {
        "mode": mode,
        "run_tag": run_tag,
        "boot_sec": round(boot_sec, 2),
        "wall_sec": round(wall_sec, 3),
        "stage1_sec": round(stage1_sec, 3),
        "stage2_sec": round(stage2_sec, 3),
        "stage3_sec": round(stage3_sec, 3),
        "actual_gpu_blocks": actual_gpu_blocks,
        "kv_pool_tokens": actual_gpu_blocks * BLOCK_SIZE,
        "kv_pool_gib": round(actual_gpu_blocks * 896 / (1024 * 1024), 4),
        "vram_loaded_mib": vram_loaded_mib,
        "vram_peak_mib": vram_peak_mib,
        "evictor_location": alloc_loc,
        "evictor_wrapper_class": type(evictor).__name__,
        "evictor_inner_class": t_final["inner_class"],
        "hash_parity_verified": True,
        "peak_kv_pool_active_pct": round(peak_active_pct, 2),
        "peak_kv_pool_filled_pct": round(peak_filled_pct, 2),
        "peak_evictable_blocks": peak_evictable_blocks,
        "vllm_prefix_hit_rate_after_s1": hit_after_s1,
        "vllm_prefix_hit_rate_final": hit_final,
        "evictor_telemetry_after_s1": t_after_s1,
        "evictor_telemetry_after_s2": t_after_s2,
        "evictor_telemetry_final": t_final,
        "recomputed_agent_prefix_tokens_est": recomputed_agent_prefix_tokens_est,
        "summary": {
            "agent_init_mean_ms": round(statistics.mean(s1_ttfts), 3),
            "agent_init_p95_ms": round(pct(s1_ttfts, 95), 3),
            "bg_filler_mean_ms": round(statistics.mean(bg_ttfts), 3),
            "bg_filler_p50_ms": round(pct(bg_ttfts, 50), 3),
            "bg_filler_p95_ms": round(pct(bg_ttfts, 95), 3),
            "agent_resume_mean_ms": round(statistics.mean(res_ttfts), 3),
            "agent_resume_p50_ms": round(pct(res_ttfts, 50), 3),
            "agent_resume_p95_ms": round(pct(res_ttfts, 95), 3),
            "agent_resume_max_ms": round(max(res_ttfts), 3),
            "total_prompt_tokens": total_prompt_toks,
            "total_gen_tokens": total_gen_toks,
            "throughput_total_tok_s": round((total_prompt_toks + total_gen_toks) / max(0.001, wall_sec), 2),
        },
        "stage1_requests": stage1_recs,
        "stage2_requests": stage2_recs,
        "stage3_requests": stage3_recs,
    }
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log(
        f"[{run_tag}] COMPLETE | resume P50={result['summary']['agent_resume_p50_ms']:.1f}ms "
        f"P95={result['summary']['agent_resume_p95_ms']:.1f}ms "
        f"| bg P50={result['summary']['bg_filler_p50_ms']:.1f}ms P95={result['summary']['bg_filler_p95_ms']:.1f}ms "
        f"| prefix_hit={hit_final} | agent_evicts={t_after_s2['agent_prefix_evictions']}"
    )


def _aggregate_replicates(reps: list[dict[str, Any]]) -> dict[str, Any]:
    def _avg(path_fn) -> float:
        vals = [float(path_fn(r)) for r in reps]
        return round(statistics.mean(vals), 3)

    hit_vals = [float(r["vllm_prefix_hit_rate_final"]) for r in reps if r.get("vllm_prefix_hit_rate_final") is not None]
    return {
        "num_replicates": len(reps),
        "evictor_inner_class": reps[0]["evictor_inner_class"],
        "peak_kv_pool_filled_pct_mean": _avg(lambda r: r["peak_kv_pool_filled_pct"]),
        "peak_kv_pool_active_pct_mean": _avg(lambda r: r["peak_kv_pool_active_pct"]),
        "evictions_total_mean": _avg(lambda r: r["evictor_telemetry_final"]["evictions_total"]),
        "agent_prefix_evictions_mean": _avg(lambda r: r["evictor_telemetry_after_s2"]["agent_prefix_evictions"]),
        "filler_evictions_mean": _avg(lambda r: r["evictor_telemetry_after_s2"]["filler_evictions"]),
        "protected_saves_mean": _avg(lambda r: r["evictor_telemetry_final"]["protected_saves"]),
        "protected_add_hits_mean": _avg(lambda r: r["evictor_telemetry_after_s1"]["protected_add_hits"]),
        "evictions_protected_preempted_mean": _avg(lambda r: r["evictor_telemetry_final"]["evictions_protected_preempted"]),
        "zero_free_blocks_events_mean": _avg(lambda r: r["evictor_telemetry_final"]["zero_free_blocks_events"]),
        "vllm_prefix_hit_rate_final_mean": round(statistics.mean(hit_vals), 6) if hit_vals else None,
        "agent_resume_mean_ms": _avg(lambda r: r["summary"]["agent_resume_mean_ms"]),
        "agent_resume_p50_ms": _avg(lambda r: r["summary"]["agent_resume_p50_ms"]),
        "agent_resume_p95_ms": _avg(lambda r: r["summary"]["agent_resume_p95_ms"]),
        "bg_filler_mean_ms": _avg(lambda r: r["summary"]["bg_filler_mean_ms"]),
        "bg_filler_p50_ms": _avg(lambda r: r["summary"]["bg_filler_p50_ms"]),
        "bg_filler_p95_ms": _avg(lambda r: r["summary"]["bg_filler_p95_ms"]),
        "wall_sec_mean": _avg(lambda r: r["wall_sec"]),
        "stage3_sec_mean": _avg(lambda r: r["stage3_sec"]),
        "throughput_total_tok_s_mean": _avg(lambda r: r["summary"]["throughput_total_tok_s"]),
        "recomputed_agent_prefix_tokens_est_mean": _avg(lambda r: r["recomputed_agent_prefix_tokens_est"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["stock_lru", "phaseguard"], default=None)
    parser.add_argument("--run-tag", type=str, default="rep")
    parser.add_argument("--gpu-blocks", type=int, default=GPU_BLOCKS_OVERRIDE)
    parser.add_argument("--out", type=str, default="/tmp/evict_worker.json")
    args = parser.parse_args()

    if args.worker is not None:
        asyncio.run(_run_single_replicate(args.worker, args.run_tag, args.gpu_blocks, pathlib.Path(args.out)))
        return

    payload: dict[str, Any] = {
        "schema_version": "4.0.0-real-gpu-eviction",
        "experiment": "real_a100_vllm_kv_pool_saturation_eviction_proof",
        "model_id": MODEL_ID,
        "kv_pool_saturation_definition": (
            f"KV pool occupancy under constrained num_gpu_blocks_override={GPU_BLOCKS_OVERRIDE} "
            f"({GPU_BLOCKS_OVERRIDE * BLOCK_SIZE} KV tokens = {GPU_BLOCKS_OVERRIDE * 896 / (1024 * 1024):.3f} GiB; "
            "NOT 95% of 40 GiB total HBM)"
        ),
        "workload_config": {
            "num_gpu_blocks_override": GPU_BLOCKS_OVERRIDE,
            "max_protected_blocks": MAX_PROTECTED_BLOCKS,
            "block_size": BLOCK_SIZE,
            "num_agents": NUM_AGENTS,
            "agent_prefix_tokens": AGENT_PREFIX_TOKENS,
            "agent_tool_suffix_tokens": AGENT_TOOL_SUFFIX_TOKENS,
            "num_fillers": NUM_FILLERS,
            "filler_tokens": FILLER_TOKENS,
            "filler_concurrency": FILLER_CONCURRENCY,
            "balanced_order": ["stock_lru_r1", "phaseguard_r1", "stock_lru_r2", "phaseguard_r2"],
            "seed": SEED,
        },
        "system_info": collect_system_info(),
    }
    log(f"System info: {payload['system_info']}")
    payload["deps"] = install_vllm_and_deps()
    save_checkpoint(payload)

    schedule = [
        ("stock_lru", "stock_lru_r1"),
        ("phaseguard", "phaseguard_r1"),
        ("stock_lru", "stock_lru_r2"),
        ("phaseguard", "phaseguard_r2"),
    ]
    replicates: dict[str, list[dict[str, Any]]] = {"stock_lru": [], "phaseguard": []}
    for mode, tag in schedule:
        out_path = pathlib.Path(f"/tmp/evict_{tag}.json")
        log(f"Launching isolated subprocess: {tag} (mode={mode})...")
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--worker",
            mode,
            "--run-tag",
            tag,
            "--gpu-blocks",
            str(GPU_BLOCKS_OVERRIDE),
            "--out",
            str(out_path),
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"Subprocess {tag} failed with exit code {res.returncode}")
        rep_data = json.loads(out_path.read_text(encoding="utf-8"))
        replicates[mode].append(rep_data)
        payload["replicates"] = replicates
        save_checkpoint(payload)

    agg_stock = _aggregate_replicates(replicates["stock_lru"])
    agg_pg = _aggregate_replicates(replicates["phaseguard"])

    # Hard scientific validity assertions
    assert agg_stock["agent_prefix_evictions_mean"] >= 1.0, (
        f"Stock LRU did not evict agent prefixes: {agg_stock}"
    )
    assert agg_pg["agent_prefix_evictions_mean"] == 0.0, (
        f"PhaseGuard evicted protected agent prefixes: {agg_pg}"
    )

    def _rel_pct(base: float, cand: float) -> float:
        return round(((cand - base) / base) * 100.0, 2) if base > 0 else 0.0

    comparison = {
        "agent_resume_mean_delta_pct": _rel_pct(agg_stock["agent_resume_mean_ms"], agg_pg["agent_resume_mean_ms"]),
        "agent_resume_p50_delta_pct": _rel_pct(agg_stock["agent_resume_p50_ms"], agg_pg["agent_resume_p50_ms"]),
        "agent_resume_p95_delta_pct": _rel_pct(agg_stock["agent_resume_p95_ms"], agg_pg["agent_resume_p95_ms"]),
        "bg_filler_mean_delta_pct": _rel_pct(agg_stock["bg_filler_mean_ms"], agg_pg["bg_filler_mean_ms"]),
        "bg_filler_p50_delta_pct": _rel_pct(agg_stock["bg_filler_p50_ms"], agg_pg["bg_filler_p50_ms"]),
        "bg_filler_p95_delta_pct": _rel_pct(agg_stock["bg_filler_p95_ms"], agg_pg["bg_filler_p95_ms"]),
        "wall_sec_delta_pct": _rel_pct(agg_stock["wall_sec_mean"], agg_pg["wall_sec_mean"]),
        "stage3_sec_delta_pct": _rel_pct(agg_stock["stage3_sec_mean"], agg_pg["stage3_sec_mean"]),
        "throughput_delta_pct": _rel_pct(agg_stock["throughput_total_tok_s_mean"], agg_pg["throughput_total_tok_s_mean"]),
        "prefix_hit_rate_delta_pp": (
            round((agg_pg["vllm_prefix_hit_rate_final_mean"] - agg_stock["vllm_prefix_hit_rate_final_mean"]) * 100.0, 2)
            if agg_pg["vllm_prefix_hit_rate_final_mean"] is not None
            and agg_stock["vllm_prefix_hit_rate_final_mean"] is not None
            else None
        ),
        "assertions_passed": {
            "stock_agent_prefix_evictions_ge_1": agg_stock["agent_prefix_evictions_mean"] >= 1.0,
            "phaseguard_protected_evictions_eq_0": agg_pg["agent_prefix_evictions_mean"] == 0.0,
            "kv_pool_saturated_ge_95_pct": (
                agg_stock["peak_kv_pool_filled_pct_mean"] >= 95.0
                and agg_pg["peak_kv_pool_filled_pct_mean"] >= 95.0
            ),
        },
    }

    payload["aggregate"] = {
        "stock_lru": agg_stock,
        "phaseguard": agg_pg,
        "comparison": comparison,
    }
    payload["status"] = "COMPLETE"
    save_checkpoint(payload)
    log("=== ALL 4 BALANCED REPLICATES COMPLETE ===")
    log(json.dumps(payload["aggregate"], indent=2))


if __name__ == "__main__":
    main()
