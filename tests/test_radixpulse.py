"""Comprehensive verification suite for RadixPulse physical invariants, causality, and CLI."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from radixpulse import (
    ALL_REGIMES,
    GIB,
    PATHOLOGICAL_REGIME,
    POLICY_NAMES,
    PRODUCTION_REGIMES,
    HardwareConfig,
    KVCacheSimulator,
    TraceEvent,
    cli,
    compute_prefix_keys,
    generate_regime_trace,
    load_trace_jsonl,
    save_trace_jsonl,
    simulate_trace,
    validate_trace_events,
)

BPB = 4 * 1024 * 1024  # 4 MiB per 16-token Qwen2.5-32B BF16 block


def _llm_event(
    event_id: str,
    ts: float,
    session_id: str,
    block_ids: list[str],
    output_block_ids: list[str] | None = None,
    *,
    prompt_tokens: int | None = None,
    branch_id: str = "main",
    parent_session_id: str | None = None,
    phase: str = "REASONING_STEP",
    regime: str = "unit_test",
) -> TraceEvent:
    out_ids = list(output_block_ids) if output_block_ids is not None else []
    p_tok = prompt_tokens if prompt_tokens is not None else len(block_ids) * 16
    return TraceEvent(
        event_id=event_id,
        timestamp_ms=ts,
        event_type="LLM_STEP",
        regime=regime,
        session_id=session_id,
        parent_session_id=parent_session_id,
        branch_id=branch_id,
        phase=phase,
        prompt_tokens=p_tok,
        output_tokens=len(out_ids) * 16,
        block_ids=list(block_ids),
        output_block_ids=out_ids,
    )


# ---------------------------------------------------------------------------
# 1. Hardware Constants & RSI-010 Validation
# ---------------------------------------------------------------------------


def test_qwen25_32b_default_hardware_constants() -> None:
    cfg = HardwareConfig()
    assert cfg.block_size_tokens == 16
    assert cfg.kv_bytes_per_token == 262_144
    assert cfg.kv_bytes_per_block == 4_194_304
    assert cfg.l1_hbm_capacity_bytes == 8 * GIB
    assert cfg.l2_dram_capacity_bytes == 16 * GIB
    assert cfg.l3_ssd_capacity_bytes == 256 * GIB
    assert cfg.l1_capacity_blocks == 2_048
    assert cfg.l2_capacity_blocks == 4_096
    assert cfg.l3_capacity_blocks == 65_536
    assert cfg.l2_pcie_bw_bytes_per_s == 32e9
    assert cfg.l3_nvme_bw_bytes_per_s == 6e9
    assert cfg.l2_access_overhead_ms == 0.35
    assert cfg.l3_access_overhead_ms == 1.80
    assert cfg.prefill_tokens_per_s == 12_000.0
    assert cfg.base_decode_step_ms == 12.0


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_rsi010_rejects_nan_and_inf(bad_val: float) -> None:
    with pytest.raises(ValueError):
        HardwareConfig(l2_pcie_bw_bytes_per_s=bad_val)
    with pytest.raises(ValueError):
        HardwareConfig(l3_nvme_bw_bytes_per_s=bad_val)
    with pytest.raises(ValueError):
        HardwareConfig(prefill_tokens_per_s=bad_val)
    with pytest.raises(ValueError):
        HardwareConfig(l2_access_overhead_ms=bad_val)
    with pytest.raises(ValueError):
        HardwareConfig(base_decode_step_ms=bad_val)
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e1",
            timestamp_ms=bad_val,
            event_type="SESSION_COMPLETE",
            regime="test",
            session_id="s1",
        )
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e2",
            timestamp_ms=10.0,
            event_type="TOOL_CALL_EMIT",
            regime="test",
            session_id="s1",
            expected_tool_wait_ms=bad_val,
        )


def test_rsi010_rejects_negative_and_zero_invalid_domains() -> None:
    with pytest.raises(ValueError):
        HardwareConfig(block_size_tokens=0)
    with pytest.raises(ValueError):
        HardwareConfig(kv_bytes_per_token=-1)
    with pytest.raises(ValueError):
        HardwareConfig(l1_hbm_capacity_bytes=BPB - 1)  # smaller than 1 block
    with pytest.raises(ValueError):
        HardwareConfig(l2_dram_capacity_bytes=-1)
    with pytest.raises(ValueError):
        HardwareConfig(l3_ssd_capacity_bytes=-1024)
    with pytest.raises(ValueError):
        HardwareConfig(l2_pcie_bw_bytes_per_s=0.0)
    with pytest.raises(ValueError):
        HardwareConfig(l3_nvme_bw_bytes_per_s=-1e9)
    with pytest.raises(ValueError):
        HardwareConfig(prefill_tokens_per_s=0.0)
    with pytest.raises(ValueError):
        HardwareConfig(l2_access_overhead_ms=-0.01)
    with pytest.raises(ValueError):
        HardwareConfig(base_decode_step_ms=-1.0)
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e1",
            timestamp_ms=-0.1,
            event_type="SESSION_COMPLETE",
            regime="test",
            session_id="s1",
        )


def test_rsi010_rejects_booleans_as_ints_or_floats() -> None:
    with pytest.raises(ValueError):
        HardwareConfig(block_size_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HardwareConfig(kv_bytes_per_token=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HardwareConfig(l1_hbm_capacity_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HardwareConfig(l2_pcie_bw_bytes_per_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e1",
            timestamp_ms=True,  # type: ignore[arg-type]
            event_type="SESSION_COMPLETE",
            regime="test",
            session_id="s1",
        )
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e2",
            timestamp_ms=1.0,
            event_type="SUBAGENT_FANOUT",
            regime="test",
            session_id="s1",
            fanout_width=True,  # type: ignore[arg-type]
        )


def test_rsi010_rejects_non_monotonic_trace_timestamps(tmp_path: Path) -> None:
    e1 = _llm_event("e1", 100.0, "s1", ["a"])
    e2 = _llm_event("e2", 99.9, "s1", ["a", "b"])
    with pytest.raises(ValueError, match="Non-monotonic"):
        validate_trace_events([e1, e2])
    with pytest.raises(ValueError, match="Non-monotonic"):
        simulate_trace([e1, e2], policy="LRU")
    with pytest.raises(ValueError, match="Non-monotonic"):
        save_trace_jsonl([e1, e2], tmp_path / "bad.jsonl")

    # Write a non-monotonic JSONL directly and confirm load_trace_jsonl rejects it
    bad_file = tmp_path / "raw_bad.jsonl"
    bad_file.write_text(
        json.dumps(e1.to_dict()) + "\n" + json.dumps(e2.to_dict()) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-monotonic"):
        load_trace_jsonl(bad_file)


def test_rsi010_rejects_request_exceeding_l1_capacity() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=4 * BPB, l2_dram_capacity_bytes=8 * BPB, l3_ssd_capacity_bytes=16 * BPB)
    oversized = _llm_event("e1", 0.0, "s1", ["b0", "b1", "b2", "b3"], ["o0"])  # 5 blocks > 4 blocks L1
    with pytest.raises(ValueError, match="exceeds L1 capacity"):
        simulate_trace([oversized], policy="PhaseGuard-KV", config=cfg)


def test_rsi010_invalid_event_type_phase_and_empty_llm_step() -> None:
    with pytest.raises(ValueError):
        TraceEvent(event_id="e1", timestamp_ms=0.0, event_type="UNKNOWN_EVT", regime="t", session_id="s1")
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e2", timestamp_ms=0.0, event_type="SESSION_COMPLETE", regime="t", session_id="s1", phase="BAD"
        )
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e3", timestamp_ms=0.0, event_type="LLM_STEP", regime="t", session_id="s1", prompt_tokens=0, block_ids=["a"]
        )
    with pytest.raises(ValueError):
        TraceEvent(
            event_id="e4", timestamp_ms=0.0, event_type="LLM_STEP", regime="t", session_id="s1", prompt_tokens=16, block_ids=[]
        )


# ---------------------------------------------------------------------------
# 2. Radix Prefix Causality & Contiguous Prefix Matching
# ---------------------------------------------------------------------------


def test_radix_prefix_key_causality_and_determinism() -> None:
    k_a1 = compute_prefix_keys(["A1", "SHARED_CHUNK"])
    k_a2 = compute_prefix_keys(["A2", "SHARED_CHUNK"])
    # Exact formula check against SPEC.md Section 3
    expected_0 = hashlib.sha256(b"ROOT|A1").hexdigest()[:20]
    expected_1 = hashlib.sha256(f"{expected_0}|SHARED_CHUNK".encode("utf-8")).hexdigest()[:20]
    assert k_a1 == [expected_0, expected_1]
    # Identical token chunk after different prefix MUST yield distinct prefix keys
    assert k_a1[1] != k_a2[1]

    # Output chain matches next turn prompt chain identically
    out_keys = compute_prefix_keys(["OUT_0", "OUT_1"], parent_prefix_key=k_a1[-1])
    next_turn_keys = compute_prefix_keys(["A1", "SHARED_CHUNK", "OUT_0", "OUT_1"])
    assert next_turn_keys[2:] == out_keys

    # Simulator check: second request with different prefix NEVER hits SHARED_CHUNK
    res = simulate_trace(
        [
            _llm_event("e1", 0.0, "s1", ["A1", "SHARED_CHUNK"]),
            _llm_event("e2", 10.0, "s2", ["A2", "SHARED_CHUNK"]),
        ],
        policy="RadixLRU",
    )
    assert res.steps[1].l1_hit_blocks == 0
    assert res.steps[1].recompute_blocks == 2


def test_contiguous_prefix_match_stops_at_middle_miss() -> None:
    """If an interior block is evicted from all tiers under flat LRU while its suffix remains,
    prefix matching MUST stop at the first missing block and recompute the entire remaining suffix."""
    # L1=3 blocks, L2=0, L3=0 (L1-only) with flat LRU:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=3 * BPB, l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=0)
    # Step 1 inserts [k0, k1, k2] into L1 (LRU order: k0 oldest, k1 middle, k2 newest)
    # Step 2 touches a brand-new single block [x0], evicting k0 (oldest in flat LRU!) -> L1 holds [k1, k2, x0]
    # Step 3 requests [k0, k1, k2]: k0 is MISSING -> MUST stop at index 0 and recompute all 3 blocks!
    evts = [
        _llm_event("e1", 0.0, "s1", ["A", "B", "C"]),
        _llm_event("e2", 10.0, "s2", ["X"]),
        _llm_event("e3", 20.0, "s1", ["A", "B", "C"]),
    ]
    res = simulate_trace(evts, policy="LRU", config=cfg, verify_invariants=True, deep_invariants=True)
    assert res.steps[2].l1_hit_blocks == 0
    assert res.steps[2].l2_hit_blocks == 0
    assert res.steps[2].l3_hit_blocks == 0
    assert res.steps[2].recompute_blocks == 3

    # Also test middle miss at index 1 (k0 hits, k1 misses, k2 orphaned in L1)
    cfg2 = HardwareConfig(l1_hbm_capacity_bytes=4 * BPB, l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=0)
    evts2 = [
        _llm_event("e1", 0.0, "s1", ["A", "B", "C"]),  # L1 LRU: A, B, C
        _llm_event("e2", 10.0, "s2", ["A"]),  # touch A -> L1 LRU: B, C, A
        _llm_event("e3", 20.0, "s3", ["X", "Y"]),  # needs 2 slots -> evicts B! L1 holds C, A, X, Y (after evicting B)
        _llm_event("e4", 30.0, "s1", ["A", "B", "C"]),  # A hits in L1, B misses -> STOP at 1, recompute B & C!
    ]
    res2 = simulate_trace(evts2, policy="LRU", config=cfg2, verify_invariants=True, deep_invariants=True)
    assert res2.steps[3].l1_hit_blocks == 1  # only A
    assert res2.steps[3].recompute_blocks == 2  # B and C both recomputed despite C sitting in L1


# ---------------------------------------------------------------------------
# 3. Closed-Form Textbook Algebra Checks (< 1e-9 Tolerance)
# ---------------------------------------------------------------------------


def test_textbook_algebra_single_step_cold_prefill() -> None:
    cfg = HardwareConfig()
    evts = [_llm_event("e1", 50.0, "s1", [f"b{i}" for i in range(10)], prompt_tokens=160)]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    step = res.steps[0]
    expected_prefill = (160 / 12_000.0) * 1000.0
    expected_ttft = 12.0 + expected_prefill
    assert step.recompute_blocks == 10
    assert res.l2_read_bytes == 0
    assert res.l3_read_bytes == 0
    assert abs(step.prefill_ms - expected_prefill) < 1e-9
    assert abs(step.ttft_ms - expected_ttft) < 1e-9


def test_textbook_algebra_two_step_l2_promotion() -> None:
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=6 * BPB,
        l2_dram_capacity_bytes=12 * BPB,
        l3_ssd_capacity_bytes=12 * BPB,
    )
    # Step 1: s1 inserts 4 blocks into L1
    # Step 2: s2 inserts 6 blocks into L1 -> forces all 4 blocks of s1 to demote L1 -> L2
    # Step 3: s1 arrives with same 4 blocks + 2 new blocks (96 prompt tokens, 64 matched, 32 uncached)
    evts = [
        _llm_event("e1", 0.0, "s1", ["p0", "p1", "p2", "p3"]),
        _llm_event("e2", 100.0, "s2", [f"q{i}" for i in range(6)]),
        _llm_event("e3", 200.0, "s1", ["p0", "p1", "p2", "p3", "p4", "p5"]),
    ]
    res = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True, deep_invariants=True)
    s3 = res.steps[2]
    expected_l2_bytes = 4 * BPB
    expected_l2_ms = 0.35 + (expected_l2_bytes / 32e9) * 1000.0
    expected_prefill_ms = (32 / 12_000.0) * 1000.0
    expected_ttft_ms = 12.0 + expected_l2_ms + expected_prefill_ms

    assert s3.l1_hit_blocks == 0
    assert s3.l2_hit_blocks == 4
    assert s3.l3_hit_blocks == 0
    assert s3.recompute_blocks == 2
    assert res.l2_read_bytes == expected_l2_bytes
    assert res.l3_read_bytes == 0
    assert abs(s3.l2_stall_ms - expected_l2_ms) < 1e-9
    assert abs(s3.prefill_ms - expected_prefill_ms) < 1e-9
    assert abs(s3.ttft_ms - expected_ttft_ms) < 1e-9


def test_textbook_algebra_l3_nvme_overlap_with_l2_pcie() -> None:
    """Verify L2 PCIe and L3 NVMe overlap via max(l2_stall_ms, l3_stall_ms)."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=4 * BPB,
        l3_ssd_capacity_bytes=16 * BPB,
    )
    # Step 1: s1 inserts [a0, a1, a2, a3] into L1
    # Step 2: s2 inserts 4 blocks -> demotes a3, a2, a1, a0 (leaf-first) into L2
    # Step 3: s3 inserts 2 blocks -> demotes 2 of s2 into L2, pushing a3, a2 (leaves in L2!) into L3!
    #   Now a0, a1 are in L2; a2, a3 are in L3!
    # Step 4: s1 arrives with [a0, a1, a2, a3] (full 4-block match: 2 L2 + 2 L3, 0 uncached)
    evts = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("e2", 100.0, "s2", ["b0", "b1", "b2", "b3"]),
        _llm_event("e3", 200.0, "s3", ["c0", "c1"]),
        _llm_event("e4", 300.0, "s1", ["a0", "a1", "a2", "a3"]),
    ]
    res = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True, deep_invariants=True)
    s4 = res.steps[3]
    assert s4.l1_hit_blocks == 0
    assert s4.l2_hit_blocks == 2
    assert s4.l3_hit_blocks == 2
    assert s4.recompute_blocks == 0

    expected_l2_ms = 0.35 + (2 * BPB / 32e9) * 1000.0
    expected_l3_ms = 1.80 + (2 * BPB / 6e9) * 1000.0
    expected_ttft = 12.0 + max(expected_l2_ms, expected_l3_ms) + 0.0
    assert res.l2_read_bytes == 2 * BPB
    assert res.l3_read_bytes == 2 * BPB
    assert abs(s4.l2_stall_ms - expected_l2_ms) < 1e-9
    assert abs(s4.l3_stall_ms - expected_l3_ms) < 1e-9
    assert abs(s4.ttft_ms - expected_ttft) < 1e-9


def test_textbook_algebra_serialized_nvme_bus_queuing() -> None:
    """Two L3 reads arriving 1 ms apart MUST serialize on nvme_bus_free_ms."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=4 * BPB,
        l3_ssd_capacity_bytes=32 * BPB,
    )
    evts = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("e2", 10.0, "s2", ["b0", "b1", "b2", "b3"]),
        _llm_event("e3", 20.0, "s3", ["c0", "c1", "c2", "c3"]),  # pushes s1 to L3, s2 to L2
        _llm_event("e4", 30.0, "s4", ["d0", "d1", "d2", "d3"]),  # pushes s2 to L3, s3 to L2
        _llm_event("e5", 100.0, "s1", ["a0", "a1", "a2", "a3"]),  # L3 read 4 blocks
        _llm_event("e6", 101.0, "s2", ["b0", "b1", "b2", "b3"]),  # arrives 1ms later -> must queue!
    ]
    res = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True)
    xfer = 1.80 + (4 * BPB / 6e9) * 1000.0  # ~4.596 ms
    assert abs(res.steps[4].l3_stall_ms - xfer) < 1e-9
    # Second request starts when first finishes at 100 + xfer, finishes at 100 + 2*xfer -> stall = (100 + 2*xfer) - 101
    expected_second_stall = (100.0 + 2.0 * xfer) - 101.0
    assert abs(res.steps[5].l3_stall_ms - expected_second_stall) < 1e-9


def test_textbook_algebra_async_prefetch_full_and_partial_overlap() -> None:
    # Full overlap: prefetch finishes well before LLM_STEP -> 0 L2 stall
    cfg_full = HardwareConfig(
        l1_hbm_capacity_bytes=16 * BPB,
        l2_dram_capacity_bytes=32 * BPB,
        l3_ssd_capacity_bytes=32 * BPB,
    )
    evts_full = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("e2", 10.0, "s2", [f"x{i}" for i in range(16)]),  # flushes s1 to L2
        TraceEvent(
            event_id="e3",
            timestamp_ms=100.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=["a0", "a1", "a2", "a3"],
            lead_time_ms=40.0,
        ),
        _llm_event("e4", 140.0, "s1", ["a0", "a1", "a2", "a3", "a4"]),
    ]
    res_full = simulate_trace(evts_full, policy="PhaseGuard-KV", config=cfg_full, verify_invariants=True)
    assert res_full.prefetch_bytes == 4 * BPB
    assert res_full.wasted_prefetch_bytes == 0
    assert res_full.steps[2].l1_hit_blocks == 4
    assert res_full.steps[2].l2_hit_blocks == 0
    assert res_full.steps[2].l2_stall_ms == 0.0

    # Partial overlap: 64-block prefetch takes 0.35 + (64*4MiB / 32e9)*1000 = 8.738608 ms, lead time = 3.0 ms
    cfg_part = HardwareConfig(
        l1_hbm_capacity_bytes=256 * BPB,
        l2_dram_capacity_bytes=512 * BPB,
        l3_ssd_capacity_bytes=512 * BPB,
    )
    s1_blocks = [f"p{i}" for i in range(64)]
    evts_part = [
        _llm_event("e1", 0.0, "s1", s1_blocks),
        _llm_event("e2", 10.0, "s2", [f"f{i}" for i in range(256)]),  # flushes s1 to L2
        TraceEvent(
            event_id="e3",
            timestamp_ms=200.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=s1_blocks,
            lead_time_ms=3.0,
        ),
        _llm_event("e4", 203.0, "s1", s1_blocks + ["p_new"]),
    ]
    res_part = simulate_trace(evts_part, policy="PhaseGuard-KV", config=cfg_part, verify_invariants=True)
    dma_ms = 0.35 + (64 * BPB / 32e9) * 1000.0
    expected_partial_stall = (200.0 + dma_ms) - 203.0
    assert expected_partial_stall > 0.0
    assert res_part.prefetch_bytes == 64 * BPB
    assert res_part.wasted_prefetch_bytes == 0
    assert abs(res_part.steps[2].l2_stall_ms - expected_partial_stall) < 1e-9


def test_wasted_prefetch_accounting_evicted_and_unused_end_of_run() -> None:
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=16 * BPB,
        l2_dram_capacity_bytes=32 * BPB,
        l3_ssd_capacity_bytes=32 * BPB,
    )
    # Case A: Trace ends right after PREFETCH_HINT without ever hitting prefetched blocks
    evts_unused = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("e2", 10.0, "s2", [f"x{i}" for i in range(16)]),
        TraceEvent(
            event_id="e3",
            timestamp_ms=50.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=["a0", "a1", "a2", "a3"],
            lead_time_ms=25.0,
        ),
    ]
    res_unused = simulate_trace(evts_unused, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    assert res_unused.prefetch_bytes == 4 * BPB
    assert res_unused.wasted_prefetch_bytes == 4 * BPB
    assert res_unused.prefetch_waste_rate == 1.0

    # Case B: Prefetched blocks get evicted by another huge request before s1 ever arrives
    evts_evicted = evts_unused + [
        _llm_event("e4", 100.0, "s3", [f"y{i}" for i in range(16)]),  # completely overwrites L1 after DMA completes
    ]
    res_evicted = simulate_trace(evts_evicted, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    assert res_evicted.prefetch_bytes == 4 * BPB
    assert res_evicted.wasted_prefetch_bytes == 4 * BPB


# ---------------------------------------------------------------------------
# 4. Full Per-Step Invariant Proofs Across All 30 Ablation Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", PRODUCTION_REGIMES)
@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_strict_invariants_all_30_ablation_runs(regime: str, policy_name: str) -> None:
    """Acceptance Criteria 1, 2, 3: Strict byte conservation, tier exclusivity, refcount zero-leak,
    and pin cap verified at EVERY SINGLE EVENT STEP across all 5 regimes x 6 policies."""
    events = generate_regime_trace(regime, seed=2027)
    res = simulate_trace(events, policy=policy_name, verify_invariants=True)
    assert res.invariants_verified is True
    assert res.num_llm_steps > 0
    assert 0 <= res.peak_l1_used_bytes <= res.config.l1_hbm_capacity_bytes
    assert 0 <= res.peak_l2_used_bytes <= res.config.l2_dram_capacity_bytes
    assert 0 <= res.peak_l3_used_bytes <= res.config.l3_ssd_capacity_bytes
    assert 0 <= res.peak_l1_pinned_bytes <= int(0.50 * res.config.l1_hbm_capacity_bytes)


@pytest.mark.parametrize("policy_name", ("RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"))
def test_deep_radix_hierarchy_invariants_per_step(policy_name: str) -> None:
    """Verify exact children_in_tier_count and parent-above-child tier monotonicity at every step."""
    for regime in ("speculative_branch_prune", "mixed_production_diurnal"):
        events = generate_regime_trace(regime, seed=2027)
        res = simulate_trace(events, policy=policy_name, verify_invariants=True, deep_invariants=True)
        assert res.invariants_verified is True


def test_active_request_never_evicts_own_prefix_and_refcount_zero_leak() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=8 * BPB, l2_dram_capacity_bytes=8 * BPB, l3_ssd_capacity_bytes=8 * BPB)
    evts = [
        _llm_event("e1", 0.0, "s1", [f"a{i}" for i in range(6)], ["ao0", "ao1"]),  # exact 8/8 L1
        _llm_event("e2", 10.0, "s2", [f"b{i}" for i in range(8)]),  # exact 8/8 L1 -> evicts all s1
        _llm_event("e3", 20.0, "s1", [f"a{i}" for i in range(6)] + ["ao0", "ao1"]),  # reloads all 8 from L2
    ]
    for pol in POLICY_NAMES:
        sim = KVCacheSimulator(config=cfg, policy=pol)
        res = sim.run(evts, verify_invariants=True, deep_invariants=True)
        assert sum(b.ref_count for b in sim.blocks.values()) == 0
        assert res.steps[2].l2_hit_blocks == 8


# ---------------------------------------------------------------------------
# 5. Determinism & Causal Zero-Time-Travel Proofs
# ---------------------------------------------------------------------------


def test_deterministic_bit_equality() -> None:
    events = generate_regime_trace("mixed_production_diurnal", seed=2027)
    for pol in ("RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"):
        r1 = simulate_trace(events, policy=pol, record_timeline=True)
        r2 = simulate_trace(events, policy=pol, record_timeline=True)
        assert json.dumps(r1.summary_dict(), sort_keys=True) == json.dumps(r2.summary_dict(), sort_keys=True)
        assert [s.ttft_ms for s in r1.steps] == [s.ttft_ms for s in r2.steps]
        assert [f.to_dict() for f in r1.timeline] == [f.to_dict() for f in r2.timeline]


def test_causal_zero_time_travel_mutation_proof() -> None:
    """Mutating ALL future events (t > t_cut) MUST produce bit-identical state and metrics
    for every single event at t <= t_cut, mathematically proving zero oracle peeking."""
    orig_events = generate_regime_trace("mixed_production_diurnal", seed=2027)
    cut_idx = len(orig_events) // 2
    t_cut = orig_events[cut_idx].timestamp_ms
    # Find the last index with timestamp <= t_cut
    prefix_end = cut_idx
    while prefix_end + 1 < len(orig_events) and orig_events[prefix_end + 1].timestamp_ms <= t_cut:
        prefix_end += 1

    # Construct a heavily mutated future strictly after t_cut
    mutated_events = copy.deepcopy(orig_events[: prefix_end + 1])
    # Append wildly different future events: extra prunes, fanouts, and huge random queries
    base_t = t_cut + 50.0
    for j in range(25):
        mutated_events.append(
            _llm_event(
                f"mut_{j:03d}",
                base_t + j * 40.0,
                f"mut_sess_{j:03d}",
                [f"mut_blk_{j}_{k}" for k in range(120)],
                [f"mut_out_{j}_{k}" for k in range(16)],
                regime="mixed_production_diurnal",
            )
        )

    res_orig = simulate_trace(orig_events, policy="PhaseGuard-KV", record_timeline=True)
    res_mut = simulate_trace(mutated_events, policy="PhaseGuard-KV", record_timeline=True)

    # Every timeline frame at t <= t_cut MUST be bit-identical
    orig_prefix_frames = [f.to_dict() for f in res_orig.timeline[: prefix_end + 1]]
    mut_prefix_frames = [f.to_dict() for f in res_mut.timeline[: prefix_end + 1]]
    assert orig_prefix_frames == mut_prefix_frames

    # Every StepRecord at t <= t_cut MUST be bit-identical
    orig_prefix_steps = [s.to_dict() for s in res_orig.steps if s.timestamp_ms <= t_cut]
    mut_prefix_steps = [s.to_dict() for s in res_mut.steps if s.timestamp_ms <= t_cut]
    assert len(orig_prefix_steps) > 50
    assert orig_prefix_steps == mut_prefix_steps


# ---------------------------------------------------------------------------
# 6. PhaseGuard-KV Causal Mechanism Unit & Stress Proofs
# ---------------------------------------------------------------------------


def test_pin_budget_cap_and_anti_deadlock_flood() -> None:
    """Flood 30 simultaneous TOOL_WAIT sessions (expected_tool_wait_ms=5000):
    pin cap NEVER exceeds 50% of L1 HBM, and a subsequent giant LLM_STEP (> 50% L1) NEVER deadlocks."""
    cfg = HardwareConfig()  # 8 GiB = 2,048 blocks; 50% cap = 1,024 blocks = 4 GiB
    evts: list[TraceEvent] = []
    t = 0.0
    for i in range(30):
        blks = [f"flood_s{i:02d}_b{j:03d}" for j in range(160)]  # 30 * 160 = 4,800 blocks > 2,048
        evts.append(_llm_event(f"f_llm_{i:02d}", t, f"s{i:02d}", blks))
        t += 5.0
        evts.append(
            TraceEvent(
                event_id=f"f_tool_{i:02d}",
                timestamp_ms=t,
                event_type="TOOL_CALL_EMIT",
                regime="unit_test",
                session_id=f"s{i:02d}",
                block_ids=blks,
                expected_tool_wait_ms=5000.0,
            )
        )
        t += 5.0

    # Immediately launch a giant active request consuming 1,800 / 2,048 blocks (87.9% of L1 -> MUST preempt pins!)
    giant_blks = [f"giant_b{j:04d}" for j in range(1800)]
    evts.append(_llm_event("f_giant", t + 10.0, "giant_sess", giant_blks))

    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True, deep_invariants=True)
    assert res.peak_l1_pinned_bytes == 1024 * BPB  # hit exact 50% cap without ever exceeding it
    assert res.peak_l1_pinned_bytes <= int(0.50 * cfg.l1_hbm_capacity_bytes)
    assert res.steps[-1].prompt_blocks == 1800
    assert res.invariants_verified is True


def test_tool_wait_pin_expiry_cap_and_noisy_prior_in_traces() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=32 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    blks = ["p0", "p1", "p2", "p3"]
    evts = [
        _llm_event("e1", 100.0, "s1", blks),
        TraceEvent(
            event_id="e2",
            timestamp_ms=110.0,
            event_type="TOOL_CALL_EMIT",
            regime="unit_test",
            session_id="s1",
            block_ids=blks,
            expected_tool_wait_ms=20_000.0,  # 1.5*20000 = 30000 -> MUST cap at 6000.0 ms (expires at 6110.0)
        ),
    ]
    sim.run(evts, verify_invariants=True)
    assert sim.policy.get_pinned_l1_bytes(6109.9) == 4 * BPB
    assert sim.policy.get_pinned_l1_bytes(6110.0) == 0

    # Verify multi_turn_tool_loop traces emit genuinely noisy priors (never exact actual waits)
    trace = generate_regime_trace("multi_turn_tool_loop", seed=2027)
    last_tool_emit: dict[str, tuple[float, float]] = {}
    checked_pairs = 0
    for evt in trace:
        if evt.event_type == "TOOL_CALL_EMIT":
            last_tool_emit[evt.session_id] = (evt.timestamp_ms, evt.expected_tool_wait_ms)
        elif evt.event_type == "PREFETCH_HINT" and evt.session_id in last_tool_emit:
            emit_t, prior_ms = last_tool_emit.pop(evt.session_id)
            actual_wait = evt.timestamp_ms - emit_t
            assert actual_wait > 0.0
            assert abs(prior_ms - actual_wait) >= 1.0  # strictly noisy prior, never exact future knowledge
            assert 20.0 <= evt.lead_time_ms <= 45.0
            checked_pairs += 1
    assert checked_pairs >= 100


def test_branch_pruned_shedding_preserves_shared_sibling_trunks() -> None:
    """Acceptance Criterion 9: BRANCH_PRUNED frees unshared private branch blocks without incrementing
    l2_write_bytes/l3_write_bytes, while NEVER deleting shared parent trunk blocks used by surviving siblings."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=64 * BPB, l2_dram_capacity_bytes=64 * BPB, l3_ssd_capacity_bytes=64 * BPB)
    trunk = [f"trunk_{i}" for i in range(10)]
    b1_priv = [f"b1_{i}" for i in range(6)]
    b2_priv = [f"b2_{i}" for i in range(6)]
    b3_priv = [f"b3_{i}" for i in range(6)]

    evts = [
        _llm_event("e1", 0.0, "tot0", trunk, branch_id="main"),
        _llm_event("e2", 10.0, "tot0", trunk + b1_priv, ["b1_out"], branch_id="b1"),
        _llm_event("e3", 20.0, "tot0", trunk + b2_priv, ["b2_out"], branch_id="b2"),
        _llm_event("e4", 30.0, "tot0", trunk + b3_priv, ["b3_out"], branch_id="b3"),
        TraceEvent(
            event_id="e5",
            timestamp_ms=40.0,
            event_type="BRANCH_PRUNED",
            regime="unit_test",
            session_id="tot0",
            branch_id="b1",
            block_ids=trunk + b1_priv + ["b1_out"],
        ),
        TraceEvent(
            event_id="e6",
            timestamp_ms=45.0,
            event_type="BRANCH_PRUNED",
            regime="unit_test",
            session_id="tot0",
            branch_id="b2",
            block_ids=trunk + b2_priv + ["b2_out"],
        ),
        # Surviving sibling b3 continues and MUST hit all 17 blocks (10 trunk + 6 b3_priv + 1 b3_out) in L1!
        _llm_event("e7", 60.0, "tot0", trunk + b3_priv + ["b3_out", "b3_next"], branch_id="b3"),
    ]

    res_pg = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True, deep_invariants=True)
    # Exactly (6+1) + (6+1) = 14 dead private branch blocks shed directly without L2/L3 writes
    assert res_pg.shed_bytes == 14 * BPB
    assert res_pg.l2_write_bytes == 0
    assert res_pg.l3_write_bytes == 0
    assert res_pg.steps[-1].l1_hit_blocks == 17
    assert res_pg.steps[-1].recompute_blocks == 1

    # Baseline RadixLRU does not shed dead branches
    res_radix = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True)
    assert res_radix.shed_bytes == 0


def test_subagent_fanout_trunk_protection() -> None:
    """SUBAGENT_FANOUT protects parent trunk in L1 across intervening noise scans."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=32 * BPB, l2_dram_capacity_bytes=64 * BPB, l3_ssd_capacity_bytes=64 * BPB)
    trunk = [f"dossier_{i}" for i in range(12)]
    evts: list[TraceEvent] = [
        _llm_event("e1", 0.0, "parent", trunk),
        TraceEvent(
            event_id="e2",
            timestamp_ms=10.0,
            event_type="SUBAGENT_FANOUT",
            regime="unit_test",
            session_id="parent",
            block_ids=trunk,
            fanout_width=6,
        ),
    ]
    # Flood 36 unique scan blocks (> 32-block L1!) before child 0 arrives
    t = 20.0
    for i in range(3):
        evts.append(_llm_event(f"scan_{i}", t, f"scan_{i}", [f"sc_{i}_{j}" for j in range(12)]))
        evts.append(
            TraceEvent(
                event_id=f"scan_done_{i}",
                timestamp_ms=t + 5.0,
                event_type="SESSION_COMPLETE",
                regime="unit_test",
                session_id=f"scan_{i}",
            )
        )
        t += 15.0
    evts.append(
        _llm_event("child_0", t + 10.0, "child_0", trunk + ["c0_a", "c0_b"], parent_session_id="parent", branch_id="sub_0")
    )

    res_pg = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True, deep_invariants=True)
    res_lru = simulate_trace(evts, policy="LRU", config=cfg, verify_invariants=True)
    assert res_pg.steps[-1].l1_hit_blocks == 12
    assert res_lru.steps[-1].l1_hit_blocks == 0


# ---------------------------------------------------------------------------
# 7. Pathological Zero-Sharing Counterexample (RSI-010)
# ---------------------------------------------------------------------------


def test_pathological_zero_sharing_random_zero_hit_zero_fake_speedup() -> None:
    """Acceptance Criterion 10: zero prefix sharing -> 0.0% hit rate and 0.0% fake speedup across all 6 policies."""
    events = generate_regime_trace(PATHOLOGICAL_REGIME, seed=2027)
    assert len(events) == 80
    results = {
        pol: simulate_trace(events, policy=pol, verify_invariants=True) for pol in POLICY_NAMES
    }
    ref = results["LRU"]
    for pol, res in results.items():
        assert res.l1_hit_rate == 0.0, f"{pol} hallucinated L1 hit"
        assert res.l2_hit_rate == 0.0, f"{pol} hallucinated L2 hit"
        assert res.l3_hit_rate == 0.0, f"{pol} hallucinated L3 hit"
        assert res.total_prefix_hit_rate == 0.0
        assert res.recompute_rate == 1.0
        assert res.l2_read_bytes == 0
        assert res.l3_read_bytes == 0
        assert res.prefetch_bytes == 0
        assert res.shed_bytes == 0
        assert abs(res.ttft_p95_ms - ref.ttft_p95_ms) < 1e-9
        assert abs(res.ttft_mean_ms - ref.ttft_mean_ms) < 1e-9


# ---------------------------------------------------------------------------
# 8. Trace Corpus Sanity, Edge Configs & CLI End-to-End Smoke Tests
# ---------------------------------------------------------------------------


def test_trace_jsonl_roundtrip_and_4gib_sweep_compatibility(tmp_path: Path) -> None:
    for regime in ALL_REGIMES:
        events = generate_regime_trace(regime, seed=2027)
        assert len(events) > 0
        path = tmp_path / f"{regime}.jsonl"
        save_trace_jsonl(events, path)
        reloaded = load_trace_jsonl(path)
        assert len(reloaded) == len(events)
        assert [e.to_dict() for e in reloaded] == [e.to_dict() for e in events]
        # Every single request must fit well inside 4 GiB L1 (<= 512 blocks = 8,192 tokens = 2 GiB)
        for evt in reloaded:
            if evt.event_type == "LLM_STEP":
                assert len(evt.block_ids) + len(evt.output_block_ids) <= 512


def test_zero_l2_and_zero_l3_edge_configs() -> None:
    evts = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("e2", 10.0, "s2", ["b0", "b1", "b2", "b3"]),
        _llm_event("e3", 20.0, "s1", ["a0", "a1", "a2", "a3"]),
    ]
    # L1-only (L2=0, L3=0)
    cfg_l1_only = HardwareConfig(l1_hbm_capacity_bytes=4 * BPB, l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=0)
    res_l1 = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg_l1_only, verify_invariants=True, deep_invariants=True)
    assert res_l1.steps[2].recompute_blocks == 4
    assert res_l1.l2_write_bytes == 0 and res_l1.l3_write_bytes == 0

    # L1 + L3 direct (L2=0, L3=8 blocks)
    cfg_l1_l3 = HardwareConfig(l1_hbm_capacity_bytes=4 * BPB, l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=8 * BPB)
    res_l1_l3 = simulate_trace(evts, policy="RadixLRU", config=cfg_l1_l3, verify_invariants=True, deep_invariants=True)
    assert res_l1_l3.steps[2].l3_hit_blocks == 4
    assert res_l1_l3.l2_write_bytes == 0
    assert res_l1_l3.l3_read_bytes == 4 * BPB


def test_lfu_periodic_aging_and_all_policies_compact_cache() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=16 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    evts: list[TraceEvent] = []
    # Trigger > 300 ops to exercise LFU aging and S3FIFO ghost/promotion under contention
    for i in range(60):
        hot = ["sys0", "sys1", f"doc_{i % 6}", f"q_{i}"]
        evts.append(_llm_event(f"e_{i:03d}", i * 10.0, f"s_{i:03d}", hot, [f"o_{i}"]))
    for pol in POLICY_NAMES:
        res = simulate_trace(evts, policy=pol, config=cfg, verify_invariants=True, deep_invariants=True)
        assert res.invariants_verified is True
        assert res.total_prefix_hit_rate > 0.4


def test_cli_generate_traces_and_replay_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    traces_dir = tmp_path / "traces"
    rc_gen = cli.main(["generate-traces", "--output-dir", str(traces_dir), "--seed", "2027"])
    assert rc_gen == 0
    for regime in ALL_REGIMES:
        assert (traces_dir / f"{regime}.jsonl").exists()

    out_json = tmp_path / "replay_out.json"
    rc_rep = cli.main(
        [
            "replay",
            "--trace",
            str(traces_dir / "zero_sharing_random.jsonl"),
            "--policy",
            "PhaseGuard-KV",
            "--l1-gib",
            "8",
            "--verify-invariants",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc_rep == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["regime"] == "zero_sharing_random"
    assert payload["policy"] == "PhaseGuard-KV"
    assert payload["l1_hit_rate"] == 0.0
    assert payload["invariants_verified"] is True


def test_cli_benchmark_end_to_end_and_output_schemas(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_results"
    rc = cli.main(["benchmark", "--output-dir", str(out_dir), "--seed", "2027"])
    assert rc == 0

    summary_path = out_dir / "benchmark_summary.json"
    ablation_csv = out_dir / "ablation_30run.csv"
    sweep_csv = out_dir / "capacity_sweep.csv"
    tables_md = out_dir / "BENCHMARK_TABLES.md"
    snapshots_json = out_dir / "replay_snapshots.json"

    for p in (summary_path, ablation_csv, sweep_csv, tables_md, snapshots_json):
        assert p.exists() and p.stat().st_size > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["metadata"]["total_runs"] == 60
    assert len(summary["ablation_30run"]) == 30
    assert len(summary["capacity_sweep_24run"]) == 24
    assert len(summary["zero_sharing_sanity_6run"]) == 6

    with ablation_csv.open("r", encoding="utf-8") as fh:
        ab_rows = list(csv.DictReader(fh))
    assert len(ab_rows) == 30
    assert {"regime", "policy", "l1_hit_rate", "ttft_p95_ms", "l3_read_amplification", "shed_gib"}.issubset(
        set(ab_rows[0].keys())
    )

    with sweep_csv.open("r", encoding="utf-8") as fh:
        sw_rows = list(csv.DictReader(fh))
    assert len(sw_rows) == 24

    snaps = json.loads(snapshots_json.read_text(encoding="utf-8"))
    assert set(snaps["regimes"].keys()) == set(PRODUCTION_REGIMES)
    for regime, rdata in snaps["regimes"].items():
        frame_count = rdata["sampled_frame_count"]
        assert 2 <= frame_count <= 120
        # All 4 compared policies MUST have synchronized event_index timestamps
        ref_indices = [f["event_index"] for f in rdata["timelines"]["PhaseGuard-KV"]]
        for pol in ("LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"):
            assert len(rdata["timelines"][pol]) == frame_count
            assert [f["event_index"] for f in rdata["timelines"][pol]] == ref_indices


def test_config_and_event_serialization_roundtrip_and_missing_fields() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=4 * GIB, l2_dram_capacity_bytes=12 * GIB)
    assert HardwareConfig.from_dict(cfg.to_dict()) == cfg

    evt = _llm_event("e_rt", 123.5, "sess_rt", ["b0", "b1"], ["o0"], phase="INIT_SYSTEM")
    assert TraceEvent.from_dict(evt.to_dict()) == evt

    with pytest.raises(ValueError, match="Missing required TraceEvent field"):
        TraceEvent.from_dict({"event_id": "e1", "timestamp_ms": 0.0})


def test_l1_capacity_sweep_monotonic_hit_rate_and_l3_drop() -> None:
    events = generate_regime_trace("mixed_production_diurnal", seed=2027)
    base_cfg = HardwareConfig()
    for pol in ("RadixLRU", "PhaseGuard-KV"):
        l1_hits: list[float] = []
        l3_reads: list[int] = []
        for l1_gib in (4, 8, 16, 32):
            cfg = replace(base_cfg, l1_hbm_capacity_bytes=l1_gib * GIB)
            res = simulate_trace(events, policy=pol, config=cfg)
            l1_hits.append(res.l1_hit_rate)
            l3_reads.append(res.l3_read_bytes)
        assert l1_hits[0] <= l1_hits[1] <= l1_hits[2] <= l1_hits[3]
        assert l3_reads[0] >= l3_reads[1] >= l3_reads[2] >= l3_reads[3]


def test_concurrent_readers_both_respect_inflight_prefetch_dma_barrier() -> None:
    """If two concurrent requests hit the same prefetched block before DMA completes,
    BOTH requests MUST wait until prefetch_ready_ms (zero premature DMA visibility)."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=256 * BPB,
        l2_dram_capacity_bytes=512 * BPB,
        l3_ssd_capacity_bytes=512 * BPB,
    )
    shared = [f"sh_{i}" for i in range(64)]  # 256 MiB -> DMA takes 0.35 + (256 MiB / 32e9)*1000 = 8.738608 ms
    evts = [
        _llm_event("e1", 0.0, "s1", shared),
        _llm_event("e2", 10.0, "flusher", [f"fl_{i}" for i in range(256)]),  # moves shared -> L2
        TraceEvent(
            event_id="e3",
            timestamp_ms=200.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=shared,
            lead_time_ms=2.0,
        ),
        _llm_event("e4", 202.0, "s1", shared + ["s1_new"]),  # consumes prefetched_unconsumed flag while DMA still in flight
        _llm_event("e5", 204.0, "s2", shared + ["s2_new"]),  # arrives 2ms later, still before DMA ready (~208.74ms)
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    dma_done = 200.0 + 0.35 + (64 * BPB / 32e9) * 1000.0
    assert abs(res.steps[2].l2_stall_ms - (dma_done - 202.0)) < 1e-9
    assert abs(res.steps[3].l2_stall_ms - (dma_done - 204.0)) < 1e-9
    assert res.wasted_prefetch_bytes == 0


def test_decayed_fanout_trunk_evicts_before_pinned_tool_wait_band3() -> None:
    """After child completion decays parent trunk_heat, Band 2 trunk leaves MUST still evict
    before Band 3 TOOL_WAIT pins (zero priority inversion)."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=8 * BPB,
        l2_dram_capacity_bytes=16 * BPB,
        l3_ssd_capacity_bytes=16 * BPB,
    )
    evts = [
        _llm_event("e1", 0.0, "parent", ["tr0", "tr1", "tr2", "tr3"]),
        TraceEvent(
            event_id="e2",
            timestamp_ms=5.0,
            event_type="SUBAGENT_FANOUT",
            regime="unit_test",
            session_id="parent",
            block_ids=["tr0", "tr1", "tr2", "tr3"],
            fanout_width=3,
        ),
        _llm_event("e3", 10.0, "child0", ["tr0", "tr1", "tr2", "tr3", "c0"], parent_session_id="parent", branch_id="sub_0"),
        TraceEvent(
            event_id="e4",
            timestamp_ms=15.0,
            event_type="SESSION_COMPLETE",
            regime="unit_test",
            session_id="child0",
            parent_session_id="parent",
            branch_id="sub_0",
        ),
        # Pin a 3-block waiting session (within 50% L1 cap = 4 blocks)
        _llm_event("e5", 20.0, "wait_s", ["w0", "w1", "w2"]),
        TraceEvent(
            event_id="e6",
            timestamp_ms=25.0,
            event_type="TOOL_CALL_EMIT",
            regime="unit_test",
            session_id="wait_s",
            block_ids=["w0", "w1", "w2"],
            expected_tool_wait_ms=2000.0,
        ),
        # Insert 2 new blocks -> evicts c0 (Band 0a) and then MUST evict decayed trunk leaf tr3 (Band 2), NOT wait_s pins!
        _llm_event("e7", 30.0, "new_s", ["n0", "n1"]),
        _llm_event("e8", 40.0, "wait_s", ["w0", "w1", "w2", "w3"]),
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True, deep_invariants=True)
    # All 3 pinned blocks of wait_s MUST still hit in L1!
    assert res.steps[-1].l1_hit_blocks == 3
    assert res.steps[-1].l2_hit_blocks == 0



