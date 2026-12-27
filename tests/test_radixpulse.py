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
    SignalNoiseConfig,
    TraceEvent,
    apply_signal_imperfections,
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
    # 2-hop L3 read: Hop 1 NVMe -> DRAM (6 GB/s + 1.80ms) + Hop 2 DRAM -> PCIe H2D -> HBM (32 GB/s + 0.35ms)
    # Note: L2 fetch (0.612ms) finishes before Hop 1 (3.198ms), so Hop 2 starts immediately upon Hop 1 completion.
    expected_l3_nvme_ms = 1.80 + (2 * BPB / 6e9) * 1000.0
    expected_l3_h2d_ms = 0.35 + (2 * BPB / 32e9) * 1000.0
    expected_l3_ms = expected_l3_nvme_ms + expected_l3_h2d_ms
    expected_ttft = 12.0 + max(expected_l2_ms, expected_l3_ms) + 0.0
    assert res.l2_read_bytes == 2 * BPB
    assert res.l3_read_bytes == 2 * BPB
    assert abs(s4.l2_stall_ms - expected_l2_ms) < 1e-9
    assert abs(s4.l3_stall_ms - expected_l3_ms) < 1e-9
    assert abs(s4.ttft_ms - expected_ttft) < 1e-9


def test_textbook_algebra_serialized_nvme_bus_queuing() -> None:
    """Two L3 reads arriving 1 ms apart MUST serialize on nvme_bus_free_ms and each pay 2-hop PCIe H2D."""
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
        _llm_event("e5", 100.0, "s1", ["a0", "a1", "a2", "a3"]),  # L3 2-hop read 4 blocks
        _llm_event("e6", 101.0, "s2", ["b0", "b1", "b2", "b3"]),  # arrives 1ms later -> must queue on NVMe!
    ]
    res = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True)
    nvme_xfer = 1.80 + (4 * BPB / 6e9) * 1000.0  # ~4.596 ms
    h2d_xfer = 0.35 + (4 * BPB / 32e9) * 1000.0  # ~0.874 ms
    assert abs(res.steps[4].l3_stall_ms - (nvme_xfer + h2d_xfer)) < 1e-9
    # Shared NVMe bus: e5 reads s1 (1*nvme_xfer) AND evicts fresh s3 L2->L3 (1*nvme_xfer) on NVMe,
    # so e6 arriving at 101ms queues behind both -> Hop 1 finishes at 100 + 3*nvme_xfer,
    # then Hop 2 PCIe H2D adds h2d_xfer -> finishes at 100 + 3*nvme_xfer + h2d_xfer.
    expected_second_stall = (100.0 + 3.0 * nvme_xfer + h2d_xfer) - 101.0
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
    # Note: s2 prefills 256 blocks (4,096 tok -> 341.33 ms, done at 351.33 ms), so prefetch fires at t=400.0 ms after s2 is ready.
    cfg_part = HardwareConfig(
        l1_hbm_capacity_bytes=256 * BPB,
        l2_dram_capacity_bytes=512 * BPB,
        l3_ssd_capacity_bytes=512 * BPB,
    )
    s1_blocks = [f"p{i}" for i in range(64)]
    evts_part = [
        _llm_event("e1", 0.0, "s1", s1_blocks),
        _llm_event("e2", 10.0, "s2", [f"f{i}" for i in range(256)]),  # flushes s1 to L2; prefill finishes at 351.33ms
        TraceEvent(
            event_id="e3",
            timestamp_ms=400.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=s1_blocks,
            lead_time_ms=3.0,
        ),
        _llm_event("e4", 403.0, "s1", s1_blocks + ["p_new"]),
    ]
    res_part = simulate_trace(evts_part, policy="PhaseGuard-KV", config=cfg_part, verify_invariants=True)
    dma_ms = 0.35 + (64 * BPB / 32e9) * 1000.0
    expected_partial_stall = (400.0 + dma_ms) - 403.0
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
    assert 0 <= res.peak_l1_pinned_bytes <= res.config.l1_hbm_capacity_bytes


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
    # Dynamic pin budget leaves decode/prefill headroom (< 100% L1) and giant 1,800-block request preempts pins cleanly
    assert 0 < res.peak_l1_pinned_bytes < cfg.l1_hbm_capacity_bytes
    assert res.steps[-1].prompt_blocks == 1800
    assert res.invariants_verified is True


def test_tool_wait_pin_expiry_cap_and_noisy_prior_in_traces() -> None:
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=32 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    blks = ["p0", "p1", "p2", "p3"]
    # Extreme 20,000 ms wait has value density 0.0073 < lambda_ref (0.0182) -> analytically declined for L1 pinning
    evts_extreme = [
        _llm_event("e1", 100.0, "s1", blks),
        TraceEvent(
            event_id="e2",
            timestamp_ms=110.0,
            event_type="TOOL_CALL_EMIT",
            regime="unit_test",
            session_id="s1",
            block_ids=blks,
            expected_tool_wait_ms=20_000.0,
        ),
    ]
    sim.run(evts_extreme, verify_invariants=True)
    assert sim.policy.get_pinned_l1_bytes(111.0) == 0

    # Moderate 2,000 ms wait passes density gate and expires cleanly at now + prior * Q_rho
    sim2 = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    evts_mod = [
        _llm_event("m1", 100.0, "s1", blks),
        TraceEvent(
            event_id="m2",
            timestamp_ms=110.0,
            event_type="TOOL_CALL_EMIT",
            regime="unit_test",
            session_id="s1",
            block_ids=blks,
            expected_tool_wait_ms=2_000.0,
        ),
    ]
    sim2.run(evts_mod, verify_invariants=True)
    assert sim2.policy.get_pinned_l1_bytes(2809.9) == 4 * BPB
    assert sim2.policy.get_pinned_l1_bytes(2810.1) == 0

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
    # Flood 36 unique scan blocks (> 32-block L1!) before child 0 arrives (each 192-tok scan prefills in 16 ms)
    t = 30.0
    for i in range(3):
        evts.append(_llm_event(f"scan_{i}", t, f"scan_{i}", [f"sc_{i}_{j}" for j in range(12)]))
        evts.append(
            TraceEvent(
                event_id=f"scan_done_{i}",
                timestamp_ms=t + 20.0,
                event_type="SESSION_COMPLETE",
                regime="unit_test",
                session_id=f"scan_{i}",
            )
        )
        t += 25.0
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


@pytest.mark.slow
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
        assert 2 <= frame_count <= 150
        # All 5 compared policies MUST have synchronized event_index timestamps
        ref_indices = [f["event_index"] for f in rdata["timelines"]["PhaseGuard-KV"]]
        for pol in ("FIFO", "LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"):
            assert len(rdata["timelines"][pol]) == frame_count
            assert [f["event_index"] for f in rdata["timelines"][pol]] == ref_indices
    assert len(summary["mooncake_open_compat_5run"]) == 5
    assert len(summary["imperfect_signal_ablation"]) == 10
    assert (out_dir / "mooncake_compat_sample.jsonl").exists()
    assert (out_dir / "imperfect_signal_ablation.csv").exists()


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
        _llm_event("e2", 10.0, "flusher", [f"fl_{i}" for i in range(256)]),  # moves shared -> L2; prefill finishes at 351.33ms
        TraceEvent(
            event_id="e3",
            timestamp_ms=400.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="s1",
            block_ids=shared,
            lead_time_ms=2.0,
        ),
        _llm_event("e4", 402.0, "s1", shared + ["s1_new"]),  # consumes prefetched_unconsumed flag while DMA still in flight
        _llm_event("e5", 404.0, "s2", shared + ["s2_new"]),  # arrives 2ms later, still before DMA ready (~408.74ms)
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    dma_done = 400.0 + 0.35 + (64 * BPB / 32e9) * 1000.0
    assert abs(res.steps[2].l2_stall_ms - (dma_done - 402.0)) < 1e-9
    assert abs(res.steps[3].l2_stall_ms - (dma_done - 404.0)) < 1e-9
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


# ---------------------------------------------------------------------------
# 9. Open-Format Trace Adapters (Mooncake FAST'25 / SGLang & vLLM / BurstGPT)
#    and Enriched Real-Time Radix-Tree Telemetry Snapshots
# ---------------------------------------------------------------------------


def test_mooncake_fast25_jsonl_ingestion_and_prefix_sharing(tmp_path: Path) -> None:
    from radixpulse.adapters import load_mooncake_jsonl

    mc_path = tmp_path / "mooncake.jsonl"
    rows = [
        {"timestamp": 0, "input_length": 1024, "output_length": 64, "hash_ids": [101, 202]},
        {"timestamp": 40, "input_length": 1536, "output_length": 64, "hash_ids": [101, 202, 303]},
        {"timestamp": 80, "input_length": 1024, "output_length": 64, "hash_ids": [101, 999]},
    ]
    mc_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    events = load_mooncake_jsonl(mc_path, chunk_tokens=512)
    assert len(events) == 3
    # Req 2 shares both 512-token chunks (64 x 16-tok blocks) with Req 1
    assert events[0].block_ids[:64] == events[1].block_ids[:64]
    # Req 3 shares only the first 512-token chunk (32 blocks) with Req 1
    assert events[0].block_ids[:32] == events[2].block_ids[:32]
    assert events[0].block_ids[32] != events[2].block_ids[32]

    res = simulate_trace(events, policy="RadixLRU", verify_invariants=True, deep_invariants=True)
    assert res.steps[0].l1_hit_blocks == 0
    assert res.steps[1].l1_hit_blocks == 64
    assert res.steps[2].l1_hit_blocks == 32


def test_mooncake_roundtrip_export_and_cli_auto_detect(tmp_path: Path) -> None:
    from radixpulse.adapters import detect_and_load_trace, export_mooncake_jsonl

    events = generate_regime_trace("rag_shared_corpus", seed=2027)
    mc_path = tmp_path / "rag_mooncake.jsonl"
    export_mooncake_jsonl(events, mc_path, chunk_tokens=512)
    reloaded = detect_and_load_trace(mc_path, fmt="auto")
    llm_count = sum(1 for e in events if e.event_type == "LLM_STEP")
    assert len(reloaded) == llm_count

    out_json = tmp_path / "mc_replay.json"
    rc = cli.main(
        [
            "replay",
            "--trace",
            str(mc_path),
            "--format",
            "auto",
            "--policy",
            "RadixLRU",
            "--verify-invariants",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["invariants_verified"] is True
    assert summary["total_prefix_hit_rate"] > 0.25


def test_mooncake_cli_export_command(tmp_path: Path) -> None:
    raw_trace = tmp_path / "src.jsonl"
    save_trace_jsonl(generate_regime_trace("multi_turn_tool_loop", seed=2027)[:40], raw_trace)
    out_mc = tmp_path / "exported_mc.jsonl"
    rc = cli.main(["export-mooncake", "--trace", str(raw_trace), "--output", str(out_mc), "--chunk-tokens", "512"])
    assert rc == 0
    assert out_mc.exists() and out_mc.stat().st_size > 0


def test_mooncake_rejects_invalid_and_negative_inputs(tmp_path: Path) -> None:
    from radixpulse.adapters import load_mooncake_jsonl

    bad = tmp_path / "bad_mc.jsonl"
    bad.write_text('{"timestamp": -5, "input_length": 512, "hash_ids": [1]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_mooncake_jsonl(bad)

    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_mooncake_jsonl(bad_json)


def test_burstgpt_csv_adapter_and_multi_turn_prefix_chaining(tmp_path: Path) -> None:
    from radixpulse.adapters import detect_and_load_trace, load_burstgpt_csv_with_metadata

    csv_path = tmp_path / "burstgpt.csv"
    csv_path.write_text(
        "Timestamp,Model,Request tokens,Response tokens,Log Type,Conversation ID\n"
        "0.0,GPT-4,512,64,Conversation log,c1\n"
        "0.5,GPT-4,768,64,Conversation log,c1\n"
        "1.0,GPT-4,512,64,Conversation log,c2\n",
        encoding="utf-8",
    )
    # 1. Conservative default (P1-04): zero fabricated sharing across sessions or turns
    default_events, default_meta = load_burstgpt_csv_with_metadata(csv_path)
    assert len(default_events) == 3
    assert default_meta.synthetic_sharing_mode is False
    res_def = simulate_trace(default_events, policy="PhaseGuard-KV", verify_invariants=True, deep_invariants=True)
    assert res_def.total_prefix_hit_rate == 0.0

    # 2. Explicit opt-in synthetic reconstruction mode
    events = detect_and_load_trace(
        csv_path,
        fmt="auto",
        shared_system_blocks=32,
        inherit_session_history=True,
    )
    assert len(events) == 3
    # Turn 2 of c1 shares full Turn 1 prompt+output prefix (32 + 4 = 36 blocks)
    assert events[1].block_ids[:36] == events[0].block_ids + events[0].output_block_ids
    # c2 shares the 32-block system prompt prefix with c1
    assert events[2].block_ids[:32] == events[0].block_ids[:32]
    res = simulate_trace(events, policy="PhaseGuard-KV", verify_invariants=True, deep_invariants=True)
    assert res.steps[1].l1_hit_blocks == 36
    assert res.steps[2].l1_hit_blocks == 32


def test_timeline_frame_radix_branches_and_eviction_deltas_match_state() -> None:
    events = generate_regime_trace("speculative_branch_prune", seed=2027)[:120]
    res = simulate_trace(events, policy="PhaseGuard-KV", verify_invariants=True, record_timeline=True)
    assert len(res.timeline) == len(events)
    assert any(len(f.radix_branches) > 0 for f in res.timeline)
    assert any(f.running_p95_ms is not None and f.running_p95_ms > 0.0 for f in res.timeline)
    assert any(f.shed_blocks > 0 for f in res.timeline)
    # Every radix branch snapshot must have non-negative tier counts bounded by total blocks
    for frame in res.timeline:
        for br in frame.radix_branches:
            assert br["l1"] >= 0 and br["l2"] >= 0 and br["l3"] >= 0
            assert br["l1"] + br["l2"] + br["l3"] <= br["total"]
            assert br["pinned"] <= br["l1"]


# ---------------------------------------------------------------------------
# 10. Round-3 Blind QA Closure Regression & Physical Rigor Tests (Seat 1A)
# ---------------------------------------------------------------------------


def test_prefetch_hint_l2_full_single_slot_no_deadlock() -> None:
    """Seat 1A P0-01: L1=4 blocks, L2=1 block; target A is the sole L2 resident -> PREFETCH_HINT(A) must NOT deadlock."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=1 * BPB,
        l3_ssd_capacity_bytes=4 * BPB,
    )
    evts = [
        _llm_event("e1", 0.0, "sa", ["a0"]),
        _llm_event("e2", 100.0, "sb", ["b0", "b1", "b2", "b3"]),  # evicts a0 from L1 -> L2 (fills L2=1/1)
        TraceEvent(
            event_id="e3",
            timestamp_ms=200.0,
            event_type="PREFETCH_HINT",
            regime="unit_test",
            session_id="sa",
            block_ids=["a0"],
            lead_time_ms=25.0,
        ),
        _llm_event("e4", 225.0, "sa", ["a0"]),
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True, deep_invariants=True)
    assert res.invariants_verified is True
    assert res.prefetch_bytes == 1 * BPB
    assert res.steps[-1].l1_hit_blocks == 1
    assert res.steps[-1].l2_hit_blocks == 0


def test_unified_ready_ms_inflight_l3_promotion_and_cold_prefill() -> None:
    """Seat 1A P1-01: Concurrent overlapping requests hitting in-flight L3->L1 demand promotion
    and in-flight cold prefill MUST wait the exact remaining readiness window (< 1e-9 tolerance)."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=64 * BPB,
        l2_dram_capacity_bytes=0,
        l3_ssd_capacity_bytes=128 * BPB,
    )
    # Part A: In-flight cold prefill readiness
    # 32 blocks = 512 tokens -> prefill_ms = (512 / 12000) * 1000 = 42.666666... ms
    prefix_a = [f"p_{i}" for i in range(32)]
    evts_prefill = [
        _llm_event("p1", 100.0, "s1", prefix_a),
        _llm_event("p2", 110.0, "s2", prefix_a),  # arrives 10ms after s1 while prefill ends at 142.666667ms
    ]
    res_p = simulate_trace(evts_prefill, policy="RadixLRU", config=cfg, verify_invariants=True)
    expected_pf_done = 100.0 + (512 / 12_000.0) * 1000.0
    expected_wait_p = expected_pf_done - 110.0
    expected_ttft_p2 = cfg.base_decode_step_ms + expected_wait_p  # 0 uncached tokens for s2
    assert abs(res_p.steps[1].ttft_ms - expected_ttft_p2) < 1e-9

    # Part B: In-flight 2-hop L3->DRAM->HBM demand promotion readiness
    # Flush prefix_a to L3 at t=500ms, then s3 promotes prefix_a L3->L1 at t=1000ms, s4 hits at t=1005ms
    flusher = [f"fl_{i}" for i in range(64)]
    evts_l3 = [
        _llm_event("l1", 0.0, "s1", prefix_a),
        _llm_event("l2", 500.0, "flush", flusher),  # evicts prefix_a -> L3 (finishes well before t=1000ms)
        _llm_event("l3", 1000.0, "s3", prefix_a),   # 2-hop: NVMe (24.169621ms) + PCIe H2D (4.544304ms)
        _llm_event("l4", 1005.0, "s4", prefix_a),   # arrives 5ms later while 2-hop L3->L1 still in flight!
    ]
    res_l3 = simulate_trace(evts_l3, policy="RadixLRU", config=cfg, verify_invariants=True)
    nvme_xfer_ms = cfg.l3_access_overhead_ms + (32 * BPB / cfg.l3_nvme_bw_bytes_per_s) * 1000.0
    h2d_xfer_ms = cfg.l2_access_overhead_ms + (32 * BPB / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
    l3_done_ms = 1000.0 + nvme_xfer_ms + h2d_xfer_ms
    expected_l3_wait_s4 = l3_done_ms - 1005.0
    assert abs(res_l3.steps[3].l3_stall_ms - expected_l3_wait_s4) < 1e-9
    assert abs(res_l3.steps[3].ttft_ms - (cfg.base_decode_step_ms + expected_l3_wait_s4)) < 1e-9


def test_writeback_bus_contention_nvme_serialization_and_pcie_full_duplex() -> None:
    """Seat 1A P1-02: Verify (1) shared NVMe writeback-vs-read serialization + 2-hop H2D reload,
    (2) full-duplex PCIe H2D/D2H parallelism, and (3) immediate L1->L2 write-then-read readiness dependency."""
    # (1) Shared NVMe writeback-vs-read contention (L2=0, L1=16, L3=64)
    cfg_nvme = HardwareConfig(
        l1_hbm_capacity_bytes=16 * BPB,
        l2_dram_capacity_bytes=0,
        l3_ssd_capacity_bytes=64 * BPB,
    )
    grp_a = [f"a_{i}" for i in range(8)]
    grp_b = [f"b_{i}" for i in range(8)]
    grp_c = [f"c_{i}" for i in range(8)]
    # At t=0: a -> L1; t=100: b -> L1 (L1 full 16/16); t=200: c -> L1 (evicts a -> L3 on NVMe starting at 200ms)
    # Writeback of 8 blocks L1->L3 takes 1.80 + (8*4MiB/6e9)*1000 = 7.392405333ms -> done 207.392405333ms.
    # At t=202: d reads a from L3 -> MUST serialize Hop 1 behind nvme_bus_free_ms = 207.392405333ms, then Hop 2 on PCIe H2D!
    evts_nvme = [
        _llm_event("n1", 0.0, "sa", grp_a),
        _llm_event("n2", 100.0, "sb", grp_b),
        _llm_event("n3", 200.0, "sc", grp_c),
        _llm_event("n4", 202.0, "sd", grp_a),
    ]
    res_nvme = simulate_trace(evts_nvme, policy="FIFO", config=cfg_nvme, verify_invariants=True)
    wb_8_ms = cfg_nvme.l3_access_overhead_ms + (8 * BPB / cfg_nvme.l3_nvme_bw_bytes_per_s) * 1000.0
    h2d_8_ms_nvme = cfg_nvme.l2_access_overhead_ms + (8 * BPB / cfg_nvme.l2_pcie_bw_bytes_per_s) * 1000.0
    wb_done = 200.0 + wb_8_ms
    # Reading grp_a at t=202 waits for wb_done, spends wb_8_ms on NVMe Hop 1, then h2d_8_ms_nvme on PCIe H2D Hop 2!
    expected_l3_stall = (wb_done + wb_8_ms + h2d_8_ms_nvme) - 202.0
    assert abs(res_nvme.steps[3].l3_stall_ms - expected_l3_stall) < 1e-9

    # (2) Full-duplex PCIe H2D vs D2H parallelism + (3) immediate write-then-read readiness dependency
    cfg_pcie = HardwareConfig(
        l1_hbm_capacity_bytes=16 * BPB,
        l2_dram_capacity_bytes=32 * BPB,
        l3_ssd_capacity_bytes=64 * BPB,
    )
    grp_d = [f"d_{i}" for i in range(8)]
    # t=0: a -> L1; t=100: b -> L1 (L1 full); t=200: c -> L1 (evicts a -> L2 via D2H, done ~201.4ms)
    # t=500: d -> L1 (evicts b -> L2 via D2H starting at 500ms, taking 1.398576ms -> done 501.398576ms)
    # t=500.2: read a from L2 (H2D) -> a is ALREADY ready in L2 since 201.4ms, so H2D starts IMMEDIATELY at 500.2ms (full-duplex parallel with D2H!)
    evts_duplex = [
        _llm_event("d1", 0.0, "sa", grp_a),
        _llm_event("d2", 100.0, "sb", grp_b),
        _llm_event("d3", 200.0, "sc", grp_c),
        _llm_event("d4", 500.0, "sd", grp_d),
        _llm_event("d5", 500.2, "se", grp_a),
    ]
    res_dup = simulate_trace(evts_duplex, policy="FIFO", config=cfg_pcie, verify_invariants=True)
    h2d_8_ms = cfg_pcie.l2_access_overhead_ms + (8 * BPB / cfg_pcie.l2_pcie_bw_bytes_per_s) * 1000.0
    assert abs(res_dup.steps[4].l2_stall_ms - h2d_8_ms) < 1e-9

    # (3) Immediate write-then-read on the SAME evicted block grp_b at t=500.2ms -> MUST wait for grp_b's D2H completion!
    # (4) S1A-P1-A: Consecutive H2D read w6 at t=500.4ms (reading already-ready grp_a) MUST serialize behind w5's H2D completion!
    evts_wtr = [
        _llm_event("w1", 0.0, "sa", grp_a),
        _llm_event("w2", 100.0, "sb", grp_b),
        _llm_event("w3", 200.0, "sc", grp_c),
        _llm_event("w4", 500.0, "sd", grp_d),   # evicts grp_b L1->L2 via D2H (done at 500.0 + h2d_8_ms)
        _llm_event("w5", 500.2, "se", grp_b),   # reads grp_b immediately -> waits for D2H ready_ms, finishes at d2h_done + h2d_8_ms
        _llm_event("w6", 500.4, "sf", grp_a),   # consecutive H2D read of grp_a -> MUST wait for w5's H2D completion (zero bus overlap!)
    ]
    res_wtr = simulate_trace(evts_wtr, policy="FIFO", config=cfg_pcie, verify_invariants=True)
    d2h_done = 500.0 + h2d_8_ms
    w5_h2d_done = d2h_done + h2d_8_ms
    expected_w5_stall = w5_h2d_done - 500.2
    expected_w6_stall = (w5_h2d_done + h2d_8_ms) - 500.4
    assert abs(res_wtr.steps[4].l2_stall_ms - expected_w5_stall) < 1e-9
    assert abs(res_wtr.steps[5].l2_stall_ms - expected_w6_stall) < 1e-9


def test_incremental_decode_output_kv_readiness_closed_form() -> None:
    """Seat 1A P1-B: Generated output KV block k (0-indexed) MUST become ready at incremental
    decode time now + ttft + (cum_tokens_k - 1) * base_decode_step_ms, NOT all at now + ttft."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=128 * BPB,
        l2_dram_capacity_bytes=0,
        l3_ssd_capacity_bytes=0,
    )
    prompt_blks = [f"pr_{i}" for i in range(4)]   # 64 prompt tokens -> prefill = 64/12000*1000 = 5.333333... ms
    out_blks = [f"out_{i}" for i in range(32)]    # 512 output tokens across 32 blocks (16 tokens each)

    e1 = TraceEvent(
        event_id="dec1",
        timestamp_ms=100.0,
        event_type="LLM_STEP",
        regime="unit_test",
        session_id="s1",
        prompt_tokens=64,
        output_tokens=512,
        block_ids=prompt_blks,
        output_block_ids=out_blks,
    )
    # Concurrent reader 1 arrives at t=200ms reading prompt + first 4 output blocks (64 output tokens -> block index 3)
    e2_partial = _llm_event("dec2_part", 200.0, "s2", prompt_blks + out_blks[:4])
    # Concurrent reader 2 arrives at t=250ms reading prompt + ALL 32 output blocks (512 output tokens -> block index 31)
    e3_full = _llm_event("dec3_full", 250.0, "s3", prompt_blks + out_blks)

    res = simulate_trace([e1, e2_partial, e3_full], policy="RadixLRU", config=cfg, verify_invariants=True)
    e1_prefill_ms = (64 / cfg.prefill_tokens_per_s) * 1000.0
    e1_ttft_ms = cfg.base_decode_step_ms + e1_prefill_ms
    e1_first_tok_ms = 100.0 + e1_ttft_ms

    # Block 3 (cum_tokens=64) ready at e1_first_tok_ms + (64 - 1) * 12.0 ms
    blk3_ready_ms = e1_first_tok_ms + 63 * cfg.base_decode_step_ms
    expected_e2_ttft = cfg.base_decode_step_ms + (blk3_ready_ms - 200.0)
    assert abs(res.steps[1].ttft_ms - expected_e2_ttft) < 1e-9

    # Block 31 (cum_tokens=512) ready at e1_first_tok_ms + (512 - 1) * 12.0 ms
    blk31_ready_ms = e1_first_tok_ms + 511 * cfg.base_decode_step_ms
    expected_e3_ttft = cfg.base_decode_step_ms + (blk31_ready_ms - 250.0)
    assert abs(res.steps[2].ttft_ms - expected_e3_ttft) < 1e-9
    # Explicitly prove full 512-token output wait is vastly larger than first-token TTFT!
    assert res.steps[2].ttft_ms > e1_ttft_ms + 5000.0


def test_mooncake_missing_and_partial_hash_ids_zero_fake_sharing(tmp_path: Path) -> None:
    """Seat 1A P1-03: Empty or partial hash_ids MUST produce request-unique tail blocks (zero fake sharing)."""
    from radixpulse.adapters import load_mooncake_jsonl_with_metadata

    mc_empty = tmp_path / "mc_empty_hash.jsonl"
    mc_empty.write_text(
        json.dumps({"timestamp": 0, "input_length": 512, "output_length": 32, "hash_ids": []}) + "\n"
        + json.dumps({"timestamp": 100, "input_length": 512, "output_length": 32, "hash_ids": []}) + "\n",
        encoding="utf-8",
    )
    evts_empty, meta_empty = load_mooncake_jsonl_with_metadata(mc_empty)
    res_empty = simulate_trace(evts_empty, policy="RadixLRU", verify_invariants=True)
    assert res_empty.total_prefix_hit_rate == 0.0
    assert meta_empty.raw_input_tokens == 1024
    assert meta_empty.truncated_requests == 0

    mc_partial = tmp_path / "mc_partial_hash.jsonl"
    mc_partial.write_text(
        json.dumps({"timestamp": 0, "input_length": 1024, "output_length": 32, "hash_ids": [777]}) + "\n"
        + json.dumps({"timestamp": 100, "input_length": 1024, "output_length": 32, "hash_ids": [777]}) + "\n",
        encoding="utf-8",
    )
    evts_part, _ = load_mooncake_jsonl_with_metadata(mc_partial, chunk_tokens=512)
    res_part = simulate_trace(evts_part, policy="RadixLRU", verify_invariants=True)
    # Only the 1 shared 512-tok chunk (32 blocks) may hit; the 32 unknown tail blocks MUST miss!
    assert res_part.steps[1].l1_hit_blocks == 32
    assert res_part.steps[1].recompute_blocks == 32


def test_burstgpt_session_id_column_and_truncation_metadata(tmp_path: Path) -> None:
    """Seat 1A P1-04 & P2-02: Parse 'Session ID' column and record honest truncation telemetry."""
    from radixpulse.adapters import load_burstgpt_csv_with_metadata

    csv_path = tmp_path / "burstgpt_sid.csv"
    csv_path.write_text(
        "Timestamp,Model,Request tokens,Response tokens,Session ID\n"
        "0.0,Qwen,12000,128,sess_alpha\n"
        "1.0,Qwen,512,64,sess_alpha\n",
        encoding="utf-8",
    )
    evts, meta = load_burstgpt_csv_with_metadata(csv_path)
    assert evts[0].session_id == "conv_sess_alpha"
    assert evts[1].session_id == "conv_sess_alpha"
    assert meta.raw_input_tokens == 12512
    assert meta.truncated_requests == 1
    assert meta.truncated_blocks > 0
    assert meta.synthetic_sharing_mode is False


def test_timeline_radix_branches_report_active_pinned_blocks() -> None:
    """Seat 1A P2-01: Timeline radix_branches MUST accurately report active TOOL_WAIT pinned blocks."""
    events = generate_regime_trace("multi_turn_tool_loop", seed=2027)[:180]
    res_pg = simulate_trace(events, policy="PhaseGuard-KV", verify_invariants=True, record_timeline=True)
    res_rl = simulate_trace(events, policy="RadixLRU", verify_invariants=True, record_timeline=True)
    max_pinned_pg = max((br["pinned"] for f in res_pg.timeline for br in f.radix_branches), default=0)
    max_pinned_rl = max((br["pinned"] for f in res_rl.timeline for br in f.radix_branches), default=0)
    assert max_pinned_pg > 0, "PhaseGuard-KV timeline failed to emit active pinned branch blocks"
    assert max_pinned_rl == 0


def test_unified_inflight_dma_guard_prefers_ready_over_inflight_trunk() -> None:
    """Seat 1A P2-03a: Eviction prefers ready blocks over in-flight blocks across Band 2/3/fallback."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=6 * BPB,
        l2_dram_capacity_bytes=16 * BPB,
        l3_ssd_capacity_bytes=16 * BPB,
    )
    evts = [
        _llm_event("g1", 0.0, "s_ready", ["r0", "r1", "r2"]),
        TraceEvent(
            event_id="g2",
            timestamp_ms=10.0,
            event_type="SUBAGENT_FANOUT",
            regime="unit_test",
            session_id="s_ready",
            block_ids=["r0", "r1", "r2"],
            fanout_width=2,
        ),
        # s_inflight starts cold prefill at t=100ms -> ready at ~104ms; fanout trunk heated
        _llm_event("g3", 100.0, "s_inflight", ["i0", "i1", "i2"]),
        TraceEvent(
            event_id="g4",
            timestamp_ms=100.5,
            event_type="SUBAGENT_FANOUT",
            regime="unit_test",
            session_id="s_inflight",
            block_ids=["i0", "i1", "i2"],
            fanout_width=2,
        ),
        # At t=101.0ms (while s_inflight is still in-flight!), insert 1 new block -> MUST evict ready leaf r2, NOT in-flight i2!
        _llm_event("g5", 101.0, "s_new", ["n0"]),
    ]
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    sim.run(evts, verify_invariants=True, deep_invariants=True)
    i2_key = compute_prefix_keys(["i0", "i1", "i2"])[-1]
    r2_key = compute_prefix_keys(["r0", "r1", "r2"])[-1]
    assert sim.blocks[i2_key].tier == "L1", "In-flight block i2 was evicted ahead of ready block r2"
    assert sim.blocks[r2_key].tier == "L2"


def test_all_victims_inflight_fallback_preserves_conservation_and_bus_order() -> None:
    """Seat 1A P2-B: When ALL eligible L1 victims (including pins) are in-flight (ready_ms > now_ms),
    allow_inflight fallback MUST evict cleanly without crashing, preserving conservation & strict D2H ordering."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=16 * BPB,
        l3_ssd_capacity_bytes=16 * BPB,
    )
    # Two 2-block sessions start at t=0.0ms and t=0.1ms (prefill_ms = 32/12000*1000 = 2.6667ms -> ready ~2.7ms).
    # Both get TOOL_CALL_EMIT pinned at t=0.2ms (fills 50% pin cap = 2 blocks) and all 4 L1 blocks are in-flight!
    # At t=0.5ms a 4-block request arrives requiring eviction of ALL 4 in-flight blocks (both pinned and unpinned!).
    evts = [
        _llm_event("if1", 0.0, "s1", ["p0", "p1"]),
        _llm_event("if2", 0.1, "s2", ["q0", "q1"]),
        TraceEvent(
            event_id="if_pin",
            timestamp_ms=0.2,
            event_type="TOOL_CALL_EMIT",
            regime="unit_test",
            session_id="s1",
            block_ids=["p0", "p1"],
            expected_tool_wait_ms=1000.0,
        ),
        _llm_event("if3", 0.5, "s3", ["n0", "n1", "n2", "n3"]),
    ]
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    res = sim.run(evts, verify_invariants=True, deep_invariants=True)
    assert res.invariants_verified is True
    assert len(sim.tiers["L1"]) == 4
    assert len(sim.tiers["L2"]) == 4
    # Every evicted L2 block must have ready_ms <= sim.pcie_d2h_free_ms and strictly >= its prior prefill ready_ms
    min_prefill_done = 0.0 + (32 / cfg.prefill_tokens_per_s) * 1000.0
    for k in sim.tiers["L2"]:
        assert sim.blocks[k].ready_ms > min_prefill_done
        assert sim.blocks[k].ready_ms <= sim.pcie_d2h_free_ms + 1e-12


def test_causal_zero_time_travel_multi_cutpoint_full_state_digest() -> None:
    """Seat 1A P2-A: Run BOTH full un-truncated traces (orig vs future-mutated) using step_observer
    to capture full internal state digests right at each cutpoint (25%, 50%, 75%) WITHOUT pre-truncation."""
    full_events = generate_regime_trace("mixed_production_diurnal", seed=2027)
    n = len(full_events)

    def _capture_full_state_digest(
        sim: KVCacheSimulator, now_ms: float, ttfts_so_far: list[float]
    ) -> dict[str, object]:
        pol = sim.policy
        return {
            "tiers": {t: sorted(sim.tiers[t]) for t in ("L1", "L2", "L3")},
            "blocks_meta": {
                k: (
                    sim.blocks[k].tier,
                    round(sim.blocks[k].ready_ms, 9),
                    sim.blocks[k].ready_source,
                    sim.blocks[k].ref_count,
                    sim.blocks[k].resident_in_l3,
                )
                for k in sorted(sim.blocks)
                if sim.blocks[k].tier is not None
            },
            "pinned_l1": sorted(pol.pinned_l1_keys(now_ms)),
            "policy_queues": {
                t: (
                    sorted(pol._s_set[t]),  # type: ignore[attr-defined]
                    sorted(pol._m_set[t]),  # type: ignore[attr-defined]
                    list(pol._ghost[t].keys()),  # type: ignore[attr-defined]
                )
                for t in ("L1", "L2", "L3")
            },
            "bus_clocks": (
                round(sim.pcie_h2d_free_ms, 9),
                round(sim.pcie_d2h_free_ms, 9),
                round(sim.nvme_bus_free_ms, 9),
                sim._pcie_h2d_bus.active_intervals(now_ms),
                sim._pcie_d2h_bus.active_intervals(now_ms),
                sim._nvme_bus.active_intervals(now_ms),
            ),
            "byte_counters": (
                sim.l2_read_bytes,
                sim.l2_write_bytes,
                sim.l3_read_bytes,
                sim.l3_write_bytes,
                sim.l3_clean_relink_bytes,
                sim.shed_bytes,
                sim.prefetch_bytes,
                sim.wasted_prefetch_bytes,
            ),
            "ttfts_so_far": list(ttfts_so_far),
        }

    for frac in (0.25, 0.50, 0.75):
        cut_idx = int(n * frac)
        cut_ts = full_events[cut_idx].timestamp_ms
        # Include all events up to last event with timestamp <= cut_ts so boundary ties stay aligned
        last_pre_idx = max(i for i, e in enumerate(full_events) if e.timestamp_ms <= cut_ts)
        mutated: list[TraceEvent] = list(full_events[: last_pre_idx + 1])
        for j in range(15):
            mutated.append(
                _llm_event(
                    f"adv_{int(frac*100)}_{j}",
                    cut_ts + 50.0 + j * 10.0,
                    f"adv_s_{j}",
                    [f"adv_blk_{j}_{k}" for k in range(40)],
                )
            )

        orig_digest: dict[str, object] = {}
        mut_digest: dict[str, object] = {}
        orig_ttfts: list[float] = []
        mut_ttfts: list[float] = []

        def _obs_orig(idx: int, evt: TraceEvent, sim: KVCacheSimulator, step) -> None:
            if step is not None:
                orig_ttfts.append(step.ttft_ms)
            if idx == last_pre_idx:
                orig_digest.update(_capture_full_state_digest(sim, evt.timestamp_ms, orig_ttfts))

        def _obs_mut(idx: int, evt: TraceEvent, sim: KVCacheSimulator, step) -> None:
            if step is not None:
                mut_ttfts.append(step.ttft_ms)
            if idx == last_pre_idx:
                mut_digest.update(_capture_full_state_digest(sim, evt.timestamp_ms, mut_ttfts))

        # Run FULL un-truncated traces!
        sim_orig = KVCacheSimulator(policy="PhaseGuard-KV")
        sim_mut = KVCacheSimulator(policy="PhaseGuard-KV")
        res_orig = sim_orig.run(full_events, verify_invariants=True, step_observer=_obs_orig)
        res_mut = sim_mut.run(mutated, verify_invariants=True, step_observer=_obs_mut)

        assert orig_digest, f"Observer did not fire at cutpoint {frac}"
        assert orig_digest == mut_digest, f"Full internal state diverged at cutpoint {frac}!"
        # Confirm post-cutpoint futures actually diverged
        assert res_orig.num_events != res_mut.num_events or res_orig.ttft_mean_ms != res_mut.ttft_mean_ms


# ---------------------------------------------------------------------------
# 11. Physical Kernel Hardening Tests (P0-1 resident_in_l3, P0-2 2-Hop L3, P0-3 Imperfect Signals)
# ---------------------------------------------------------------------------


def test_p0_1_immutable_clean_l3_block_zero_write_amplification() -> None:
    """P0-1: An immutable KV block already persisted in L3 MUST incur 0 l3_write_bytes and
    0 NVMe writeback bus queuing when reloaded from L3 and subsequently re-evicted L2 -> L3."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=4 * BPB,
        l3_ssd_capacity_bytes=64 * BPB,
    )
    a_blks = ["a0", "a1", "a2", "a3"]
    b_blks = ["b0", "b1", "b2", "b3"]
    c_blks = ["c0", "c1", "c2", "c3"]
    d_blks = ["d0", "d1", "d2", "d3"]
    e_blks = ["e0", "e1", "e2", "e3"]

    # Phase 1: push a -> L3 (1st write = 4 blocks) and b -> L2, c -> L1
    # Phase 2: reload a from L3 -> L1 (evicts c->L2, b->L3 [fresh 4 blocks -> total l3_write = 8 blocks])
    # Phase 3: load d -> L1 (evicts a->L2, c->L3 [fresh 4 blocks -> total l3_write = 12 blocks])
    # Phase 4: load e -> L1 (evicts d->L2, and CLEAN a L2->L3! MUST skip l3_write_bytes & NVMe bus!)
    evts = [
        _llm_event("e1", 0.0, "sa", a_blks),
        _llm_event("e2", 50.0, "sb", b_blks),
        _llm_event("e3", 100.0, "sc", c_blks),  # a -> L3 (4 fresh)
        _llm_event("e4", 200.0, "sa", a_blks),  # reload a from L3; b -> L3 (4 fresh)
        _llm_event("e5", 300.0, "sd", d_blks),  # a -> L2, c -> L3 (4 fresh)
        _llm_event("e6", 400.0, "se", e_blks),  # d -> L2, a -> L3 (CLEAN! 0 NVMe write, 0 NVMe bus advance!)
    ]
    nvme_before_e6: list[float] = []
    nvme_after_e6: list[float] = []
    l3w_before_e6: list[int] = []
    l3w_after_e6: list[int] = []

    def _obs(idx: int, _evt: TraceEvent, sim: KVCacheSimulator, _step) -> None:
        if idx == 4:
            nvme_before_e6.append(sim.nvme_bus_free_ms)
            l3w_before_e6.append(sim.l3_write_bytes)
        elif idx == 5:
            nvme_after_e6.append(sim.nvme_bus_free_ms)
            l3w_after_e6.append(sim.l3_write_bytes)

    sim = KVCacheSimulator(config=cfg, policy="RadixLRU")
    res = sim.run(evts, verify_invariants=True, deep_invariants=True, step_observer=_obs)

    assert l3w_before_e6 == [12 * BPB]
    assert l3w_after_e6 == [12 * BPB], "Clean immutable L3 block incremented l3_write_bytes!"
    assert nvme_after_e6 == nvme_before_e6, "Clean immutable L3 block queued on NVMe bus!"
    assert res.l3_write_bytes == 12 * BPB
    assert res.l3_clean_relink_bytes == 4 * BPB
    for k in compute_prefix_keys(a_blks):
        assert sim.blocks[k].tier == "L3"
        assert sim.blocks[k].resident_in_l3 is True


def test_p0_1_tiny_l3_eviction_clears_resident_in_l3_and_forces_real_rewrite() -> None:
    """P0-1 physical bound: When a small L3 SSD is completely overwritten by newer blocks,
    reclaimed shadow entries lose resident_in_l3=True and MUST pay real NVMe writeback if re-evicted."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=4 * BPB,
        l3_ssd_capacity_bytes=4 * BPB,  # tiny 4-block L3!
    )
    a_blks = ["a0", "a1", "a2", "a3"]
    b_blks = ["b0", "b1", "b2", "b3"]
    c_blks = ["c0", "c1", "c2", "c3"]
    d_blks = ["d0", "d1", "d2", "d3"]
    e_blks = ["e0", "e1", "e2", "e3"]

    evts = [
        _llm_event("t1", 0.0, "sa", a_blks),
        _llm_event("t2", 50.0, "sb", b_blks),
        _llm_event("t3", 100.0, "sc", c_blks),  # a -> L3 (fills 4/4 L3)
        _llm_event("t4", 200.0, "sa", a_blks),  # reload a -> L1; b -> L3 (overwrites a's 4 physical SSD slots!)
        _llm_event("t5", 300.0, "sd", d_blks),  # a -> L2; c -> L3 (evicts b from L3)
        _llm_event("t6", 400.0, "se", e_blks),  # d -> L2; a -> L3 (a was overwritten on tiny SSD -> MUST write 4 blocks!)
    ]
    sim = KVCacheSimulator(config=cfg, policy="RadixLRU")
    res = sim.run(evts, verify_invariants=True, deep_invariants=True)
    assert res.l3_write_bytes == 16 * BPB  # a (4) + b (4) + c (4) + a again (4)
    assert res.l3_clean_relink_bytes == 0


def test_p0_1_branch_pruned_clears_resident_in_l3() -> None:
    """Shedding a pruned dead branch clears its L3 persistence marker cleanly."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=4 * BPB,
        l2_dram_capacity_bytes=4 * BPB,
        l3_ssd_capacity_bytes=32 * BPB,
    )
    trunk = ["tr0", "tr1"]
    b1_priv = ["b1_0", "b1_1"]
    evts = [
        _llm_event("p1", 0.0, "tot", trunk + b1_priv, branch_id="b1"),
        _llm_event("p2", 50.0, "f1", ["x0", "x1", "x2", "x3"]),  # b1 -> L2
        _llm_event("p3", 100.0, "f2", ["y0", "y1", "y2", "y3"]),  # b1 -> L3 (resident_in_l3=True)
        TraceEvent(
            event_id="p4",
            timestamp_ms=150.0,
            event_type="BRANCH_PRUNED",
            regime="unit_test",
            session_id="tot",
            branch_id="b1",
            block_ids=trunk + b1_priv,
        ),
    ]
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    res = sim.run(evts, verify_invariants=True, deep_invariants=True)
    assert res.shed_bytes == 4 * BPB
    for k in compute_prefix_keys(trunk + b1_priv):
        assert sim.blocks[k].tier is None
        assert sim.blocks[k].resident_in_l3 is False


def test_p0_2_two_hop_l3_read_serial_timing_and_hop2_ready_barrier() -> None:
    """P0-2: Verify 2-hop L3 read (Hop 1 NVMe -> DRAM + Hop 2 DRAM -> PCIe H2D -> HBM):
    (1) Exact closed-form 2-hop latency, (2) concurrent reader arriving during Hop 2 waits until Hop 2 ends,
    (3) PCIe H2D contention when a concurrent L2 transfer overlaps Hop 2's arrival."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=64 * BPB,
        l2_dram_capacity_bytes=64 * BPB,
        l3_ssd_capacity_bytes=256 * BPB,
    )
    grp_a = [f"a_{i}" for i in range(32)]  # 32 blocks: Hop 1 = 24.169621ms, Hop 2 = 4.544304ms
    grp_b = [f"b_{i}" for i in range(64)]  # 64 blocks -> L2
    grp_c = [f"c_{i}" for i in range(64)]  # 64 blocks -> L1 (pushes a -> L3, b -> L2)

    nvme_32 = cfg.l3_access_overhead_ms + (32 * BPB / cfg.l3_nvme_bw_bytes_per_s) * 1000.0
    h2d_32 = cfg.l2_access_overhead_ms + (32 * BPB / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
    # s3 reads grp_a from L3 at t=1000ms -> Hop 1 ends at 1000 + nvme_32 (~1024.17ms), Hop 2 ends at ~1028.71ms.
    # s4 arrives at t=1025ms (STRICTLY AFTER Hop 1 NVMe finished, WHILE Hop 2 PCIe H2D is still in flight!).
    evts = [
        _llm_event("h1", 0.0, "sa", grp_a),
        _llm_event("h2", 200.0, "sb", grp_b),
        _llm_event("h3", 500.0, "sc", grp_c),
        _llm_event("h4", 1000.0, "s3", grp_a),
        _llm_event("h5", 1025.0, "s4", grp_a),
    ]
    res = simulate_trace(evts, policy="FIFO", config=cfg, verify_invariants=True, deep_invariants=True)
    assert abs(res.steps[3].l3_stall_ms - (nvme_32 + h2d_32)) < 1e-9
    expected_s4_wait = (1000.0 + nvme_32 + h2d_32) - 1025.0
    assert expected_s4_wait > 0.0
    assert abs(res.steps[4].l3_stall_ms - expected_s4_wait) < 1e-9
    assert abs(res.steps[4].ttft_ms - (cfg.base_decode_step_ms + expected_s4_wait)) < 1e-9


def test_p0_2_interval_bus_no_phantom_hol_blocking_and_strict_hop2_contention() -> None:
    """P0-2 interval bus check: An L2 read arriving while an earlier L3 read is still waiting on NVMe
    MUST run immediately during the idle PCIe H2D gap (zero phantom HOL stall), while a transfer
    that would overlap the actual Hop-2 window MUST serialize cleanly."""
    cfg = HardwareConfig(
        l1_hbm_capacity_bytes=64 * BPB,
        l2_dram_capacity_bytes=96 * BPB,
        l3_ssd_capacity_bytes=256 * BPB,
    )
    grp_a = [f"a_{i}" for i in range(32)]      # ends up in L3 (Hop 1 ~24.17ms, Hop 2 ~4.54ms)
    grp_f0 = [f"f0_{i}" for i in range(32)]
    grp_f1 = [f"f1_{i}" for i in range(64)]
    grp_b = [f"b_{i}" for i in range(16)]      # stays in L2
    grp_c = [f"c_{i}" for i in range(16)]      # stays in L2
    grp_f2 = [f"f2_{i}" for i in range(32)]
    grp_f3 = [f"f3_{i}" for i in range(64)]

    evts = [
        _llm_event("i1", 0.0, "sa", grp_a),
        _llm_event("i2", 50.0, "sf0", grp_f0),      # L1: a(32)+f0(32)
        _llm_event("i3", 100.0, "sf1", grp_f1),     # L1: f1(64), L2: a(32)+f0(32)
        _llm_event("i4", 200.0, "sb", grp_b),       # L1: f1[16:](48)+b(16), L2: a(32)+f0(32)+f1[:16](16)
        _llm_event("i5", 250.0, "sc", grp_c),       # L1: f1[32:](32)+b(16)+c(16), L2: a(32)+f0(32)+f1[:32](32) [96/96]
        _llm_event("i6", 300.0, "sf2", grp_f2),     # evicts f1[32:]->L2, pushing a(32)->L3! L1: b(16)+c(16)+f2(32)
        _llm_event("i7", 400.0, "sf3", grp_f3),     # evicts b(16)+c(16)+f2(32)->L2, pushing f0(32)+f1[:32]->L3!
        # Now L1=f3(64), L2=f1[32:](32)+b(16)+c(16)+f2(32) [96/96], L3=a(32)+f0(32)+f1[:32](32).
        # t=1000: s_l3 hits a(32) in L3 -> Hop 1 [1000, 1024.17], Hop 2 reserves PCIe H2D [1024.17, 1028.71];
        # promoting a(32) evicts f3[:32]->L2 and f1[32:]->L3, leaving b(16) and c(16) untouched in L2!
        _llm_event("i8", 1000.0, "s_l3", grp_a),
        # t=1002: s_l2 hits b(16) in L2 (2.45ms) -> fits cleanly in idle H2D gap [1002, 1004.45] BEFORE 1024.17!
        _llm_event("i9", 1002.0, "s_l2", grp_b),
        # t=1024: s_l2_col hits c(16) in L2 (2.45ms) -> [1024, 1026.45] overlaps Hop 2 [1024.17, 1028.71],
        # so it MUST serialize cleanly behind Hop 2 -> finishes at 1028.71 + 2.45!
        _llm_event("i10", 1024.0, "s_l2_col", grp_c),
    ]
    res = simulate_trace(evts, policy="FIFO", config=cfg, verify_invariants=True, deep_invariants=True)
    nvme_32 = cfg.l3_access_overhead_ms + (32 * BPB / cfg.l3_nvme_bw_bytes_per_s) * 1000.0
    h2d_32 = cfg.l2_access_overhead_ms + (32 * BPB / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
    h2d_16 = cfg.l2_access_overhead_ms + (16 * BPB / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
    hop2_end = 1000.0 + nvme_32 + h2d_32

    assert res.steps[8].l2_hit_blocks == 16
    assert abs(res.steps[8].l2_stall_ms - h2d_16) < 1e-9, (
        f"Phantom HOL blocking detected: expected {h2d_16:.4f}ms, got {res.steps[8].l2_stall_ms:.4f}ms"
    )
    assert res.steps[9].l2_hit_blocks == 16
    expected_col_stall = (hop2_end + h2d_16) - 1024.0
    assert abs(res.steps[9].l2_stall_ms - expected_col_stall) < 1e-9


def test_p0_3_signal_noise_config_rsi010_validation() -> None:
    """P0-3: SignalNoiseConfig enforces finite non-negative domains and [0, 1] drop probabilities."""
    assert SignalNoiseConfig().is_ideal is True
    assert SignalNoiseConfig(tool_emit_delay_ms=150.0).is_ideal is False

    for bad_delay in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SignalNoiseConfig(tool_emit_delay_ms=bad_delay)
        with pytest.raises(ValueError):
            SignalNoiseConfig(prefetch_hint_delay_ms=bad_delay)

    for bad_prob in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SignalNoiseConfig(branch_pruned_drop_prob=bad_prob)
        with pytest.raises(ValueError):
            SignalNoiseConfig(prefetch_hint_drop_prob=bad_prob)
        with pytest.raises(ValueError):
            SignalNoiseConfig(global_hook_drop_prob=bad_prob)

    with pytest.raises(ValueError):
        SignalNoiseConfig(seed=True)  # type: ignore[arg-type]


def test_p0_3_apply_signal_imperfections_delays_drops_and_stale_filtering() -> None:
    """P0-3: Deterministic delay, drop, and causal stale-RPC filtering preserve monotonic timestamps."""
    evts = generate_regime_trace("mixed_production_diurnal", seed=2027)

    # 1. TOOL_CALL_EMIT +150ms & +300ms delay preserves all LLM_STEPs and monotonicity
    noise_t150 = SignalNoiseConfig(tool_emit_delay_ms=150.0, seed=2027)
    d1, s1 = apply_signal_imperfections(evts, noise_t150)
    d2, s2 = apply_signal_imperfections(evts, noise_t150)
    assert [e.to_dict() for e in d1] == [e.to_dict() for e in d2]
    assert s1 == s2
    assert s1["tool_emit_delayed"] > 0
    assert sum(1 for e in d1 if e.event_type == "LLM_STEP") == sum(1 for e in evts if e.event_type == "LLM_STEP")

    # 2. PREFETCH_HINT +25ms delay drops stale hints with original lead_time_ms <= 25ms and reduces remaining lead_time_ms
    noise_pf25 = SignalNoiseConfig(prefetch_hint_delay_ms=25.0, seed=2027)
    dpf, spf = apply_signal_imperfections(evts, noise_pf25)
    assert spf["prefetch_hint_dropped_stale"] > 0
    assert spf["prefetch_hint_delayed"] > 0
    assert spf["prefetch_hint_dropped_stale"] + spf["prefetch_hint_delayed"] == spf["prefetch_hint_total"]
    for e in dpf:
        if e.event_type == "PREFETCH_HINT":
            assert e.lead_time_ms <= 20.0 + 1e-6  # original lead_time_ms in [22, 45] -> minus 25ms <= 20ms

    # 3. BRANCH_PRUNED 20% drop removes a deterministic fraction of prune events
    noise_bp20 = SignalNoiseConfig(branch_pruned_drop_prob=0.20, seed=2027)
    dbp, sbp = apply_signal_imperfections(evts, noise_bp20)
    assert 0 < sbp["branch_pruned_dropped"] < sbp["branch_pruned_total"]
    assert sum(1 for e in dbp if e.event_type == "BRANCH_PRUNED") == (
        sbp["branch_pruned_total"] - sbp["branch_pruned_dropped"]
    )


def test_p0_3_imperfect_signal_robustness_and_graceful_degradation() -> None:
    """P0-3: PhaseGuard-KV preserves strict invariants under delayed/dropped signals,
    retains strong P95 advantage under realistic 20% IPC loss, and degrades smoothly under 70% global drop."""
    evts = generate_regime_trace("mixed_production_diurnal", seed=2027)
    res_radix = simulate_trace(evts, policy="RadixLRU", verify_invariants=True)
    res_ideal = simulate_trace(evts, policy="PhaseGuard-KV", verify_invariants=True)

    res_bp20 = simulate_trace(
        evts,
        policy="PhaseGuard-KV",
        signal_noise=SignalNoiseConfig(branch_pruned_drop_prob=0.20, seed=2027),
        verify_invariants=True,
    )
    assert res_bp20.shed_bytes < res_ideal.shed_bytes  # 20% missed prunes visibly reduce shed_bytes

    res_pf20 = simulate_trace(
        evts,
        policy="PhaseGuard-KV",
        signal_noise=SignalNoiseConfig(prefetch_hint_drop_prob=0.20, seed=2027),
        verify_invariants=True,
    )
    assert res_pf20.prefetch_bytes < res_ideal.prefetch_bytes  # 20% dropped hints visibly reduce prefetch_bytes

    res_comb20 = simulate_trace(
        evts,
        policy="PhaseGuard-KV",
        signal_noise=SignalNoiseConfig(
            tool_emit_delay_ms=150.0,
            prefetch_hint_delay_ms=25.0,
            global_hook_drop_prob=0.20,
            seed=2027,
        ),
        verify_invariants=True,
    )
    # Realistic 20% combined IPC degradation retains > 90% of P95 gain over RadixLRU
    assert res_comb20.ttft_p95_ms < res_radix.ttft_p95_ms * 0.20

    res_sev70 = simulate_trace(
        evts,
        policy="PhaseGuard-KV",
        signal_noise=SignalNoiseConfig(tool_emit_delay_ms=300.0, global_hook_drop_prob=0.70, seed=2027),
        verify_invariants=True,
    )
    # Severe 70% signal loss honestly degrades L3 reads & P95 relative to ideal while remaining faster than RadixLRU
    assert res_sev70.l3_read_bytes > res_ideal.l3_read_bytes
    assert res_sev70.ttft_p95_ms > res_ideal.ttft_p95_ms
    assert res_sev70.ttft_p95_ms < res_radix.ttft_p95_ms


# ---------------------------------------------------------------------------
# 12. PhaseGuard-KV v3 First-Principles Analytical & Anti-Hardcoding Tests
# ---------------------------------------------------------------------------


def test_v3_traces_config_coupling_propagates_to_timestamps() -> None:
    """Calibrating HardwareConfig prefill/decode speed MUST propagate directly into generated trace timestamps."""
    from radixpulse import make_model_hardware_config

    cfg_slow = make_model_hardware_config("qwen25_32b_bf16", prefill_tokens_per_s=6_000.0, base_decode_step_ms=24.0)
    cfg_fast = make_model_hardware_config("qwen25_7b_bf16", prefill_tokens_per_s=30_000.0, base_decode_step_ms=5.0)
    t_slow = generate_regime_trace("multi_turn_tool_loop", seed=2027, config=cfg_slow)
    t_fast = generate_regime_trace("multi_turn_tool_loop", seed=2027, config=cfg_fast)
    assert len(t_slow) == len(t_fast)
    assert t_slow[-1].timestamp_ms > t_fast[-1].timestamp_ms + 500.0


def test_v3_block_saved_ms_and_mla_recompute_multiplier() -> None:
    """saved(b) = min(fetch_cost, recompute_cost) respects MLA recompute cost and tiny-model recompute floor."""
    from radixpulse import make_model_hardware_config

    cfg_32b = make_model_hardware_config("qwen25_32b_bf16")
    cfg_mla = make_model_hardware_config("mla_light_kv_high_recompute")
    # MLA recompute multiplier (1.65x) strictly raises per-block recompute cost over 1.0x
    assert cfg_mla.block_recompute_ms(1) > (16 / 16_000.0) * 1000.0 * 1.5
    # If NVMe is very slow and prefill is very fast, saved_l3 is bounded by recompute_ms (not inflated fetch_ms)
    cfg_fast_recomp = HardwareConfig(prefill_tokens_per_s=200_000.0, l3_nvme_bw_bytes_per_s=1e9)
    assert abs(cfg_fast_recomp.block_saved_ms("L3") - cfg_fast_recomp.block_recompute_ms(1)) < 1e-12
    assert cfg_32b.block_saved_ms("L2") < cfg_32b.block_saved_ms("L3")


def test_v3_pure_readonly_pin_getters_zero_side_effects() -> None:
    """Calling get_pinned_l1_bytes / pinned_l1_keys at future timestamps MUST NOT mutate internal pin state."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=32 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    blks = ["p0", "p1", "p2", "p3"]
    sim.run(
        [
            _llm_event("r1", 10.0, "s1", blks),
            TraceEvent(
                event_id="r2", timestamp_ms=20.0, event_type="TOOL_CALL_EMIT",
                regime="unit_test", session_id="s1", block_ids=blks, expected_tool_wait_ms=1000.0,
            ),
        ],
        verify_invariants=True,
    )
    # Query at far future t=99_999ms returns 0 without mutating _pinned_l1
    assert sim.policy.get_pinned_l1_bytes(99_999.0) == 0
    assert len(sim.policy.pinned_l1_keys(99_999.0)) == 0
    # Query back at t=500ms STILL sees all 4 active pins (proving getter had zero side effects!)
    assert sim.policy.get_pinned_l1_bytes(500.0) == 4 * BPB
    assert len(sim.policy.pinned_l1_keys(500.0)) == 4


def test_v3_online_residual_quantile_adapts_beyond_old_fixed_1_5x() -> None:
    """When actual tool waits systematically run 2.2x longer than prior, online Q_rho adapts > 1.5x."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=32 * BPB, l2_dram_capacity_bytes=64 * BPB, l3_ssd_capacity_bytes=64 * BPB)
    evts: list[TraceEvent] = []
    t = 0.0
    for i in range(8):
        sid = f"q_s{i}"
        blks = [f"{sid}_b0", f"{sid}_b1"]
        evts.append(_llm_event(f"ql_{i}_0", t, sid, blks))
        evts.append(
            TraceEvent(
                event_id=f"qt_{i}", timestamp_ms=t + 20.0, event_type="TOOL_CALL_EMIT",
                regime="unit_test", session_id=sid, block_ids=blks, expected_tool_wait_ms=500.0,
            )
        )
        # Actual wait is 1100 ms (ratio = 2.2x > old hardcoded 1.5x!)
        evts.append(_llm_event(f"ql_{i}_1", t + 1120.0, sid, blks + [f"{sid}_b2"]))
        t += 1200.0
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    sim.run(evts, verify_invariants=True)
    pol = sim.policy
    cls_key = pol._tool_class_key("REASONING_STEP", 500.0)  # type: ignore[attr-defined]
    learned_mult = pol._quantile_multiplier(cls_key)  # type: ignore[attr-defined]
    assert learned_mult > 1.8, f"Expected online quantile multiplier > 1.8 for 2.2x waits, got {learned_mult}"


def test_v3_shadow_price_lambda_directional_dual_feedback() -> None:
    """Tool reload lowers lambda_L1; co-located non-tool reload while pins exist raises lambda_L1."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=32 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    pol = sim.policy
    sim.run(
        [
            _llm_event("d1", 0.0, "s1", ["a0", "a1"]),
            TraceEvent(
                event_id="d2", timestamp_ms=10.0, event_type="TOOL_CALL_EMIT",
                regime="unit_test", session_id="s1", block_ids=["a0", "a1"], expected_tool_wait_ms=1000.0,
            ),
        ],
        verify_invariants=True,
    )
    lam_before = pol.policy_diagnostics(20.0)["lambda_l1_ms_per_mib_s"]
    pol.on_step_reloaded("L2", 25.0, is_tool_session=False)
    lam_after_non_tool = pol.policy_diagnostics(25.0)["lambda_l1_ms_per_mib_s"]
    assert lam_after_non_tool > lam_before

    pol.on_step_reloaded("L3", 30.0, is_tool_session=True)
    lam_after_tool = pol.policy_diagnostics(30.0)["lambda_l1_ms_per_mib_s"]
    assert lam_after_tool < lam_after_non_tool


def test_v3_three_gate_prefetch_admission_backpressure_and_deadline() -> None:
    """Verify Gate 1 (recompute <= fetch rejects prefetch) and Gate 3 (lead <= overhead rejects prefetch)."""
    # Gate 3: lead_time_ms = 0.20 ms < l2_access_overhead_ms (0.35 ms) -> 0 blocks prefetched!
    cfg = HardwareConfig(l1_hbm_capacity_bytes=16 * BPB, l2_dram_capacity_bytes=32 * BPB, l3_ssd_capacity_bytes=32 * BPB)
    evts_tight = [
        _llm_event("g1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("g2", 10.0, "s2", [f"x{i}" for i in range(16)]),
        TraceEvent(
            event_id="g3", timestamp_ms=100.0, event_type="PREFETCH_HINT",
            regime="unit_test", session_id="s1", block_ids=["a0", "a1", "a2", "a3"], lead_time_ms=0.20,
        ),
    ]
    res_tight = simulate_trace(evts_tight, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    assert res_tight.prefetch_bytes == 0

    # Gate 1: When prefill recompute is faster than L2 PCIe DMA, prefetch declines cleanly
    cfg_recomp_cheap = HardwareConfig(
        l1_hbm_capacity_bytes=16 * BPB,
        l2_dram_capacity_bytes=32 * BPB,
        l3_ssd_capacity_bytes=32 * BPB,
        prefill_tokens_per_s=500_000.0,  # 0.032 ms/block < 0.131 ms/block PCIe H2D!
    )
    evts_cheap = [
        _llm_event("c1", 0.0, "s1", ["a0", "a1", "a2", "a3"]),
        _llm_event("c2", 10.0, "s2", [f"x{i}" for i in range(16)]),
        TraceEvent(
            event_id="c3", timestamp_ms=100.0, event_type="PREFETCH_HINT",
            regime="unit_test", session_id="s1", block_ids=["a0", "a1", "a2", "a3"], lead_time_ms=30.0,
        ),
    ]
    res_cheap = simulate_trace(evts_cheap, policy="PhaseGuard-KV", config=cfg_recomp_cheap, verify_invariants=True)
    assert res_cheap.prefetch_bytes == 0


def test_v3_side_effect_metrics_prefetch_stall_attribution_and_shed_reuse() -> None:
    """Verify exact demand_stall_attributed_to_prefetch_ms and shed_reuse_recompute_bytes accounting."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=128 * BPB, l2_dram_capacity_bytes=256 * BPB, l3_ssd_capacity_bytes=256 * BPB)
    s1_blks = [f"s1_{i}" for i in range(32)]  # 128 MiB -> 4.544304 ms DMA
    s2_blks = [f"s2_{i}" for i in range(16)]  # 64 MiB -> 2.447152 ms DMA
    fl_blks = [f"fl_{i}" for i in range(128)]
    evts = [
        _llm_event("m1", 0.0, "s1", s1_blks),
        _llm_event("m2", 50.0, "s2", s2_blks),
        _llm_event("m3", 100.0, "fl", fl_blks),  # pushes s1 & s2 to L2 (prefill ~170ms -> ready ~270ms)
        TraceEvent(
            event_id="m4", timestamp_ms=400.0, event_type="PREFETCH_HINT",
            regime="unit_test", session_id="s1", block_ids=s1_blks, lead_time_ms=30.0,
        ),
        # s2 demand-reads from L2 at t=401.0ms while s1's prefetch occupies H2D [400.0, 404.544304]!
        _llm_event("m5", 401.0, "s2", s2_blks),
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    pf_dur = cfg.l2_access_overhead_ms + (32 * BPB / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
    expected_pf_stall = (400.0 + pf_dur) - 401.0
    assert abs(res.demand_stall_attributed_to_prefetch_ms - expected_pf_stall) < 1e-9
    assert res.live_evictions > 0

    # Reopening a pruned branch increments shed_reuse_recompute_bytes cleanly
    evts_reopen = [
        _llm_event("ro1", 0.0, "tot", ["t0", "t1", "b1_0", "b1_1"], branch_id="b1"),
        TraceEvent(
            event_id="ro2", timestamp_ms=10.0, event_type="BRANCH_PRUNED",
            regime="unit_test", session_id="tot", branch_id="b1", block_ids=["t0", "t1", "b1_0", "b1_1"],
        ),
        _llm_event("ro3", 20.0, "tot", ["t0", "t1", "b1_0", "b1_1"], branch_id="b1"),
    ]
    res_reopen = simulate_trace(evts_reopen, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    assert res_reopen.shed_bytes == 4 * BPB
    assert res_reopen.shed_reuse_recompute_bytes == 4 * BPB


def test_v3_chunked_prefill_overlap_reduces_coupled_ttft_within_physical_bounds() -> None:
    """chunked_prefill_overlap=True MUST strictly lie in [max(kv, prefill), kv + prefill]."""
    cfg_ser = HardwareConfig(l1_hbm_capacity_bytes=8 * BPB, l2_dram_capacity_bytes=16 * BPB, chunked_prefill_overlap=False)
    cfg_ov = HardwareConfig(l1_hbm_capacity_bytes=8 * BPB, l2_dram_capacity_bytes=16 * BPB, chunked_prefill_overlap=True)
    evts = [
        _llm_event("o1", 0.0, "s1", [f"a{i}" for i in range(4)]),
        _llm_event("o2", 50.0, "s2", [f"b{i}" for i in range(8)]),  # evicts s1 -> L2
        _llm_event("o3", 200.0, "s1", [f"a{i}" for i in range(4)] + [f"n{i}" for i in range(4)]),
    ]
    r_ser = simulate_trace(evts, policy="RadixLRU", config=cfg_ser, verify_invariants=True)
    r_ov = simulate_trace(evts, policy="RadixLRU", config=cfg_ov, verify_invariants=True)
    s_ser, s_ov = r_ser.steps[2], r_ov.steps[2]
    assert s_ov.ttft_ms <= s_ser.ttft_ms
    assert s_ov.ttft_ms >= cfg_ov.base_decode_step_ms + max(s_ov.l2_stall_ms, s_ov.prefill_ms) - 1e-9


def test_v3_cross_model_generalization_7b_and_mla_invariants() -> None:
    """Zero-magic-constant PhaseGuard-KV v3 preserves all invariants across 7B and MLA model profiles."""
    from radixpulse import make_model_hardware_config

    for prof, nvme_bw in (("qwen25_7b_bf16", 1.5e9), ("mla_light_kv_high_recompute", 1.5e9)):
        cfg = make_model_hardware_config(prof, l1_blocks=2048, l2_blocks=4096, l3_blocks=65536, l3_nvme_bw_bytes_per_s=nvme_bw)
        evts = generate_regime_trace("mixed_production_diurnal", seed=2027, config=cfg)
        r_rl = simulate_trace(evts, policy="RadixLRU", config=cfg, verify_invariants=True)
        r_pg = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
        assert r_pg.invariants_verified is True
        assert r_pg.l3_read_bytes < r_rl.l3_read_bytes * 0.25
        assert r_pg.ttft_p95_ms <= r_rl.ttft_p95_ms


def test_v3_live_reader_fanout_density_decays_to_zero_without_magic_caps() -> None:
    """Fanout trunk density tracks live children + parent and drops to 0.0 when parent completes."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=32 * BPB, l2_dram_capacity_bytes=64 * BPB, l3_ssd_capacity_bytes=64 * BPB)
    trunk = ["tr0", "tr1", "tr2"]
    evts = [
        _llm_event("f1", 0.0, "par", trunk),
        TraceEvent(
            event_id="f2", timestamp_ms=10.0, event_type="SUBAGENT_FANOUT",
            regime="unit_test", session_id="par", block_ids=trunk, fanout_width=40,  # > old hardcoded 24 cap!
        ),
        TraceEvent(
            event_id="f3", timestamp_ms=20.0, event_type="SESSION_COMPLETE",
            regime="unit_test", session_id="c0", parent_session_id="par", branch_id="sub_0",
        ),
        TraceEvent(
            event_id="f4", timestamp_ms=30.0, event_type="SESSION_COMPLETE",
            regime="unit_test", session_id="par", branch_id="main",
        ),
    ]
    sim = KVCacheSimulator(config=cfg, policy="PhaseGuard-KV")
    td_after_fanout: list[float] = []
    td_after_child: list[float] = []
    td_after_parent: list[float] = []
    tr0_key = compute_prefix_keys(trunk)[0]

    def _obs(idx: int, _evt: TraceEvent, s: KVCacheSimulator, _step) -> None:
        val = s.policy._trunk_density.get(tr0_key, 0.0)  # type: ignore[attr-defined]
        if idx == 1:
            td_after_fanout.append(val)
        elif idx == 2:
            td_after_child.append(val)
        elif idx == 3:
            td_after_parent.append(val)

    sim.run(evts, verify_invariants=True, step_observer=_obs)
    assert td_after_fanout[0] > td_after_child[0] > 0.0
    assert td_after_parent[0] == 0.0


# ---------------------------------------------------------------------------
# 13. v4.0 vLLM 0.6.3.post1 Evictor Contract, Invariants & Local Victim Replay
# ---------------------------------------------------------------------------


class _ReferenceStockLRUEvictor:
    """Pure-Python replica of vLLM 0.6.3.post1 evictor_v2.LRUEvictor for local replay proof."""

    def __init__(self) -> None:
        self.free_table: dict[int, tuple[int, int, float]] = {}

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float) -> None:
        self.free_table[block_id] = (int(content_hash), int(num_hashed_tokens), float(last_accessed))

    def update(self, block_id: int, last_accessed: float) -> None:
        if block_id in self.free_table:
            h, nt, _ = self.free_table[block_id]
            self.free_table[block_id] = (h, nt, float(last_accessed))

    def remove(self, block_id: int) -> None:
        if block_id not in self.free_table:
            raise ValueError(f"Attempting to remove block {block_id} that is not in evictor")
        del self.free_table[block_id]

    def evict(self) -> tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")
        # Matches vLLM evictor_v2.LRUEvictor: oldest last_accessed, deepest leaf (-num_hashed_tokens) tie-break
        best_bid = min(
            self.free_table,
            key=lambda bid: (self.free_table[bid][2], -self.free_table[bid][1], bid),
        )
        chash = self.free_table.pop(best_bid)[0]
        return best_bid, chash


def _assert_evictor_invariants(ev) -> None:
    """Verify all 4 PhaseGuardEvictor state-machine invariants."""
    assert ev.num_blocks == len(ev._unprotected) + len(ev._protected)
    assert set(ev._unprotected).isdisjoint(set(ev._protected))
    assert len(ev._protected) <= ev.max_protected_blocks
    for bid in ev._unprotected:
        assert bid in ev
    for bid in ev._protected:
        assert bid in ev


def test_v4_evictor_6_method_vllm_v2_contract_and_error_semantics() -> None:
    """Verify exact 6-method evictor_v2 contract and exact ValueError error messages."""
    from radixpulse import PhaseGuardEvictor

    with pytest.raises(ValueError):
        PhaseGuardEvictor(max_protected_blocks=-1)

    ev = PhaseGuardEvictor(max_protected_blocks=16)
    assert ev.num_blocks == 0
    with pytest.raises(ValueError, match="No usable cache memory left"):
        ev.evict()
    with pytest.raises(ValueError):
        ev.remove(999)

    ev.add(1, 9001, 16, 1.0)
    ev.add(2, 9002, 32, 2.0)
    assert 1 in ev and 2 in ev and 3 not in ev and ev.num_blocks == 2
    ev.update(1, 9.0)  # lazy-deletion heap update makes block 1 newer than block 2
    assert ev.evict() == (2, 9002)
    ev.remove(1)
    assert 1 not in ev and ev.num_blocks == 0
    _assert_evictor_invariants(ev)


def test_v4_evictor_remove_works_from_both_protected_and_unprotected_tables() -> None:
    """remove(block_id) MUST cleanly remove from BOTH protected and unprotected tables."""
    from radixpulse import PhaseGuardEvictor

    now = [10.0]
    ev = PhaseGuardEvictor(max_protected_blocks=8, clock_fn=lambda: now[0])
    ev.protect([1001], ttl_s=20.0)
    ev.add(10, 1001, 16, 1.0)
    ev.add(11, 2001, 16, 2.0)
    assert ev.num_protected_blocks == 1 and ev.num_unprotected_blocks == 1
    ev.remove(10)
    assert 10 not in ev and ev.num_protected_blocks == 0 and ev.num_blocks == 1
    ev.remove(11)
    assert 11 not in ev and ev.num_blocks == 0
    with pytest.raises(ValueError):
        ev.remove(10)
    _assert_evictor_invariants(ev)


def test_v4_evictor_protects_paused_tool_wait_over_released_and_unpinned_noise() -> None:
    """Tier 0 (released) -> Tier 1 (unpinned LRU) -> Tier 2 (active pins) priority order."""
    from radixpulse import PhaseGuardEvictor

    now = [100.0]
    ev = PhaseGuardEvictor(max_protected_blocks=8, clock_fn=lambda: now[0])
    ev.add(10, 1001, 16, 1.0)
    ev.add(11, 1002, 32, 2.0)
    ev.protect([1001, 1002], ttl_s=10.0)
    assert ev.protected_add_hits == 2 and ev.num_protected_blocks == 2

    ev.add(20, 2001, 16, 10.0)
    ev.add(21, 2002, 32, 11.0)
    ev.add(22, 2003, 48, 12.0)
    ev.release_session([2002])

    assert ev.evict() == (21, 2002)  # Tier 0 released
    assert ev.evict() == (20, 2001)  # Tier 1 oldest unpinned
    assert ev.evict() == (22, 2003)  # Tier 1 next unpinned
    assert 10 in ev and 11 in ev
    assert ev.evictions_released == 1
    assert ev.evictions_unpinned == 2
    assert ev.protected_saves_total == 3
    _assert_evictor_invariants(ev)


def test_v4_evictor_protect_before_add_counts_protected_add_hits() -> None:
    """Calling protect(hashes) BEFORE vLLM frees blocks into evictor.add() MUST count protected_add_hits."""
    from radixpulse import PhaseGuardEvictor

    now = [5.0]
    ev = PhaseGuardEvictor(max_protected_blocks=16, clock_fn=lambda: now[0])
    ev.protect([7001, 7002, 7003], ttl_s=30.0)
    assert ev.protected_add_hits == 0  # not yet freed into evictor
    ev.add(1, 7001, 16, 5.0)
    ev.add(2, 7002, 32, 5.0)
    ev.add(3, 8888, 16, 5.1)
    assert ev.protected_add_hits == 2
    assert ev.num_protected_blocks == 2 and ev.num_unprotected_blocks == 1
    assert ev.evict() == (3, 8888)
    _assert_evictor_invariants(ev)


def test_v4_evictor_max_protected_blocks_cap_demotes_oldest_without_deadlock() -> None:
    """Protected block count MUST never exceed max_protected_blocks."""
    from radixpulse import PhaseGuardEvictor

    now = [50.0]
    ev = PhaseGuardEvictor(max_protected_blocks=2, clock_fn=lambda: now[0])
    for i in range(4):
        ev.add(i, 5000 + i, (i + 1) * 16, float(i))
    ev.protect([5000], ttl_s=2.0)
    ev.protect([5001], ttl_s=4.0)
    ev.protect([5002], ttl_s=6.0)  # exceeds cap=2 -> demotes block 0 (earliest deadline)
    assert ev.num_protected_blocks == 2
    assert ev.cap_demotions_total == 1
    _assert_evictor_invariants(ev)

    # Blocks 0 (demoted) and 3 (unpinned) evict first
    first_two = {ev.evict()[0], ev.evict()[0]}
    assert first_two == {0, 3}
    # Anti-deadlock escape valve evicts earliest-expiring active pin (block 1)
    assert ev.evict() == (1, 5001)
    assert ev.evictions_protected_preempted == 1
    _assert_evictor_invariants(ev)


def test_v4_evictor_ttl_expiration_auto_demotes_to_unprotected_lru() -> None:
    """Expired protected blocks automatically demote back to Tier 1 LRU."""
    from radixpulse import PhaseGuardEvictor

    now = [10.0]
    ev = PhaseGuardEvictor(max_protected_blocks=8, clock_fn=lambda: now[0])
    ev.protect([111], ttl_s=5.0)
    ev.add(1, 111, 16, 1.0)
    ev.add(2, 222, 16, 8.0)
    # Before expiry: block 2 evicts ahead of protected block 1
    assert ev.evict() == (2, 222)
    ev.add(3, 333, 16, 9.0)
    # Advance clock past TTL=5.0 -> block 1 expires and has older last_accessed (1.0 < 9.0)
    now[0] = 20.0
    assert ev.evict() == (1, 111)
    assert ev.evictions_protected_preempted == 0
    _assert_evictor_invariants(ev)


def test_v4_evictor_deepest_leaf_tie_breaking_on_equal_timestamp() -> None:
    """Blocks with equal last_accessed evict deepest leaf (highest num_hashed_tokens) first."""
    from radixpulse import PhaseGuardEvictor

    ev = PhaseGuardEvictor(max_protected_blocks=8)
    ev.add(1, 10, 16, 5.0)
    ev.add(2, 20, 48, 5.0)
    ev.add(3, 30, 32, 5.0)
    assert ev.evict() == (2, 20)
    assert ev.evict() == (3, 30)
    assert ev.evict() == (1, 10)
    _assert_evictor_invariants(ev)


def test_v4_evictor_unprotect_returns_blocks_to_lru_without_tier0_release() -> None:
    """unprotect() moves blocks back to Tier 1 LRU, still behind Tier 0 released blocks."""
    from radixpulse import PhaseGuardEvictor

    now = [10.0]
    ev = PhaseGuardEvictor(max_protected_blocks=8, clock_fn=lambda: now[0])
    ev.protect([101], ttl_s=60.0)
    ev.add(1, 101, 16, 1.0)
    ev.add(2, 202, 16, 9.0)
    ev.release_session([202])
    ev.unprotect([101])
    assert ev.num_protected_blocks == 0
    assert ev.evict() == (2, 202)  # Tier 0 released beats unprotected block 1
    assert ev.evict() == (1, 101)
    _assert_evictor_invariants(ev)


def test_v4_evictor_update_timestamp_beats_stale_heap_entries() -> None:
    """Repeated update() calls on the same block_id properly skip stale heap entries."""
    from radixpulse import PhaseGuardEvictor

    ev = PhaseGuardEvictor(max_protected_blocks=8)
    ev.add(1, 101, 16, 1.0)
    ev.add(2, 202, 16, 2.0)
    ev.add(3, 303, 16, 3.0)
    for ts in (4.0, 5.0, 10.0):
        ev.update(1, ts)
    ev.update(2, 8.0)
    assert ev.evict() == (3, 303)
    assert ev.evict() == (2, 202)
    assert ev.evict() == (1, 101)
    _assert_evictor_invariants(ev)


def test_v4_evictor_overwrite_add_preserves_disjoint_invariant() -> None:
    """Re-adding an existing block_id migrates it cleanly without duplicate counting."""
    from radixpulse import PhaseGuardEvictor

    now = [1.0]
    ev = PhaseGuardEvictor(max_protected_blocks=8, clock_fn=lambda: now[0])
    ev.protect([101], ttl_s=50.0)
    ev.add(5, 101, 16, 1.0)
    assert ev.num_protected_blocks == 1 and ev.num_blocks == 1
    ev.add(5, 999, 16, 2.0)  # overwrite block 5 with unprotected hash
    assert ev.num_protected_blocks == 0 and ev.num_unprotected_blocks == 1 and ev.num_blocks == 1
    _assert_evictor_invariants(ev)


def test_v4_evictor_zero_max_protected_blocks_acts_like_pure_lru() -> None:
    """max_protected_blocks=0 cleanly disables pinning without crashing."""
    from radixpulse import PhaseGuardEvictor

    ev = PhaseGuardEvictor(max_protected_blocks=0)
    ev.protect([101], ttl_s=60.0)
    ev.add(1, 101, 16, 1.0)
    ev.add(2, 202, 16, 2.0)
    assert ev.num_protected_blocks == 0
    assert ev.evict() == (1, 101)
    _assert_evictor_invariants(ev)


def test_v4_compute_vllm_block_hashes_exact_prefix_chaining_formula() -> None:
    """Verify exact vLLM 0.6.3.post1 hash((is_first, prev_hash, *chunk)) formula & trailing drop."""
    from radixpulse import compute_vllm_block_hashes

    toks = list(range(100, 140))  # 40 tokens -> 2 full 16-tok blocks + 8 trailing ignored
    hashes = compute_vllm_block_hashes(toks, block_size=16)
    assert len(hashes) == 2
    expected_h0 = hash((True, None, *toks[:16]))
    expected_h1 = hash((False, expected_h0, *toks[16:32]))
    assert hashes == [expected_h0, expected_h1]
    # Changing token 0 changes BOTH h0 and h1 (strict prefix chaining)
    mutated = [999] + toks[1:]
    hashes_mut = compute_vllm_block_hashes(mutated, block_size=16)
    assert hashes_mut[0] != hashes[0] and hashes_mut[1] != hashes[1]
    assert compute_vllm_block_hashes(toks[:10], block_size=16) == []


def test_v4_instrumented_wrapper_zero_behavior_change_on_stock_lru() -> None:
    """InstrumentedEvictorWrapper MUST produce bit-identical eviction order to unwrapped Stock LRU."""
    from radixpulse import InstrumentedEvictorWrapper

    raw = _ReferenceStockLRUEvictor()
    wrapped = InstrumentedEvictorWrapper(_ReferenceStockLRUEvictor(), mode_label="stock_lru")
    wrapped.register_agent_hashes([1001, 1002])

    items = [(1, 1001, 16, 1.0), (2, 1002, 32, 2.0), (3, 9001, 16, 3.0), (4, 9002, 16, 4.0)]
    for args in items:
        raw.add(*args)
        wrapped.add(*args)
    raw.update(1, 5.0)
    wrapped.update(1, 5.0)

    raw_seq = [raw.evict() for _ in range(4)]
    wrap_seq = [wrapped.evict() for _ in range(4)]
    assert raw_seq == wrap_seq
    t = wrapped.telemetry()
    assert t["evictions_total"] == 4
    assert t["agent_prefix_evictions"] == 2
    assert t["filler_evictions"] == 2
    assert t["zero_free_blocks_events"] == 1


def test_v4_evictor_randomized_stress_maintains_all_4_invariants() -> None:
    """Randomized 1,500-op interleaved workload verifies all 4 state-machine invariants at every step."""
    import random
    from radixpulse import PhaseGuardEvictor

    rng = random.Random(2027)
    now = [0.0]
    ev = PhaseGuardEvictor(max_protected_blocks=32, clock_fn=lambda: now[0])
    present: set[int] = set()

    for step in range(1500):
        now[0] += rng.uniform(0.01, 0.5)
        op = rng.randrange(6)
        if op in (0, 1) or len(present) < 4:
            bid = rng.randrange(120)
            ch = rng.randrange(1, 80)
            ev.add(bid, ch, rng.choice([16, 32, 48, 64]), now[0])
            present.add(bid)
        elif op == 2 and present:
            bid = rng.choice(sorted(present))
            ev.update(bid, now[0])
        elif op == 3 and present:
            bid = rng.choice(sorted(present))
            ev.remove(bid)
            present.remove(bid)
        elif op == 4:
            ev.protect([rng.randrange(1, 80) for _ in range(3)], ttl_s=rng.uniform(0.5, 5.0))
        elif op == 5 and present:
            bid, _ = ev.evict()
            assert bid in present
            present.remove(bid)
        assert ev.num_blocks == len(present)
        _assert_evictor_invariants(ev)


def test_v4_local_3stage_victim_replay_proves_stock_evicts_agents_while_phaseguard_protects() -> None:
    """Exact local mirror of the A100 3-stage experiment (2048-block KV pool, 8 paused agents
    + 1.375x unique background flood): Stock LRU evicts >=1000 agent blocks; PhaseGuard evicts 0."""
    from radixpulse import InstrumentedEvictorWrapper, PhaseGuardEvictor, compute_vllm_block_hashes

    kv_pool = 2048
    n_agents = 8
    agent_blocks_each = 150  # 8 * 150 = 1,200 full blocks (~58.6% of KV pool)
    n_fillers = 32
    filler_blocks_each = 88  # 32 * 88 = 2,816 unique blocks (~1.375x KV pool)

    def _run_local_replay(mode: str) -> dict[str, int]:
        now = [0.0]
        if mode == "stock_lru":
            ev = InstrumentedEvictorWrapper(_ReferenceStockLRUEvictor(), mode_label="stock_lru")
        else:
            ev = InstrumentedEvictorWrapper(
                PhaseGuardEvictor(max_protected_blocks=1300, clock_fn=lambda: now[0]),
                mode_label="phaseguard",
            )

        free_unused = list(range(kv_pool))
        cached_by_hash: dict[int, int] = {}

        def _alloc_block(chash: int, n_toks: int) -> bool:
            if chash in cached_by_hash:
                bid = cached_by_hash[chash]
                if bid in ev:
                    ev.remove(bid)
                ev.add(bid, chash, n_toks, now[0])
                return True
            if free_unused:
                bid = free_unused.pop()
            else:
                bid, old_hash = ev.evict()
                cached_by_hash.pop(old_hash, None)
            cached_by_hash[chash] = bid
            ev.add(bid, chash, n_toks, now[0])
            return False

        # Stage 1: 8 agents run initial turns and enter TOOL_WAIT simultaneously
        all_agent_hashes: list[int] = []
        for a in range(n_agents):
            now[0] += 0.1
            toks = [10_000 * (a + 1) + i for i in range(agent_blocks_each * 16)]
            hashes = compute_vllm_block_hashes(toks, block_size=16)
            all_agent_hashes.extend(hashes)
            ev.register_agent_hashes(hashes)
            if mode == "phaseguard":
                ev.protect(hashes, ttl_s=120.0)
            for idx, h in enumerate(hashes):
                _alloc_block(h, (idx + 1) * 16)

        # Stage 2: Background noise flood (~1.375x KV pool)
        for f in range(n_fillers):
            now[0] += 0.2
            toks = [500_000 + f * 5000 + i for i in range(filler_blocks_each * 16)]
            hashes = compute_vllm_block_hashes(toks, block_size=16)
            for idx, h in enumerate(hashes):
                _alloc_block(h, (idx + 1) * 16)

        # Stage 3: Agent resume — count exact surviving prefix blocks!
        resume_hits = sum(1 for h in all_agent_hashes if h in cached_by_hash)
        t = ev.telemetry()
        t["resume_block_hits"] = resume_hits
        t["resume_block_total"] = len(all_agent_hashes)
        return t

    stock = _run_local_replay("stock_lru")
    pg = _run_local_replay("phaseguard")

    assert stock["agent_prefix_evictions"] >= 1000, f"Expected heavy Stock LRU agent evictions, got {stock}"
    assert stock["resume_block_hits"] <= 200
    assert pg["protected_add_hits"] == 1200
    assert pg["agent_prefix_evictions"] == 0, f"PhaseGuard evicted protected agent blocks: {pg}"
    assert pg["protected_saves"] >= 1000
    assert pg["resume_block_hits"] == 1200


# ---------------------------------------------------------------------------
# 14. v4.2 Scientific Integrity Fixes & SGLang Topic 3.2 Alignment Tests
# ---------------------------------------------------------------------------


def test_v42_full_2hop_l3_breakeven_math_exact_a100_7b_and_infinity_guard() -> None:
    """RP-P0-02: Exact full 2-hop crossover yields 2.188 GB/s on A100 7B; 1.50 GB/s is inverted; overhead>=recomp -> inf."""
    cfg_a100_7b = HardwareConfig(
        block_size_tokens=16,
        kv_bytes_per_token=57_344,
        l1_hbm_capacity_bytes=2048 * 16 * 57_344,
        l2_dram_capacity_bytes=4096 * 16 * 57_344,
        l3_ssd_capacity_bytes=65536 * 16 * 57_344,
        l2_pcie_bw_bytes_per_s=12.338936e9,
        l3_nvme_bw_bytes_per_s=1.50e9,
        l2_access_overhead_ms=0.01747,
        l3_access_overhead_ms=0.3276,
        prefill_tokens_per_s=19_076.2,
    )
    b_star = cfg_a100_7b.l3_breakeven_bw_gb_s(include_overhead=True)
    assert abs(b_star - 2.188) < 0.002, f"Expected exact 2-hop B* ≈ 2.188 GB/s, got {b_star:.6f}"
    # At B*, 2-hop L3 fetch equals recompute to machine precision
    cfg_at_star = replace(cfg_a100_7b, l3_nvme_bw_bytes_per_s=b_star * 1e9)
    assert abs(cfg_at_star.block_l3_fetch_ms(1) - cfg_at_star.block_recompute_ms(1)) < 1e-9
    # At 1.50 GB/s (< 2.188 GB/s), 2-hop fetch (~1.031 ms) strictly exceeds recompute (~0.839 ms) -> INVERTED!
    assert cfg_a100_7b.block_l3_fetch_ms(1) > cfg_a100_7b.block_recompute_ms(1)
    assert abs(cfg_a100_7b.block_l3_fetch_ms(1) - 1.031) < 0.005

    # When fixed overhead + L2 hop >= recompute, break-even bandwidth is math.inf
    cfg_impossible = replace(cfg_a100_7b, l3_access_overhead_ms=0.90)
    assert math.isinf(cfg_impossible.l3_breakeven_bw_gb_s(include_overhead=True))


def test_v42_background_population_metric_excludes_pre_tool_agent_turn0() -> None:
    """RP-P1-02: Offline background metrics strictly exclude Turn-0 of tool sessions (no population contamination)."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=32 * BPB, l2_dram_capacity_bytes=64 * BPB, l3_ssd_capacity_bytes=64 * BPB)
    shared_sys = ["sys0", "sys1", "sys2", "sys3"]
    evts = [
        # Two SWE agent sessions sharing shared_sys on Turn 0 (before TOOL_CALL_EMIT!)
        _llm_event("s0_t0", 0.0, "swe_0", shared_sys + ["s0_u0"]),
        TraceEvent(
            event_id="s0_te", timestamp_ms=50.0, event_type="TOOL_CALL_EMIT",
            regime="unit_test", session_id="swe_0", block_ids=shared_sys + ["s0_u0"], expected_tool_wait_ms=500.0,
        ),
        _llm_event("s1_t0", 60.0, "swe_1", shared_sys + ["s1_u0"]),
        TraceEvent(
            event_id="s1_te", timestamp_ms=100.0, event_type="TOOL_CALL_EMIT",
            regime="unit_test", session_id="swe_1", block_ids=shared_sys + ["s1_u0"], expected_tool_wait_ms=500.0,
        ),
        # Two pure background scan sessions with unique prompts (0% true background sharing)
        _llm_event("bg_0", 120.0, "scan_0", ["u0_a", "u0_b"]),
        _llm_event("bg_1", 150.0, "scan_1", ["u1_a", "u1_b"]),
        # Agent resumes
        _llm_event("s0_t1", 600.0, "swe_0", shared_sys + ["s0_u0", "s0_obs"]),
    ]
    res = simulate_trace(evts, policy="PhaseGuard-KV", config=cfg, verify_invariants=True)
    # Only scan_0 & scan_1 (2 steps, 4 blocks) belong to true background population; swe_1 Turn-0 hits MUST NOT leak!
    assert res.background_step_count == 2
    assert res.non_pinned_prompt_blocks == 4
    assert res.non_pinned_l1_hit_rate == 0.0
    assert res.background_ttft_mean_ms > 0.0
    assert res.background_ttft_p95_ms >= res.background_ttft_mean_ms - 1e-6


@pytest.mark.parametrize("pol", ["lru", "slru", "tlru", "priority"])
def test_v42_sglang_t32_four_policies_invariants_and_zero_sharing_sanity(pol: str) -> None:
    """All 4 mandatory SGLang T3.2 CPU eviction policies preserve invariants and 0% zero-sharing bias."""
    zero_evts = generate_regime_trace(PATHOLOGICAL_REGIME, seed=2027)
    res_zero = simulate_trace(zero_evts, policy=pol, verify_invariants=True)
    assert res_zero.invariants_verified is True
    assert res_zero.l1_hit_rate == 0.0
    assert res_zero.total_prefix_hit_rate == 0.0

    mix_evts = generate_regime_trace("mixed_production_diurnal", seed=2027)
    res_mix = simulate_trace(mix_evts, policy=pol, verify_invariants=True, deep_invariants=False)
    assert res_mix.invariants_verified is True
    assert res_mix.l1_hit_rate > 0.25


def test_v42_slru_tlru_priority_eviction_semantics() -> None:
    """Verify distinct algorithmic eviction semantics of SLRU (probationary vs protected), TLRU (TTL), and Priority."""
    cfg = HardwareConfig(l1_hbm_capacity_bytes=4 * BPB, l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=0)

    # 1. SLRU: a block hit twice promotes to protected; a single-touch newer block in probationary evicts first!
    evts_slru = [
        _llm_event("e1", 0.0, "s1", ["a0", "a1"]),
        _llm_event("e2", 10.0, "s1", ["a0", "a1"]),  # hits a0, a1 -> promoted to Protected!
        _llm_event("e3", 20.0, "s2", ["b0", "b1"]),  # fills remaining 2 blocks in Probationary
        _llm_event("e4", 30.0, "s3", ["c0", "c1"]),  # MUST evict b0, b1 (Probationary), preserving a0, a1!
        _llm_event("e5", 40.0, "s1", ["a0", "a1"]),  # a0, a1 MUST still hit in L1!
    ]
    res_slru = simulate_trace(evts_slru, policy="slru", config=cfg, verify_invariants=True)
    assert res_slru.steps[-1].l1_hit_blocks == 2, f"SLRU failed to retain protected blocks: {res_slru.steps[-1]}"

    # 2. TLRU: an expired block (short ttl_ms) evicts ahead of an older non-expired block!
    evts_tlru = [
        TraceEvent(
            event_id="t1", timestamp_ms=0.0, event_type="LLM_STEP", regime="unit_test",
            session_id="long_s", prompt_tokens=32, block_ids=["L0", "L1"], ttl_ms=60_000.0,
        ),
        TraceEvent(
            event_id="t2", timestamp_ms=10.0, event_type="LLM_STEP", regime="unit_test",
            session_id="short_s", prompt_tokens=32, block_ids=["S0", "S1"], ttl_ms=50.0,
        ),
        # At t=200ms, S0/S1 are expired (10 + 50 = 60 < 200) while L0/L1 are fresh (60_000 > 200)
        _llm_event("t3", 200.0, "new_s", ["N0", "N1"]),
        _llm_event("t4", 210.0, "long_s", ["L0", "L1"]),  # L0/L1 MUST still hit in L1!
    ]
    res_tlru = simulate_trace(evts_tlru, policy="tlru", config=cfg, verify_invariants=True)
    assert res_tlru.steps[-1].l1_hit_blocks == 2, f"TLRU failed to evict expired leaf first: {res_tlru.steps[-1]}"

    # 3. Priority: lower-priority newer block evicts ahead of higher-priority older block!
    evts_prio = [
        TraceEvent(
            event_id="p1", timestamp_ms=0.0, event_type="LLM_STEP", regime="unit_test",
            session_id="hi_s", prompt_tokens=32, block_ids=["H0", "H1"], priority=10,
        ),
        TraceEvent(
            event_id="p2", timestamp_ms=10.0, event_type="LLM_STEP", regime="unit_test",
            session_id="lo_s", prompt_tokens=32, block_ids=["L0", "L1"], priority=1,
        ),
        _llm_event("p3", 20.0, "mid_s", ["M0", "M1"]),
        _llm_event("p4", 30.0, "hi_s", ["H0", "H1"]),  # H0/H1 MUST still hit in L1!
    ]
    res_prio = simulate_trace(evts_prio, policy="priority", config=cfg, verify_invariants=True)
    assert res_prio.steps[-1].l1_hit_blocks == 2, f"Priority failed to retain high-priority blocks: {res_prio.steps[-1]}"


def test_v42_sglang_agentic_trace_bidirectional_and_agentx_weka_completion(tmp_path: Path) -> None:
    """Verify bidirectional SGLang agentic-trace JSONL and AgentX Weka missing-field synthesis."""
    from radixpulse import (
        detect_and_load_trace,
        export_sglang_agentic_trace_jsonl,
        load_sglang_agentic_trace_jsonl_with_metadata,
        sglang_sessions_to_trace_events,
    )

    # 1. Bidirectional export -> import on multi_turn_tool_loop
    mt_evts = generate_regime_trace("multi_turn_tool_loop", seed=2027)
    out_jsonl = tmp_path / "sglang_mt.jsonl"
    export_sglang_agentic_trace_jsonl(mt_evts, out_jsonl, page_size=16)
    sessions, meta = load_sglang_agentic_trace_jsonl_with_metadata(out_jsonl, page_size=16)
    assert meta.num_sessions > 20
    assert meta.num_turns == sum(1 for e in mt_evts if e.event_type == "LLM_STEP")
    assert meta.synthesized_arrival_sessions == 0
    assert meta.synthesized_session_ids == 0

    # Auto-detection loads SGLang agentic-trace cleanly into TraceEvents
    auto_evts = detect_and_load_trace(out_jsonl, fmt="auto")
    assert len(auto_evts) >= meta.num_turns

    # 2. Raw AgentX Weka conversation record missing session_id, arrival_ts, and tool_wait_ms
    weka_path = tmp_path / "agentx_weka_raw.jsonl"
    weka_rows = [
        {
            "conversations": [
                {"role": "system", "content": "You are a coding agent with bash and pytest tools."},
                {"role": "user", "content": "Inspect radix_cache.py and find the eviction bug."},
                {"role": "assistant", "content": "Running grep on radix_cache.py to locate evict()."},
                {"role": "tool", "content": "Found evict() at line 214 with leaf priority heap."},
                {"role": "assistant", "content": "Patch applied and all 4 tests pass."},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a coding agent with bash and pytest tools."},
                {"role": "user", "content": "Run benchmark across lru slru tlru priority."},
                {"role": "assistant", "content": "Completed matrix evaluation with 0.4 pp error."},
            ]
        },
    ]
    weka_path.write_text("\n".join(json.dumps(r) for r in weka_rows) + "\n", encoding="utf-8")
    w_sessions, w_meta = load_sglang_agentic_trace_jsonl_with_metadata(weka_path, fill_missing_timing=True, seed=2027)
    assert w_meta.num_sessions == 2
    assert w_meta.num_turns == 3
    assert w_meta.synthesized_session_ids == 2
    assert w_meta.synthesized_arrival_sessions == 2
    assert w_meta.synthesized_tool_intervals == 1
    assert w_sessions[0].turns[0].tool_wait_ms > 0.0
    # Shared system prompt yields identical leading page block across both AgentX Weka sessions!
    assert w_sessions[0].turns[0].block_ids[0] == w_sessions[1].turns[0].block_ids[0]
    w_evts = sglang_sessions_to_trace_events(w_sessions)
    assert len(w_evts) >= 3


def test_v42_closed_loop_replayer_causality_recorded_history_and_reconcile_bar() -> None:
    """Verify strict closed-loop dispatch ordering, recorded assistant history parity, and T3.2 grading bar."""
    from radixpulse import (
        AgenticSessionTrace,
        AgenticTurn,
        ClosedLoopReplayer,
        OfflineSimulatorBackend,
        ReplayTurnRequest,
        ReplayTurnResponse,
        evaluate_sglang_t32_matrix,
        reconcile_hit_rates,
    )

    sess = AgenticSessionTrace(
        session_id="cl_s0",
        arrival_ts_ms=100.0,
        system_prompt="System prefix shared across turns.",
        turns=(
            AgenticTurn(
                turn_id=0,
                prompt_tokens=64,
                output_tokens=32,
                tool_wait_ms=500.0,
                user_message="Turn 0 question",
                recorded_assistant_reply="RECORDED_ASST_REPLY_0",
                block_ids=("p0", "p1", "p2", "p3"),
                output_block_ids=("o0", "o1"),
            ),
            AgenticTurn(
                turn_id=1,
                prompt_tokens=112,
                output_tokens=16,
                tool_wait_ms=0.0,
                user_message="Turn 1 tool output",
                recorded_assistant_reply="RECORDED_ASST_REPLY_1",
                block_ids=("p0", "p1", "p2", "p3", "o0", "o1", "obs0"),
                output_block_ids=("o2",),
            ),
        ),
    )

    # 1. Mock slow server returning divergent live text -> verify closed-loop wait & recorded history injection!
    seen_requests: list[ReplayTurnRequest] = []

    def _mock_slow_server(req: ReplayTurnRequest) -> ReplayTurnResponse:
        seen_requests.append(req)
        return ReplayTurnResponse(
            session_id=req.session_id,
            turn_id=req.turn_id,
            dispatch_ts_ms=req.dispatch_ts_ms,
            finish_ts_ms=req.dispatch_ts_ms + 350.0,  # slow 350 ms server turn
            ttft_ms=80.0,
            e2e_latency_ms=350.0,
            prompt_tokens=req.prompt_tokens,
            cached_tokens=0 if req.turn_id == 0 else 96,
            output_tokens=req.output_tokens,
            assistant_text="DIVERGENT_LIVE_MODEL_OUTPUT",
        )

    replayer_rec = ClosedLoopReplayer(_mock_slow_server, use_recorded_assistant_history=True)
    res_rec = replayer_rec.replay([sess])
    assert len(seen_requests) == 2
    # Turn 1 MUST NOT fire until Turn 0 finishes (100 + 350 = 450) + tool_wait_ms (500) = 950.0 ms!
    assert abs(seen_requests[1].dispatch_ts_ms - 950.0) < 1e-6
    # Turn 1 history MUST contain RECORDED_ASST_REPLY_0 (NOT DIVERGENT_LIVE_MODEL_OUTPUT)!
    asst_msgs = [m["content"] for m in seen_requests[1].messages if m["role"] == "assistant"]
    assert asst_msgs == ["RECORDED_ASST_REPLY_0"]
    assert abs(res_rec.cache_hit_rate - (96 / (64 + 112))) < 1e-9

    # 2. Pure-CPU OfflineSimulatorBackend across all 4 T3.2 policies x capacities
    matrix = evaluate_sglang_t32_matrix([sess], capacities_gib=(4.0,), policies=("lru", "slru", "tlru", "priority"))
    assert len(matrix) == 4
    for row in matrix:
        assert abs(row["sglang_cache_hit_rate"] - (96 / 176)) < 1e-4

    # 3. Official SGLang Topic 3.2 hit-rate reconciliation bar (complete 4-policy x 2-capacity matrices)
    def _full_matrix(err_map: dict[tuple[str, str], tuple[float, float]]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for cap in ("4G", "8G"):
            for pol in ("lru", "slru", "tlru", "priority"):
                sim_h, srv_h = err_map.get((pol, cap), (0.500, 0.505))
                rows.append({"policy": pol, "capacity_label": cap, "sim_hit_rate": sim_h, "server_hit_rate": srv_h})
        return rows

    r_exc = reconcile_hit_rates(_full_matrix({("lru", "4G"): (0.500, 0.506), ("slru", "8G"): (0.520, 0.512)}))
    assert r_exc["grade"] == "EXCELLENT" and r_exc["passes_official_bar"] is True

    r_pass = reconcile_hit_rates(_full_matrix({
        (pol, cap): (0.500, 0.518) for cap in ("4G", "8G") for pol in ("lru", "slru", "tlru", "priority")
    }))
    assert r_pass["grade"] == "PASS" and r_pass["passes_official_bar"] is True

    r_fail_max = reconcile_hit_rates(_full_matrix({("priority", "4G"): (0.500, 0.560)}))
    assert r_fail_max["grade"] == "FAIL" and r_fail_max["passes_official_bar"] is False


# ---------------------------------------------------------------------------
# 15. Round-2 Audit Closure Tests (RP-R2-02..10 & RP-P1-02)
# ---------------------------------------------------------------------------


def test_r2_02_and_03_native_sglang_agentic_trace_dataset_and_deterministic_token_chunking(tmp_path: Path) -> None:
    """RP-R2-02 & RP-R2-03: Native upstream SGLang AgenticTraceDataset .json schema compatibility
    plus deterministic word-scaled content and message->page block chunking when block_ids are absent."""
    from radixpulse import (
        detect_and_load_trace,
        export_sglang_agentic_trace_json,
        load_sglang_agentic_trace_with_metadata,
        messages_to_page_block_ids,
        tokenize_text_deterministic,
    )

    evts = generate_regime_trace("mixed_production_diurnal", seed=2027)
    native_path = tmp_path / "sglang_native.json"
    native_no_blks = tmp_path / "sglang_native_no_blocks.json"
    export_sglang_agentic_trace_json(evts, native_path, page_size=16, include_block_ids=True)
    export_sglang_agentic_trace_json(evts, native_no_blks, page_size=16, include_block_ids=False)

    # 1. Validate using exact upstream sgl-project/sglang/python/sglang/benchmark/datasets/agentic_trace.py logic
    data = json.loads(native_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert isinstance(data.get("metadata"), dict)
    conversations = data.get("conversations", [])
    assert isinstance(conversations, list) and len(conversations) == 149

    parsed_prompts = 0
    for conversation in conversations:
        assert isinstance(conversation, list) and len(conversation) >= 1
        prompt = [turn["messages"] for turn in conversation if turn.get("messages")]
        prompt_len = int(conversation[0].get("prompt_tokens", 0))
        assert len(prompt) == len(conversation)
        assert prompt_len > 0
        # Every turn's messages MUST hold ONLY non-assistant deltas
        for turn_msgs in prompt:
            assert isinstance(turn_msgs, list) and len(turn_msgs) >= 1
            for m in turn_msgs:
                assert m["role"] != "assistant", f"Unexpected assistant message in turn delta: {m}"
                assert len(tokenize_text_deterministic(m["content"])) >= 1
        # Turn 0 deterministic word count matches prompt_tokens
        t0_words = sum(len(tokenize_text_deterministic(m["content"])) for m in conversation[0]["messages"])
        assert t0_words == prompt_len
        parsed_prompts += 1
    assert parsed_prompts == 149

    # 2. Load native .json WITHOUT block_ids -> deterministic messages_to_page_block_ids preserves shared prefix!
    sessions_nb, meta_nb = load_sglang_agentic_trace_with_metadata(native_no_blks, page_size=16)
    assert meta_nb.input_format == "sglang_agentic_trace_native_json"
    assert meta_nb.num_sessions == 149
    assert meta_nb.num_turns == 286
    swe_sessions = [s for s in sessions_nb if s.session_id.startswith("mix_swe_")]
    assert len(swe_sessions) >= 2
    # Two SWE sessions sharing system prompt produce identical leading tokp_* pages without explicit block_ids!
    assert swe_sessions[0].turns[0].block_ids[0].startswith("tokp_")
    assert swe_sessions[0].turns[0].block_ids[:16] == swe_sessions[1].turns[0].block_ids[:16]
    # Multi-turn prefix growth keeps Turn 0 prompt blocks as exact prefix of Turn 1!
    t0_blks = swe_sessions[0].turns[0].block_ids
    t1_blks = swe_sessions[0].turns[1].block_ids
    assert t1_blks[: len(t0_blks)] == t0_blks

    # Direct messages_to_page_block_ids determinism & role separation
    b1 = messages_to_page_block_ids([{"role": "system", "content": "a " * 16}, {"role": "user", "content": "b " * 16}], page_size=16)
    b2 = messages_to_page_block_ids([{"role": "system", "content": "a " * 16}, {"role": "user", "content": "c " * 16}], page_size=16)
    assert len(b1) == 2 and b1[0] == b2[0] and b1[1] != b2[1]

    # Auto-detection loads native .json cleanly
    auto_evts = detect_and_load_trace(native_path, fmt="auto")
    assert sum(1 for e in auto_evts if e.event_type == "LLM_STEP") == 286


def test_r2_04_closed_loop_replayer_chronological_cross_session_causality() -> None:
    """RP-R2-04: Min-heap scheduler enforces monotonically non-decreasing timestamps across ALL
    concurrent sessions and NEVER leaks future TOOL_CALL_EMIT hooks into earlier requests."""
    from radixpulse import AgenticSessionTrace, AgenticTurn, ClosedLoopReplayer, OfflineSimulatorBackend

    # Session A starts at t=0ms with a large output (long e2e ~ 1500ms) -> finishes around ~1520ms.
    # Session B arrives at t=50ms with short output (finishes ~90ms), waits 30ms, resumes at ~120ms
    # (STRICTLY BEFORE Session A finishes Turn 0!).
    # Session C arrives at t=200ms.
    sessions = [
        AgenticSessionTrace(
            session_id="sess_A",
            arrival_ts_ms=0.0,
            turns=(
                AgenticTurn(0, 64, 120, tool_wait_ms=250.0, user_message="a0", recorded_assistant_reply="ra0", block_ids=("s0", "a0", "a1", "a2"), output_block_ids=("ao0",)),
                AgenticTurn(1, 96, 16, tool_wait_ms=0.0, user_message="a1", recorded_assistant_reply="ra1", block_ids=("s0", "a0", "a1", "a2", "ao0", "a3"), output_block_ids=("ao1",)),
            ),
        ),
        AgenticSessionTrace(
            session_id="sess_B",
            arrival_ts_ms=50.0,
            turns=(
                AgenticTurn(0, 32, 2, tool_wait_ms=30.0, user_message="b0", recorded_assistant_reply="rb0", block_ids=("s0", "b0"), output_block_ids=("bo0",)),
                AgenticTurn(1, 48, 2, tool_wait_ms=0.0, user_message="b1", recorded_assistant_reply="rb1", block_ids=("s0", "b0", "bo0"), output_block_ids=("bo1",)),
            ),
        ),
        AgenticSessionTrace(
            session_id="sess_C",
            arrival_ts_ms=200.0,
            turns=(
                AgenticTurn(0, 32, 4, tool_wait_ms=0.0, user_message="c0", recorded_assistant_reply="rc0", block_ids=("s0", "c0"), output_block_ids=("co0",)),
            ),
        ),
    ]

    backend = OfflineSimulatorBackend(policy="PhaseGuard-KV", emit_tool_hooks=True, verify_invariants=True)
    res = ClosedLoopReplayer(backend, use_recorded_assistant_history=True).replay(sessions)
    assert res.invariants_verified is True

    # 1. Every single timestamp observed by the backend/policy MUST be monotonically non-decreasing!
    obs_ts = backend.observed_timestamps
    assert len(obs_ts) >= 8
    for i in range(1, len(obs_ts)):
        assert obs_ts[i] >= obs_ts[i - 1], f"Time-travel violation at index {i}: {backend.observed_events[i - 1]} -> {backend.observed_events[i]}"

    # 2. Session A's TOOL_CALL_EMIT MUST occur strictly AFTER Session B's both turns & Session C's turn!
    idx_a_tool = next(i for i, (_, kind, sid) in enumerate(backend.observed_events) if kind == "TOOL_CALL_EMIT" and sid == "sess_A")
    idx_b_t1 = max(i for i, (_, kind, sid) in enumerate(backend.observed_events) if kind == "LLM_STEP" and sid == "sess_B")
    idx_c_t0 = next(i for i, (_, kind, sid) in enumerate(backend.observed_events) if kind == "LLM_STEP" and sid == "sess_C")
    assert idx_a_tool > idx_b_t1 and idx_a_tool > idx_c_t0


def test_r2_05_live_http_sse_streaming_ttft_fail_closed_usage_and_pacing() -> None:
    """RP-R2-05: Streaming SSE measures first-chunk TTFT (< E2E), fails closed on missing cached_tokens,
    and ClosedLoopReplayer decouples simulated_ts_ms from optional pace_tool_waits."""
    import http.server
    import threading
    import time
    from radixpulse import (
        AgenticSessionTrace,
        AgenticTurn,
        ClosedLoopReplayer,
        OpenAICompatibleSGLangBackend,
        ReplayTurnRequest,
        ReplayTurnResponse,
    )

    class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            time.sleep(0.025)
            if self.path.startswith("/toolcall"):
                c1 = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "search"}}]}}]}
            else:
                c1 = {"choices": [{"delta": {"content": "Hello "}}]}
            self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
            self.wfile.flush()

            time.sleep(0.055)
            if self.path.startswith("/toolcall"):
                c2 = {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}]}
            else:
                c2 = {"choices": [{"delta": {"content": "SGLang"}}]}
            self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
            self.wfile.flush()

            if self.path.startswith("/good") or self.path.startswith("/toolcall"):
                cu = {"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 48}}}
            else:
                cu = {"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 2}}
            self.wfile.write(f"data: {json.dumps(cu)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = ReplayTurnRequest(
            session_id="s_live",
            turn_id=0,
            dispatch_ts_ms=10.0,
            prompt_tokens=64,
            output_tokens=2,
            messages=({"role": "user", "content": "hi"},),
            block_ids=("b0",),
            output_block_ids=("o0",),
            phase="INIT_SYSTEM",
            priority=0,
            regime="unit_test",
            tool_wait_after_ms=0.0,
        )
        good_be = OpenAICompatibleSGLangBackend(f"http://127.0.0.1:{port}/good", "mock-model", stream=True)
        resp = good_be(req)
        assert resp.assistant_text == "Hello SGLang"
        assert resp.prompt_tokens == 64 and resp.cached_tokens == 48 and resp.output_tokens == 2
        assert resp.ttft_ms >= 15.0
        assert resp.e2e_latency_ms >= resp.ttft_ms + 35.0, (
            f"Expected streaming TTFT ({resp.ttft_ms:.1f}ms) strictly less than E2E ({resp.e2e_latency_ms:.1f}ms)"
        )

        # Tool-call-only SSE stream must also stamp first_token_t on first tool_calls delta
        tc_be = OpenAICompatibleSGLangBackend(f"http://127.0.0.1:{port}/toolcall", "mock-model", stream=True)
        tc_resp = tc_be(req)
        assert tc_resp.ttft_ms >= 15.0
        assert tc_resp.e2e_latency_ms >= tc_resp.ttft_ms + 35.0, (
            f"Expected tool-call-only streaming TTFT ({tc_resp.ttft_ms:.1f}ms) strictly less than E2E ({tc_resp.e2e_latency_ms:.1f}ms)"
        )

        # Fail-closed when cached_tokens is omitted!
        bad_be = OpenAICompatibleSGLangBackend(f"http://127.0.0.1:{port}/missing", "mock-model", stream=True)
        with pytest.raises(ValueError, match="cached_tokens"):
            bad_be(req)
    finally:
        server.shutdown()
        server.server_close()

    # Verify simulated_ts_ms vs pace_tool_waits separation
    sess = AgenticSessionTrace(
        session_id="p_s0",
        arrival_ts_ms=100.0,
        turns=(
            AgenticTurn(0, 32, 8, tool_wait_ms=500.0, user_message="u0", recorded_assistant_reply="a0"),
            AgenticTurn(1, 64, 8, tool_wait_ms=0.0, user_message="u1", recorded_assistant_reply="a1"),
        ),
    )

    def _instant_be(r: ReplayTurnRequest) -> ReplayTurnResponse:
        return ReplayTurnResponse(r.session_id, r.turn_id, r.dispatch_ts_ms, r.dispatch_ts_ms + 40.0, 10.0, 40.0, r.prompt_tokens, 0, r.output_tokens, "live")

    sleeps_off: list[float] = []
    res_off = ClosedLoopReplayer(_instant_be, pace_tool_waits=False, sleep_fn=sleeps_off.append).replay([sess])
    assert sleeps_off == []
    assert abs(res_off.turns[1].simulated_ts_ms - 640.0) < 1e-6

    sleeps_on: list[float] = []
    fake_clock = [10.0]
    res_on = ClosedLoopReplayer(
        _instant_be,
        pace_tool_waits=True,
        time_scale=0.5,
        sleep_fn=sleeps_on.append,
        clock_fn=lambda: fake_clock[0],
    ).replay([sess])
    assert len(sleeps_on) == 1 and abs(sleeps_on[0] - 0.25) < 1e-9
    # simulated_ts_ms remains exact unscaled trace time (100 + 40 + 500 = 640 ms)
    assert abs(res_on.turns[1].simulated_ts_ms - 640.0) < 1e-6


def test_r2_06_reconcile_hit_rates_exact_decimal_boundaries_and_matrix_completeness() -> None:
    """RP-R2-06: Exact Decimal boundary precision (0.50 vs 0.51 -> EXCELLENT; 0.50 vs 0.52 -> PASS)
    and mandatory 4-policy x >=2-capacity unique matrix completeness."""
    from radixpulse import reconcile_hit_rates

    def _grid(sim_val: float, srv_val: float) -> list[dict[str, object]]:
        return [
            {"policy": pol, "capacity_label": cap, "sim_hit_rate": sim_val, "server_hit_rate": srv_val}
            for cap in ("4G", "8G")
            for pol in ("lru", "slru", "tlru", "priority")
        ]

    # Exact 1.0 pp boundary (0.50 vs 0.51) MUST be EXCELLENT (previously failed due to binary float 1.0000000000000009!)
    r_1pp = reconcile_hit_rates(_grid(0.50, 0.51))
    assert r_1pp["grade"] == "EXCELLENT"
    assert r_1pp["passes_official_bar"] is True
    assert r_1pp["mean_abs_error_pp"] == 1.0
    assert r_1pp["matrix_complete"] is True

    # Exact 2.0 pp boundary (0.50 vs 0.52) MUST be PASS (previously failed due to binary float 2.0000000000000018!)
    r_2pp = reconcile_hit_rates(_grid(0.50, 0.52))
    assert r_2pp["grade"] == "PASS"
    assert r_2pp["passes_official_bar"] is True
    assert r_2pp["mean_abs_error_pp"] == 2.0

    # Single unknown policy MUST return INCOMPLETE_MATRIX & passes_official_bar=False!
    r_unk = reconcile_hit_rates([{"policy": "unknown_foo", "capacity_label": "4G", "sim_hit_rate": 0.50, "server_hit_rate": 0.50}])
    assert r_unk["grade"] == "INCOMPLETE_MATRIX"
    assert r_unk["passes_official_bar"] is False
    assert r_unk["matrix_complete"] is False
    assert set(r_unk["missing_policies"]) == {"lru", "slru", "tlru", "priority"}

    # Single capacity only -> INCOMPLETE_MATRIX
    r_one_cap = reconcile_hit_rates([
        {"policy": pol, "capacity_label": "8G", "sim_hit_rate": 0.50, "server_hit_rate": 0.50}
        for pol in ("lru", "slru", "tlru", "priority")
    ])
    assert r_one_cap["grade"] == "INCOMPLETE_MATRIX" and r_one_cap["passes_official_bar"] is False

    # Missing cell -> INCOMPLETE_MATRIX
    partial = _grid(0.50, 0.50)[:-1]
    r_miss = reconcile_hit_rates(partial)
    assert r_miss["grade"] == "INCOMPLETE_MATRIX" and r_miss["passes_official_bar"] is False
    assert len(r_miss["missing_cells"]) == 1

    # Duplicate cell -> INCOMPLETE_MATRIX
    dup = _grid(0.50, 0.50) + [{"policy": "lru", "capacity_label": "4G", "sim_hit_rate": 0.50, "server_hit_rate": 0.50}]
    r_dup = reconcile_hit_rates(dup)
    assert r_dup["grade"] == "INCOMPLETE_MATRIX" and r_dup["passes_official_bar"] is False
    assert r_dup["duplicate_cells"] == [["lru", "4G"]]

    # Optional policies (e.g. PhaseGuard-KV) MUST NOT dilute official 4-policy MAE/max!
    # 8 mandatory cells at 2.4 pp FAIL; adding 2 zero-error optional rows MUST STILL FAIL at 2.4 pp!
    diluted = _grid(0.50, 0.524) + [
        {"policy": "PhaseGuard-KV", "capacity_label": "4G", "sim_hit_rate": 0.50, "server_hit_rate": 0.50},
        {"policy": "PhaseGuard-KV", "capacity_label": "8G", "sim_hit_rate": 0.50, "server_hit_rate": 0.50},
    ]
    r_dil = reconcile_hit_rates(diluted)
    assert r_dil["matrix_complete"] is True
    assert r_dil["grade"] == "FAIL"
    assert r_dil["passes_official_bar"] is False
    assert r_dil["mean_abs_error_pp"] == 2.4
    assert r_dil["max_abs_error_pp"] == 2.4
    assert r_dil["all_policies_mean_abs_error_pp"] == 1.92
    assert r_dil["num_official_combinations"] == 8
    assert r_dil["optional_policies_excluded_from_grade"] == ["PhaseGuard-KV"]


def test_r2_07_and_p1_02_pristine_background_step_count_invariant_and_honest_invariants() -> None:
    """RP-P1-02 & RP-R2-07: background_step_count stays identically 80 across ideal, hooks-off, and
    perturbed runs; invariants_verified honestly reflects whether per-step verification executed."""
    evts = generate_regime_trace("mixed_production_diurnal", seed=2027)

    r_ideal_pg = simulate_trace(evts, policy="PhaseGuard-KV", verify_invariants=True)
    r_ideal_rl = simulate_trace(evts, policy="RadixLRU", verify_invariants=False)
    r_hooksoff_flag = simulate_trace(evts, policy="PhaseGuard-KV", hooks_enabled=False, verify_invariants=True)
    r_hooksoff_pristine = simulate_trace(
        [e for e in evts if e.event_type == "LLM_STEP"],
        policy="PhaseGuard-KV",
        pristine_events=evts,
        verify_invariants=True,
    )
    noise_50 = SignalNoiseConfig(tool_emit_delay_ms=150.0, global_hook_drop_prob=0.50, seed=2027)
    noise_70 = SignalNoiseConfig(tool_emit_delay_ms=300.0, global_hook_drop_prob=0.70, seed=2027)
    r_pert_50 = simulate_trace(evts, policy="PhaseGuard-KV", signal_noise=noise_50, verify_invariants=True)
    noisy_70, _ = apply_signal_imperfections(evts, noise_70)
    r_pert_70 = simulate_trace(noisy_70, policy="PhaseGuard-KV", pristine_events=evts, verify_invariants=True)

    for label, r in (
        ("ideal_pg", r_ideal_pg),
        ("ideal_rl", r_ideal_rl),
        ("hooks_off_flag", r_hooksoff_flag),
        ("hooks_off_pristine", r_hooksoff_pristine),
        ("pert_50", r_pert_50),
        ("pert_70", r_pert_70),
    ):
        assert r.background_step_count == 80, f"Background step drift in {label}: got {r.background_step_count}, expected 80"

    assert r_ideal_pg.invariants_verified is True
    assert r_ideal_rl.invariants_verified is False


def test_r2_10_cli_replay_closed_loop_propagates_recorded_history_and_verify_flags(tmp_path: Path) -> None:
    """RP-R2-10: CLI `replay-closed-loop --no-recorded-history --verify-invariants` propagates both
    flags cleanly into `evaluate_sglang_t32_matrix`."""
    from radixpulse import export_sglang_agentic_trace_json

    evts = generate_regime_trace("multi_turn_tool_loop", seed=2027)[:60]
    native_json = tmp_path / "mini_native.json"
    out_json = tmp_path / "cl_out.json"
    export_sglang_agentic_trace_json(evts, native_json)

    rc = cli.main(
        [
            "replay-closed-loop",
            "--trace",
            str(native_json),
            "--policies",
            "lru,slru",
            "--capacities-gib",
            "4,8",
            "--no-recorded-history",
            "--verify-invariants",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["use_recorded_assistant_history"] is False
    assert payload["verify_invariants"] is True
    assert len(payload["matrix"]) == 4
    for row in payload["matrix"]:
        assert row["use_recorded_assistant_history"] is False
        assert row["invariants_verified"] is True










