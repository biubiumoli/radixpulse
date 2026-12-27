"""Reproducible benchmark harness: 30-run ablation, 24-run L1 sweep, 6-run sanity suite, and Web UI snapshots."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .adapters import export_mooncake_jsonl, load_mooncake_jsonl_with_metadata
from .policies import POLICY_NAMES, SGLANG_T32_POLICIES, PhaseGuardKVPolicy
from .schema import (
    GIB,
    MODEL_PROFILES,
    PATHOLOGICAL_REGIME,
    PRODUCTION_REGIMES,
    HardwareConfig,
    SignalNoiseConfig,
    TraceEvent,
    make_model_hardware_config,
)
from .sglang_trace import (
    evaluate_sglang_t32_matrix,
    export_sglang_agentic_trace_json,
    export_sglang_agentic_trace_jsonl,
    load_sglang_agentic_trace_with_metadata,
)
from .simulator import (
    KVCacheSimulator,
    SimulationResult,
    TimelineFrame,
    apply_signal_imperfections,
    simulate_trace,
)
from .traces import generate_all_traces, generate_regime_trace

REPLAY_POLICIES: tuple[str, ...] = ("FIFO", "LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV")
SWEEP_L1_GIB_VALUES: tuple[int, ...] = (4, 8, 16, 32)
SWEEP_REGIME: str = "mixed_production_diurnal"

CSV_FIELDS: tuple[str, ...] = (
    "regime",
    "policy",
    "l1_gib",
    "l2_gib",
    "l3_gib",
    "num_events",
    "num_llm_steps",
    "total_prompt_blocks",
    "l1_hit_rate",
    "l2_hit_rate",
    "l3_hit_rate",
    "total_prefix_hit_rate",
    "recompute_rate",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "l2_read_gib",
    "l2_write_gib",
    "l3_read_gib",
    "l3_write_gib",
    "l3_clean_relink_gib",
    "l3_read_amplification",
    "prefetch_gib",
    "wasted_prefetch_gib",
    "prefetch_waste_rate",
    "shed_gib",
    "peak_l1_used_bytes",
    "peak_l2_used_bytes",
    "peak_l3_used_bytes",
    "peak_l1_pinned_bytes",
    "non_pinned_l1_hit_rate",
    "background_step_count",
    "background_ttft_mean_ms",
    "background_ttft_p95_ms",
    "live_evictions",
    "demand_stall_attributed_to_prefetch_ms",
    "shed_reuse_recompute_gib",
)


def _select_synchronized_sample_indices(events: Sequence[TraceEvent], max_frames: int = 120) -> list[int]:
    """Select up to max_frames deterministic event indices covering key FSM events and LLM steps."""
    n = len(events)
    if n <= max_frames:
        return list(range(n))

    selected: set[int] = {0, n - 1}
    # Prioritize key causal control signals evenly across the timeline
    priority_indices = [
        idx
        for idx, evt in enumerate(events)
        if evt.event_type in ("BRANCH_PRUNED", "SUBAGENT_FANOUT", "PREFETCH_HINT", "TOOL_CALL_EMIT")
    ]
    llm_indices = [idx for idx, evt in enumerate(events) if evt.event_type == "LLM_STEP"]

    budget_priority = min(len(priority_indices), max_frames // 3)
    if budget_priority > 0:
        stride = max(1, len(priority_indices) / budget_priority)
        for i in range(budget_priority):
            selected.add(priority_indices[min(len(priority_indices) - 1, int(round(i * stride)))])

    remaining = max_frames - len(selected)
    if remaining > 0 and llm_indices:
        stride = max(1, len(llm_indices) / remaining)
        for i in range(remaining):
            selected.add(llm_indices[min(len(llm_indices) - 1, int(round(i * stride)))])

    # Fill any remaining slots uniformly across all events
    if len(selected) < max_frames:
        step = (n - 1) / float(max_frames - 1)
        for i in range(max_frames):
            if len(selected) >= max_frames:
                break
            selected.add(int(round(i * step)))

    ordered = sorted(selected)
    if len(ordered) > max_frames:
        # Keep first, last, and uniformly subsample interior
        interior = ordered[1:-1]
        keep = max_frames - 2
        stride = (len(interior) - 1) / float(max(1, keep - 1))
        ordered = [ordered[0]] + [interior[int(round(i * stride))] for i in range(keep)] + [ordered[-1]]
    return ordered


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in CSV_FIELDS})


def _pct_delta(new_val: float, base_val: float) -> float:
    if base_val == 0.0:
        return 0.0
    return ((new_val - base_val) / base_val) * 100.0


def _build_headline_comparisons(ablation_rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    for row in ablation_rows:
        by_regime.setdefault(row["regime"], {})[row["policy"]] = row

    comparisons: dict[str, dict[str, Any]] = {}
    for regime in PRODUCTION_REGIMES:
        rmap = by_regime[regime]
        pg = rmap["PhaseGuard-KV"]
        lru = rmap["LRU"]
        radix = rmap["RadixLRU"]
        s3 = rmap["S3FIFO-Prefix"]
        comparisons[regime] = {
            "phaseguard_ttft_p95_ms": pg["ttft_p95_ms"],
            "lru_ttft_p95_ms": lru["ttft_p95_ms"],
            "radix_lru_ttft_p95_ms": radix["ttft_p95_ms"],
            "s3fifo_ttft_p95_ms": s3["ttft_p95_ms"],
            "ttft_p95_reduction_vs_lru_pct": round(-_pct_delta(pg["ttft_p95_ms"], lru["ttft_p95_ms"]), 2),
            "ttft_p95_reduction_vs_radix_lru_pct": round(
                -_pct_delta(pg["ttft_p95_ms"], radix["ttft_p95_ms"]), 2
            ),
            "ttft_p95_reduction_vs_s3fifo_pct": round(-_pct_delta(pg["ttft_p95_ms"], s3["ttft_p95_ms"]), 2),
            "phaseguard_l1_hit_rate": pg["l1_hit_rate"],
            "radix_lru_l1_hit_rate": radix["l1_hit_rate"],
            "l1_hit_gain_vs_radix_lru_pp": round((pg["l1_hit_rate"] - radix["l1_hit_rate"]) * 100.0, 2),
            "phaseguard_l3_read_gib": pg["l3_read_gib"],
            "radix_lru_l3_read_gib": radix["l3_read_gib"],
            "l3_read_reduction_vs_radix_lru_pct": round(
                -_pct_delta(pg["l3_read_gib"], radix["l3_read_gib"]), 2
            ),
            "phaseguard_shed_gib": pg["shed_gib"],
            "phaseguard_prefetch_gib": pg["prefetch_gib"],
            "phaseguard_prefetch_waste_rate": pg["prefetch_waste_rate"],
        }
    return comparisons


IMPERFECT_CSV_FIELDS: tuple[str, ...] = (
    "scenario",
    "regime",
    "label",
    "policy",
    "tool_emit_delay_ms",
    "branch_pruned_drop_prob",
    "prefetch_hint_delay_ms",
    "prefetch_hint_drop_prob",
    "global_hook_drop_prob",
    "l1_hit_rate",
    "ttft_mean_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "ideal_ttft_p95_ms",
    "radix_lru_ttft_p95_ms",
    "p95_reduction_vs_radix_lru_pct",
    "p95_gain_retention_pct",
    "l3_read_gib",
    "l3_write_gib",
    "shed_gib",
    "prefetch_gib",
    "prefetch_waste_rate",
)


def _write_imperfect_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=IMPERFECT_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in IMPERFECT_CSV_FIELDS})


def _render_markdown_tables(
    ablation_rows: Sequence[dict[str, Any]],
    sweep_rows: Sequence[dict[str, Any]],
    sanity_rows: Sequence[dict[str, Any]],
    imperfect_rows: Sequence[dict[str, Any]],
    config: HardwareConfig,
    seed: int,
) -> str:
    lines: list[str] = [
        "# RadixPulse Benchmark Results",
        "",
        f"Deterministic replay seed: `{seed}`. Assumed baseline calibration hardware profile (uncalibrated to physical GPU hardware): "
        f"`L1 = {config.l1_hbm_capacity_bytes // GIB} GiB` HBM, "
        f"`L2 = {config.l2_dram_capacity_bytes // GIB} GiB` DRAM (`{config.l2_pcie_bw_bytes_per_s / 1e9:.0f} GB/s` full-duplex PCIe H2D/D2H), "
        f"`L3 = {config.l3_ssd_capacity_bytes // GIB} GiB` NVMe (`{config.l3_nvme_bw_bytes_per_s / 1e9:.0f} GB/s` shared R/W + 2-hop PCIe H2D reload; immutable `resident_in_l3` clean-block writeback skip), "
        f"Qwen2.5-32B BF16 KV (`{config.kv_bytes_per_block // (1024**2)} MiB/block`, `{config.block_size_tokens}` tokens/block).",
        "",
        "## Primary 30-Run Ablation (5 Production Regimes x 6 Policies, L1 = 8 GiB Capacity-Wall Slice)",
        "",
        "| Regime | Policy | L1 Hit % | L2 Hit % | L3 Hit % | Recomp % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Write (GiB) | Clean Relink (GiB) | Shed (GiB) | Prefetch (GiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ablation_rows:
        lines.append(
            f"| `{r['regime']}` | `{r['policy']}` | {r['l1_hit_rate']*100:.2f}% | "
            f"{r['l2_hit_rate']*100:.2f}% | {r['l3_hit_rate']*100:.2f}% | {r['recompute_rate']*100:.2f}% | "
            f"{r['ttft_mean_ms']:.2f} | {r['ttft_p95_ms']:.2f} | {r['l3_read_gib']:.3f} | "
            f"{r['l3_write_gib']:.3f} | {r['l3_clean_relink_gib']:.3f} | {r['shed_gib']:.3f} | {r['prefetch_gib']:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## 24-Run L1 Capacity Sweep (`{SWEEP_REGIME}`, L1 = 4 / 8 / 16 / 32 GiB Full Boundary Curve)",
            "",
            "| L1 (GiB) | Policy | L1 Hit % | L2 Hit % | L3 Hit % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Write (GiB) |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sweep_rows:
        lines.append(
            f"| {int(r['l1_gib'])} | `{r['policy']}` | {r['l1_hit_rate']*100:.2f}% | "
            f"{r['l2_hit_rate']*100:.2f}% | {r['l3_hit_rate']*100:.2f}% | "
            f"{r['ttft_mean_ms']:.2f} | {r['ttft_p95_ms']:.2f} | {r['l3_read_gib']:.3f} | "
            f"{r['l3_write_gib']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Imperfect / Delayed / Dropped Lifecycle Signal Robustness Ablation (`PhaseGuard-KV`)",
            "",
            "| Scenario | Regime | Signal Degradation | L1 Hit % | TTFT P95 (ms) | Ideal P95 (ms) | RadixLRU P95 (ms) | P95 vs RadixLRU | P95 Gain Retention | L3 Read (GiB) | Shed (GiB) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in imperfect_rows:
        lines.append(
            f"| `{r['scenario']}` | `{r['regime']}` | {r['label']} | {r['l1_hit_rate']*100:.2f}% | "
            f"{r['ttft_p95_ms']:.2f} | {r['ideal_ttft_p95_ms']:.2f} | {r['radix_lru_ttft_p95_ms']:.2f} | "
            f"-{r['p95_reduction_vs_radix_lru_pct']:.2f}% | {r['p95_gain_retention_pct']:.2f}% | "
            f"{r['l3_read_gib']:.3f} | {r['shed_gib']:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## 6-Run Pathological Zero-Sharing Counterexample (`{PATHOLOGICAL_REGIME}`)",
            "",
            "| Policy | L1 Hit % | Total Prefix Hit % | Recomp % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sanity_rows:
        lines.append(
            f"| `{r['policy']}` | {r['l1_hit_rate']*100:.2f}% | {r['total_prefix_hit_rate']*100:.2f}% | "
            f"{r['recompute_rate']*100:.2f}% | {r['ttft_mean_ms']:.2f} | {r['ttft_p95_ms']:.2f} | "
            f"{r['l3_read_gib']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _is_pareto_dominated(cand: dict[str, Any], others: Sequence[dict[str, Any]]) -> bool:
    """Check if cand is strictly dominated on (lower P95, lower wasted PF GiB, higher non-pinned L1 hit)."""
    for o in others:
        if o is cand:
            continue
        better_or_eq = (
            o["ttft_p95_ms"] <= cand["ttft_p95_ms"] + 1e-6
            and o["wasted_prefetch_gib"] <= cand["wasted_prefetch_gib"] + 1e-6
            and o["non_pinned_l1_hit_rate"] >= cand["non_pinned_l1_hit_rate"] - 1e-6
        )
        strictly_better = (
            o["ttft_p95_ms"] < cand["ttft_p95_ms"] - 1e-4
            or o["wasted_prefetch_gib"] < cand["wasted_prefetch_gib"] - 1e-4
            or o["non_pinned_l1_hit_rate"] > cand["non_pinned_l1_hit_rate"] + 1e-4
        )
        if better_or_eq and strictly_better:
            return True
    return False


def _run_cross_model_generalization(seed: int, *, verify_invariants: bool = False) -> list[dict[str, Any]]:
    """Evaluate zero-magic-constant PhaseGuard-KV v3 across 3 distinct model geometries & agent wait profiles."""
    specs: list[tuple[str, str, float, float, float | None, str]] = [
        ("qwen25_32b_bf16", "SWE_1.0x", 1.0, 6e9, None, "32B BF16 · Iso-Token Wall (8.00 GiB) · SWE 0.7-4.2s"),
        ("qwen25_32b_bf16", "FastSearch_0.2x", 0.2, 6e9, None, "32B BF16 · Fast Search Agent (0.14-0.84s wait)"),
        ("qwen25_32b_bf16", "SlowHuman_3.0x", 3.0, 6e9, None, "32B BF16 · Slow Human-in-the-Loop (2.1-12.6s wait)"),
        ("qwen25_7b_bf16", "SWE_1.0x", 1.0, 6e9, None, "7B BF16 · Iso-Token Wall (1.75 GiB) · 6 GB/s NVMe"),
        ("qwen25_7b_bf16", "SWE_1.0x_CloudSSD", 1.0, 1.5e9, None, "7B BF16 · Iso-Token Wall (1.75 GiB) · 1.5 GB/s Cloud SSD"),
        ("qwen25_7b_bf16", "SlowHuman_3.0x", 3.0, 1.5e9, None, "7B BF16 · Slow Human-in-the-Loop · 1.5 GB/s Cloud SSD"),
        ("qwen25_7b_bf16", "Fixed8GiB_NoWall", 1.0, 6e9, 8.0, "7B BF16 · Fixed 8.00 GiB L1 (Wall Vanishes: 9,362 blks)"),
        ("mla_light_kv_high_recompute", "SWE_1.0x", 1.0, 6e9, None, "MLA Light-KV 1.65x Recomp · Iso-Token Wall (2.11 GiB) · 6 GB/s"),
        ("mla_light_kv_high_recompute", "SWE_1.0x_CloudSSD", 1.0, 1.5e9, None, "MLA Light-KV 1.65x Recomp · Iso-Token Wall (2.11 GiB) · 1.5 GB/s"),
        ("mla_light_kv_high_recompute", "SlowHuman_3.0x", 3.0, 1.5e9, None, "MLA Light-KV 1.65x Recomp · Slow Human-in-the-Loop · 1.5 GB/s"),
    ]
    rows: list[dict[str, Any]] = []
    for prof, wait_tag, wait_scale, nvme_bw, fixed_l1_gib, desc in specs:
        mcfg = make_model_hardware_config(
            prof,
            l1_blocks=2048,
            l2_blocks=4096,
            l3_blocks=65536,
            l1_gib=fixed_l1_gib,
            l3_nvme_bw_bytes_per_s=nvme_bw,
        )
        evts = generate_regime_trace(SWEEP_REGIME, seed=seed, config=mcfg, tool_wait_scale=wait_scale)
        r_rl = simulate_trace(evts, policy="RadixLRU", config=mcfg, verify_invariants=verify_invariants)
        r_s3 = simulate_trace(evts, policy="S3FIFO-Prefix", config=mcfg, verify_invariants=verify_invariants)
        r_pg = simulate_trace(evts, policy="PhaseGuard-KV", config=mcfg, verify_invariants=verify_invariants)
        rows.append(
            {
                "model_profile": prof,
                "model_display": MODEL_PROFILES[prof]["display_name"],
                "agent_wait_profile": wait_tag,
                "description": desc,
                "kv_bytes_per_token": mcfg.kv_bytes_per_token,
                "l1_gib": round(mcfg.l1_hbm_capacity_bytes / GIB, 3),
                "l1_capacity_blocks": mcfg.l1_capacity_blocks,
                "l3_nvme_gb_s": round(nvme_bw / 1e9, 2),
                "radix_lru_p95_ms": round(r_rl.ttft_p95_ms, 3),
                "s3fifo_p95_ms": round(r_s3.ttft_p95_ms, 3),
                "phaseguard_p95_ms": round(r_pg.ttft_p95_ms, 3),
                "p95_reduction_vs_radix_pct": round(-_pct_delta(r_pg.ttft_p95_ms, r_rl.ttft_p95_ms), 2),
                "radix_lru_l3_read_gib": round(r_rl.l3_read_gib, 4),
                "phaseguard_l3_read_gib": round(r_pg.l3_read_gib, 4),
                "l3_read_reduction_pct": round(-_pct_delta(r_pg.l3_read_gib, r_rl.l3_read_gib), 2),
                "phaseguard_l1_hit_rate": round(r_pg.l1_hit_rate, 6),
                "phaseguard_non_pinned_l1_hit_rate": round(r_pg.non_pinned_l1_hit_rate, 6),
                "radix_lru_non_pinned_l1_hit_rate": round(r_rl.non_pinned_l1_hit_rate, 6),
                "phaseguard_background_ttft_p95_ms": round(r_pg.background_ttft_p95_ms, 3),
                "radix_lru_background_ttft_p95_ms": round(r_rl.background_ttft_p95_ms, 3),
                "phaseguard_prefetch_waste_rate": round(r_pg.prefetch_waste_rate, 6),
                "phaseguard_demand_stall_from_pf_ms": round(r_pg.demand_stall_attributed_to_prefetch_ms, 3),
                "invariants_verified": bool(r_rl.invariants_verified and r_s3.invariants_verified and r_pg.invariants_verified),
                "verified_invocations": sum(1 for r in (r_rl, r_s3, r_pg) if r.invariants_verified),
                "policy_diagnostics": r_pg.policy_diagnostics,
            }
        )
    return rows


def _run_pareto_grid_sensitivity(
    traces: dict[str, list[TraceEvent]],
    cfg: HardwareConfig,
    ablation_lookup: dict[tuple[str, str], dict[str, Any]],
    *,
    verify_invariants: bool = False,
) -> dict[str, Any]:
    """Offline static parameter grid (pin_ratio x prefetch_ratio x pin_mult) vs zero-tuning PhaseGuard-KV v3."""
    pin_ratios = (0.20, 0.50, 0.75)
    pf_ratios = (0.00, 0.15, 0.35)
    pin_mults = (0.9, 1.5, 2.2)
    target_regimes = ("mixed_production_diurnal", "multi_turn_tool_loop", "fanout_subagent_tree")
    out: dict[str, Any] = {
        "grid_axes": {"pin_ratios": list(pin_ratios), "prefetch_ratios": list(pf_ratios), "pin_mults": list(pin_mults)},
        "verified_runs": 0,
        "total_runs": 0,
        "regimes": {},
    }

    for regime in target_regimes:
        evts = traces[regime]
        grid_points: list[dict[str, Any]] = []
        for pr in pin_ratios:
            for pfr in pf_ratios:
                for pm in pin_mults:
                    pol = PhaseGuardKVPolicy(static_pin_ratio=pr, static_prefetch_ratio=pfr, static_pin_multiplier=pm)
                    res = simulate_trace(evts, policy=pol, config=cfg, verify_invariants=verify_invariants)
                    out["total_runs"] += 1
                    if res.invariants_verified:
                        out["verified_runs"] += 1
                    grid_points.append(
                        {
                            "pin_ratio": pr,
                            "prefetch_ratio": pfr,
                            "pin_mult": pm,
                            "ttft_p95_ms": round(res.ttft_p95_ms, 3),
                            "ttft_mean_ms": round(res.ttft_mean_ms, 3),
                            "wasted_prefetch_gib": round(res.wasted_prefetch_gib, 4),
                            "prefetch_gib": round(res.prefetch_gib, 4),
                            "non_pinned_l1_hit_rate": round(res.non_pinned_l1_hit_rate, 6),
                            "l3_read_gib": round(res.l3_read_gib, 4),
                            "demand_stall_from_pf_ms": round(res.demand_stall_attributed_to_prefetch_ms, 3),
                            "invariants_verified": res.invariants_verified,
                        }
                    )
        frontier = [pt for pt in grid_points if not _is_pareto_dominated(pt, grid_points)]
        best_grid_p95 = min(pt["ttft_p95_ms"] for pt in grid_points)
        pg_row = ablation_lookup[(regime, "PhaseGuard-KV")]
        adaptive_pt = {
            "ttft_p95_ms": round(pg_row["ttft_p95_ms"], 3),
            "ttft_mean_ms": round(pg_row["ttft_mean_ms"], 3),
            "wasted_prefetch_gib": round(pg_row["wasted_prefetch_gib"], 4),
            "prefetch_gib": round(pg_row["prefetch_gib"], 4),
            "non_pinned_l1_hit_rate": round(pg_row["non_pinned_l1_hit_rate"], 6),
            "l3_read_gib": round(pg_row["l3_read_gib"], 4),
            "demand_stall_from_pf_ms": round(pg_row["demand_stall_attributed_to_prefetch_ms"], 3),
        }
        on_or_beats_frontier = not _is_pareto_dominated(adaptive_pt, grid_points)
        out["regimes"][regime] = {
            "num_grid_points": len(grid_points),
            "num_pareto_frontier_points": len(frontier),
            "best_static_grid_p95_ms": best_grid_p95,
            "adaptive_v3": adaptive_pt,
            "adaptive_gap_to_best_grid_p95_ms": round(adaptive_pt["ttft_p95_ms"] - best_grid_p95, 3),
            "adaptive_non_dominated_vs_grid": on_or_beats_frontier,
            "frontier_points": sorted(frontier, key=lambda x: x["ttft_p95_ms"]),
        }
    return out


def _run_chunked_prefill_overlap_comparison(
    traces: dict[str, list[TraceEvent]],
    cfg: HardwareConfig,
    ablation_lookup: dict[tuple[str, str], dict[str, Any]],
    *,
    verify_invariants: bool = False,
) -> list[dict[str, Any]]:
    """Compare serial-barrier TTFT vs chunked prefill compute-transfer overlap across all 5 regimes."""
    ov_cfg = replace(cfg, chunked_prefill_overlap=True)
    rows: list[dict[str, Any]] = []
    for regime in PRODUCTION_REGIMES:
        evts = traces[regime]
        rl_ov = simulate_trace(evts, policy="RadixLRU", config=ov_cfg, verify_invariants=verify_invariants)
        pg_ov = simulate_trace(evts, policy="PhaseGuard-KV", config=ov_cfg, verify_invariants=verify_invariants)
        rl_ser = ablation_lookup[(regime, "RadixLRU")]
        pg_ser = ablation_lookup[(regime, "PhaseGuard-KV")]
        rows.append(
            {
                "regime": regime,
                "radix_lru_serial_p95_ms": round(rl_ser["ttft_p95_ms"], 3),
                "radix_lru_overlap_p95_ms": round(rl_ov.ttft_p95_ms, 3),
                "phaseguard_serial_p95_ms": round(pg_ser["ttft_p95_ms"], 3),
                "phaseguard_overlap_p95_ms": round(pg_ov.ttft_p95_ms, 3),
                "overlap_p95_reduction_pct": round(-_pct_delta(pg_ov.ttft_p95_ms, rl_ov.ttft_p95_ms), 2),
                "serial_p95_reduction_pct": round(-_pct_delta(pg_ser["ttft_p95_ms"], rl_ser["ttft_p95_ms"]), 2),
                "invariants_verified": bool(rl_ov.invariants_verified and pg_ov.invariants_verified),
                "verified_invocations": sum(1 for r in (rl_ov, pg_ov) if r.invariants_verified),
            }
        )
    return rows


def run_benchmark_suite(
    output_dir: str | Path = "results",
    *,
    seed: int = 2027,
    config: HardwareConfig | None = None,
    verify_invariants: bool = False,
) -> dict[str, Any]:
    """Execute the full 60-run RadixPulse benchmark suite and write all JSON/CSV/MD artifacts."""
    cfg = config if config is not None else HardwareConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traces = generate_all_traces(seed=seed, include_pathological=True)

    # 1. 30-run primary ablation (5 production regimes x 6 policies) + Web UI replay snapshots
    ablation_rows: list[dict[str, Any]] = []
    nvme_offered_table: list[dict[str, Any]] = []
    replay_snapshots: dict[str, Any] = {
        "seed": seed,
        "hardware_config": cfg.to_dict(),
        "policies": list(REPLAY_POLICIES),
        "regimes": {},
    }

    for regime in PRODUCTION_REGIMES:
        events = traces[regime]
        trace_dur_s = max(1e-6, (events[-1].timestamp_ms - events[0].timestamp_ms) / 1000.0) if len(events) >= 2 else 1.0
        sample_indices = _select_synchronized_sample_indices(events, max_frames=150)
        regime_timelines: dict[str, list[dict[str, Any]]] = {}
        regime_summaries: dict[str, dict[str, Any]] = {}

        for policy_name in POLICY_NAMES:
            want_timeline = policy_name in REPLAY_POLICIES
            sim = KVCacheSimulator(config=cfg, policy=policy_name)
            res: SimulationResult = sim.run(
                events,
                verify_invariants=verify_invariants,
                record_timeline=want_timeline,
            )
            summary = res.summary_dict()
            ablation_rows.append(summary)

            if policy_name in ("RadixLRU", "PhaseGuard-KV"):
                total_nvme_bytes = res.l3_read_bytes + res.l3_write_bytes
                rho_offered = total_nvme_bytes / (cfg.l3_nvme_bw_bytes_per_s * trace_dur_s)
                nvme_offered_table.append(
                    {
                        "regime": regime,
                        "policy": policy_name,
                        "trace_duration_s": round(trace_dur_s, 3),
                        "l3_read_gib": round(res.l3_read_gib, 3),
                        "l3_write_gib": round(res.l3_write_gib, 3),
                        "l3_clean_relink_gib": round(res.l3_clean_relink_gib, 3),
                        "l3_total_gb_decimal": round(total_nvme_bytes / 1e9, 3),
                        "nvme_offered_bw_ratio": round(rho_offered, 4),
                        "end_nvme_backlog_ms": round(max(0.0, sim.nvme_bus_free_ms - events[-1].timestamp_ms), 2),
                    }
                )

            if want_timeline:
                sampled_frames: list[TimelineFrame] = [res.timeline[i] for i in sample_indices]
                regime_timelines[policy_name] = [f.to_dict() for f in sampled_frames]
                regime_summaries[policy_name] = summary

        replay_snapshots["regimes"][regime] = {
            "total_events": len(events),
            "sampled_frame_count": len(sample_indices),
            "summaries": regime_summaries,
            "timelines": regime_timelines,
        }

    # 2. 24-run L1 capacity sweep (4, 8, 16, 32 GiB x 6 policies on mixed_production_diurnal)
    sweep_rows: list[dict[str, Any]] = []
    sweep_events = traces[SWEEP_REGIME]
    for l1_gib in SWEEP_L1_GIB_VALUES:
        sweep_cfg = replace(cfg, l1_hbm_capacity_bytes=l1_gib * GIB)
        for policy_name in POLICY_NAMES:
            res = simulate_trace(
                sweep_events,
                policy=policy_name,
                config=sweep_cfg,
                verify_invariants=verify_invariants,
                record_timeline=False,
            )
            sweep_rows.append(res.summary_dict())

    # 3. 6-run pathological zero-sharing counterexample
    sanity_rows: list[dict[str, Any]] = []
    zero_events = traces[PATHOLOGICAL_REGIME]
    for policy_name in POLICY_NAMES:
        res = simulate_trace(
            zero_events,
            policy=policy_name,
            config=cfg,
            verify_invariants=verify_invariants,
            record_timeline=False,
        )
        summary = res.summary_dict()
        sanity_rows.append(summary)

    # Fail-closed sanity assertions on zero_sharing_random
    base_p95 = sanity_rows[0]["ttft_p95_ms"]
    sanity_passed = True
    for row in sanity_rows:
        if row["l1_hit_rate"] != 0.0 or row["total_prefix_hit_rate"] != 0.0:
            sanity_passed = False
            raise AssertionError(
                f"Pathological zero-sharing failed for {row['policy']}: "
                f"total_prefix_hit_rate={row['total_prefix_hit_rate']}"
            )
        if abs(row["ttft_p95_ms"] - base_p95) > 1e-6:
            sanity_passed = False
            raise AssertionError(
                f"Pathological zero-sharing TTFT P95 mismatch for {row['policy']}: "
                f"{row['ttft_p95_ms']} vs {base_p95}"
            )

    # 4. Mooncake FAST'25 / SGLang bench_serving open-format round-trip compatibility check
    mooncake_sample_path = out_dir / "mooncake_compat_sample.jsonl"
    export_mooncake_jsonl(traces[SWEEP_REGIME], mooncake_sample_path, chunk_tokens=512)
    mooncake_events, mooncake_adapter_meta = load_mooncake_jsonl_with_metadata(
        mooncake_sample_path, chunk_tokens=512, regime="mooncake_open_compat"
    )
    mooncake_compat_rows: list[dict[str, Any]] = []
    for policy_name in ("FIFO", "LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"):
        mres = simulate_trace(
            mooncake_events,
            policy=policy_name,
            config=cfg,
            verify_invariants=verify_invariants,
            record_timeline=False,
        )
        mooncake_compat_rows.append(mres.summary_dict())

    # 5. Controlled paired hooks-off ablation on exact same mixed_production_diurnal LLM_STEP trace
    # Preserve pristine ground-truth session classes so background_step_count remains identical (80).
    hooks_off_events = [e for e in traces[SWEEP_REGIME] if e.event_type == "LLM_STEP"]
    paired_hooks_off_rows: list[dict[str, Any]] = []
    for policy_name in ("RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV"):
        hres = simulate_trace(
            hooks_off_events,
            policy=policy_name,
            config=cfg,
            verify_invariants=verify_invariants,
            record_timeline=False,
            pristine_events=traces[SWEEP_REGIME],
        )
        hsum = hres.summary_dict()
        hsum["hooks_enabled"] = False
        paired_hooks_off_rows.append(hsum)

    # 6. Imperfect / Delayed / Dropped Lifecycle Signal Robustness Ablation
    ablation_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (row["regime"], row["policy"]): row for row in ablation_rows
    }
    imperfect_specs: list[tuple[str, str, str, SignalNoiseConfig]] = [
        (
            "tool_emit_delay_150ms",
            SWEEP_REGIME,
            "TOOL_CALL_EMIT +150ms delay",
            SignalNoiseConfig(tool_emit_delay_ms=150.0, seed=seed),
        ),
        (
            "tool_emit_delay_300ms",
            SWEEP_REGIME,
            "TOOL_CALL_EMIT +300ms delay",
            SignalNoiseConfig(tool_emit_delay_ms=300.0, seed=seed),
        ),
        (
            "branch_pruned_drop_20pct",
            SWEEP_REGIME,
            "BRANCH_PRUNED 20% drop",
            SignalNoiseConfig(branch_pruned_drop_prob=0.20, seed=seed),
        ),
        (
            "prefetch_delay_25ms",
            SWEEP_REGIME,
            "PREFETCH_HINT +25ms delay",
            SignalNoiseConfig(prefetch_hint_delay_ms=25.0, seed=seed),
        ),
        (
            "prefetch_drop_20pct",
            SWEEP_REGIME,
            "PREFETCH_HINT 20% drop",
            SignalNoiseConfig(prefetch_hint_drop_prob=0.20, seed=seed),
        ),
        (
            "combined_degraded_20pct",
            SWEEP_REGIME,
            "Combined (+150ms tool / +25ms PF / 20% all-hook drop)",
            SignalNoiseConfig(
                tool_emit_delay_ms=150.0,
                prefetch_hint_delay_ms=25.0,
                global_hook_drop_prob=0.20,
                seed=seed,
            ),
        ),
        (
            "severe_hook_drop_50pct",
            SWEEP_REGIME,
            "Severe (+150ms tool / 50% all-hook drop)",
            SignalNoiseConfig(
                tool_emit_delay_ms=150.0,
                global_hook_drop_prob=0.50,
                seed=seed,
            ),
        ),
        (
            "extreme_hook_drop_70pct",
            SWEEP_REGIME,
            "Extreme (+300ms tool / 70% all-hook drop)",
            SignalNoiseConfig(
                tool_emit_delay_ms=300.0,
                global_hook_drop_prob=0.70,
                seed=seed,
            ),
        ),
        (
            "multi_turn_tool_emit_300ms",
            "multi_turn_tool_loop",
            "multi_turn TOOL_CALL_EMIT +300ms delay",
            SignalNoiseConfig(tool_emit_delay_ms=300.0, seed=seed),
        ),
        (
            "prune_branch_drop_20pct",
            "speculative_branch_prune",
            "prune BRANCH_PRUNED 20% drop",
            SignalNoiseConfig(branch_pruned_drop_prob=0.20, seed=seed),
        ),
    ]
    imperfect_signal_rows: list[dict[str, Any]] = []
    for scen_id, reg_name, label, noise_cfg in imperfect_specs:
        noisy_events, pert_stats = apply_signal_imperfections(traces[reg_name], noise_cfg)
        nres = simulate_trace(
            noisy_events,
            policy="PhaseGuard-KV",
            config=cfg,
            verify_invariants=verify_invariants,
            record_timeline=False,
            pristine_events=traces[reg_name],
        )
        nsum = nres.summary_dict()
        ideal_p95 = ablation_lookup[(reg_name, "PhaseGuard-KV")]["ttft_p95_ms"]
        radix_p95 = ablation_lookup[(reg_name, "RadixLRU")]["ttft_p95_ms"]
        ideal_gain = radix_p95 - ideal_p95
        deg_gain = radix_p95 - nsum["ttft_p95_ms"]
        retention = round((deg_gain / ideal_gain) * 100.0, 2) if ideal_gain > 1e-9 else 100.0
        nsum.update(
            {
                "scenario": scen_id,
                "label": label,
                "tool_emit_delay_ms": noise_cfg.tool_emit_delay_ms,
                "branch_pruned_drop_prob": noise_cfg.branch_pruned_drop_prob,
                "prefetch_hint_delay_ms": noise_cfg.prefetch_hint_delay_ms,
                "prefetch_hint_drop_prob": noise_cfg.prefetch_hint_drop_prob,
                "global_hook_drop_prob": noise_cfg.global_hook_drop_prob,
                "ideal_ttft_p95_ms": round(ideal_p95, 6),
                "radix_lru_ttft_p95_ms": round(radix_p95, 6),
                "p95_delta_vs_ideal_ms": round(nsum["ttft_p95_ms"] - ideal_p95, 6),
                "p95_reduction_vs_radix_lru_pct": round(-_pct_delta(nsum["ttft_p95_ms"], radix_p95), 2),
                "p95_gain_retention_pct": retention,
                "perturbation_stats": pert_stats,
            }
        )
        imperfect_signal_rows.append(nsum)

    headline = _build_headline_comparisons(ablation_rows)

    # 7. Cross-model & cross-agent generalization matrix (zero magic-constant changes)
    cross_model_rows = _run_cross_model_generalization(seed=seed, verify_invariants=verify_invariants)

    # 8. Offline Pareto grid sensitivity analysis vs zero-tuning PhaseGuard-KV v3
    pareto_sensitivity = _run_pareto_grid_sensitivity(
        traces, cfg, ablation_lookup, verify_invariants=verify_invariants
    )

    # 9. Chunked prefill compute-transfer overlap comparison
    overlap_rows = _run_chunked_prefill_overlap_comparison(
        traces, cfg, ablation_lookup, verify_invariants=verify_invariants
    )

    # 10. Honest cost & side-effects attribution summary (Solved X -> Caused Y, strictly stratified background class)
    cost_side_effects: list[dict[str, Any]] = []
    for regime in PRODUCTION_REGIMES:
        rl = ablation_lookup[(regime, "RadixLRU")]
        pg = ablation_lookup[(regime, "PhaseGuard-KV")]
        cost_side_effects.append(
            {
                "regime": regime,
                "background_step_count": rl["background_step_count"],
                "radix_lru_non_pinned_l1_hit_rate": rl["non_pinned_l1_hit_rate"],
                "phaseguard_non_pinned_l1_hit_rate": pg["non_pinned_l1_hit_rate"],
                "non_pinned_l1_delta_pp": round(
                    (pg["non_pinned_l1_hit_rate"] - rl["non_pinned_l1_hit_rate"]) * 100.0, 2
                ),
                "radix_lru_background_ttft_mean_ms": rl["background_ttft_mean_ms"],
                "phaseguard_background_ttft_mean_ms": pg["background_ttft_mean_ms"],
                "radix_lru_background_ttft_p95_ms": rl["background_ttft_p95_ms"],
                "phaseguard_background_ttft_p95_ms": pg["background_ttft_p95_ms"],
                "radix_lru_live_evictions": rl["live_evictions"],
                "phaseguard_live_evictions": pg["live_evictions"],
                "demand_stall_attributed_to_prefetch_ms": pg["demand_stall_attributed_to_prefetch_ms"],
                "prefetch_gib": pg["prefetch_gib"],
                "wasted_prefetch_gib": pg["wasted_prefetch_gib"],
                "prefetch_waste_rate": pg["prefetch_waste_rate"],
                "shed_reuse_recompute_gib": pg["shed_reuse_recompute_gib"],
                "policy_diagnostics": pg["policy_diagnostics"],
            }
        )

    # 11. SGLang Topic 3.2 Closed-Loop Pure-CPU 4-Policy x Capacity Matrix (lru, slru, tlru, priority + PhaseGuard-KV)
    sglang_native_json_path = out_dir / "sglang_agentic_trace_native.json"
    sglang_trace_sample_path = out_dir / "sglang_agentic_trace_sample.jsonl"
    export_sglang_agentic_trace_json(traces[SWEEP_REGIME], sglang_native_json_path, page_size=cfg.block_size_tokens)
    export_sglang_agentic_trace_jsonl(traces[SWEEP_REGIME], sglang_trace_sample_path, page_size=cfg.block_size_tokens)
    sglang_sessions, sglang_trace_meta = load_sglang_agentic_trace_with_metadata(
        sglang_native_json_path, page_size=cfg.block_size_tokens
    )
    sglang_t32_matrix = evaluate_sglang_t32_matrix(
        sglang_sessions,
        capacities_gib=(4.0, 8.0, 16.0),
        policies=SGLANG_T32_POLICIES + ("PhaseGuard-KV",),
        base_config=cfg,
        l1_only_sglang_mode=True,
        use_recorded_assistant_history=True,
        verify_invariants=verify_invariants,
    )

    # Compute exact dynamic invariant verification counts across ALL 214 simulation invocations
    core_rows_all = (
        ablation_rows
        + sweep_rows
        + sanity_rows
        + mooncake_compat_rows
        + paired_hooks_off_rows
        + imperfect_signal_rows
    )
    core_verified = sum(1 for r in core_rows_all if r.get("invariants_verified") is True)
    cross_model_verified = sum(int(r.get("verified_invocations", 0)) for r in cross_model_rows)
    cross_model_total = len(cross_model_rows) * 3
    pareto_verified = int(pareto_sensitivity.get("verified_runs", 0))
    pareto_total = int(pareto_sensitivity.get("total_runs", 0))
    overlap_verified = sum(int(r.get("verified_invocations", 0)) for r in overlap_rows)
    overlap_total = len(overlap_rows) * 2
    sglang_t32_verified = sum(1 for r in sglang_t32_matrix if r.get("invariants_verified") is True)
    sglang_t32_total = len(sglang_t32_matrix)

    total_invocations = (
        len(core_rows_all) + cross_model_total + pareto_total + overlap_total + sglang_t32_total
    )
    verified_invocations = (
        core_verified + cross_model_verified + pareto_verified + overlap_verified + sglang_t32_verified
    )

    summary_payload: dict[str, Any] = {
        "metadata": {
            "package": "radixpulse",
            "version": "4.2.0",
            "seed": seed,
            "total_runs": len(ablation_rows) + len(sweep_rows) + len(sanity_rows),
            "total_invocations": total_invocations,
            "verified_invocations": verified_invocations,
            "core_verified_runs": core_verified,
            "core_total_runs": len(core_rows_all),
            "sglang_t32_verified_runs": sglang_t32_verified,
            "sglang_t32_total_runs": sglang_t32_total,
            "production_regimes": list(PRODUCTION_REGIMES),
            "policies": list(POLICY_NAMES),
            "sglang_t32_policies": list(SGLANG_T32_POLICIES),
            "sweep_regime": SWEEP_REGIME,
            "sweep_l1_gib": list(SWEEP_L1_GIB_VALUES),
            "pathological_regime": PATHOLOGICAL_REGIME,
            "open_trace_formats": [
                "radixpulse_jsonl",
                "sglang_agentic_trace_native_json",
                "sglang_agentic_trace_jsonl",
                "mooncake_fast25_jsonl",
                "vllm_burstgpt_csv",
            ],
            "zero_sharing_sanity_passed": sanity_passed,
            "zero_sharing_p95_ms": round(base_p95, 6),
            "zero_sharing_num_requests": len(zero_events),
            "invariants_verified_all_runs": (verified_invocations == total_invocations),
            "hardware_calibration_status": "baseline_32b_analytical_plus_real_gpu_7b_calibration",
            "radix_lru_baseline_note": "Leaf-Priority Radix Attention approx.",
            "mooncake_compat_note": "Mooncake FAST'25 JSONL Schema Compatible (Self-Roundtrip Verified; Real Cluster Calibration Planned for Phase 2)",
            "mooncake_adapter_metadata": mooncake_adapter_meta.to_dict(),
            "sglang_agentic_trace_metadata": sglang_trace_meta.to_dict(),
            "sglang_agentic_trace_native_file": sglang_native_json_path.name,
        },
        "hardware_config": cfg.to_dict(),
        "headline_comparisons": headline,
        "nvme_offered_bandwidth_table": nvme_offered_table,
        "ablation_30run": ablation_rows,
        "capacity_sweep_24run": sweep_rows,
        "zero_sharing_sanity_6run": sanity_rows,
        "mooncake_open_compat_5run": mooncake_compat_rows,
        "paired_hooks_off_ablation": paired_hooks_off_rows,
        "imperfect_signal_ablation": imperfect_signal_rows,
        "cross_model_generalization": cross_model_rows,
        "pareto_grid_sensitivity": pareto_sensitivity,
        "chunked_prefill_overlap_comparison": overlap_rows,
        "cost_side_effects_summary": cost_side_effects,
        "sglang_t32_policy_matrix": sglang_t32_matrix,
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(ablation_rows, out_dir / "ablation_30run.csv")
    _write_csv(sweep_rows, out_dir / "capacity_sweep.csv")
    _write_imperfect_csv(imperfect_signal_rows, out_dir / "imperfect_signal_ablation.csv")
    (out_dir / "BENCHMARK_TABLES.md").write_text(
        _render_markdown_tables(ablation_rows, sweep_rows, sanity_rows, imperfect_signal_rows, cfg, seed),
        encoding="utf-8",
    )
    (out_dir / "replay_snapshots.json").write_text(
        json.dumps(replay_snapshots, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    return summary_payload
