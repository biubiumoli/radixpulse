"""Reproducible benchmark harness: 30-run ablation, 24-run L1 sweep, 6-run sanity suite, and Web UI snapshots."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .policies import POLICY_NAMES
from .schema import (
    GIB,
    PATHOLOGICAL_REGIME,
    PRODUCTION_REGIMES,
    HardwareConfig,
    TraceEvent,
)
from .simulator import SimulationResult, TimelineFrame, simulate_trace
from .traces import generate_all_traces

REPLAY_POLICIES: tuple[str, ...] = ("LRU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV")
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
    "l3_read_amplification",
    "prefetch_gib",
    "wasted_prefetch_gib",
    "prefetch_waste_rate",
    "shed_gib",
    "peak_l1_used_bytes",
    "peak_l2_used_bytes",
    "peak_l3_used_bytes",
    "peak_l1_pinned_bytes",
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


def _render_markdown_tables(
    ablation_rows: Sequence[dict[str, Any]],
    sweep_rows: Sequence[dict[str, Any]],
    sanity_rows: Sequence[dict[str, Any]],
    config: HardwareConfig,
    seed: int,
) -> str:
    lines: list[str] = [
        "# RadixPulse Benchmark Results",
        "",
        f"Deterministic replay seed: `{seed}`. Default hardware profile: "
        f"`L1 = {config.l1_hbm_capacity_bytes // GIB} GiB` HBM, "
        f"`L2 = {config.l2_dram_capacity_bytes // GIB} GiB` DRAM (`{config.l2_pcie_bw_bytes_per_s / 1e9:.0f} GB/s` PCIe), "
        f"`L3 = {config.l3_ssd_capacity_bytes // GIB} GiB` NVMe (`{config.l3_nvme_bw_bytes_per_s / 1e9:.0f} GB/s`), "
        f"Qwen2.5-32B BF16 KV (`{config.kv_bytes_per_block // (1024**2)} MiB/block`, `{config.block_size_tokens}` tokens/block).",
        "",
        "## Primary 30-Run Ablation (5 Production Regimes x 6 Policies)",
        "",
        "| Regime | Policy | L1 Hit % | L2 Hit % | L3 Hit % | Recomp % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Read Amp | Shed (GiB) | Prefetch (GiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ablation_rows:
        lines.append(
            f"| `{r['regime']}` | `{r['policy']}` | {r['l1_hit_rate']*100:.2f}% | "
            f"{r['l2_hit_rate']*100:.2f}% | {r['l3_hit_rate']*100:.2f}% | {r['recompute_rate']*100:.2f}% | "
            f"{r['ttft_mean_ms']:.2f} | {r['ttft_p95_ms']:.2f} | {r['l3_read_gib']:.3f} | "
            f"{r['l3_read_amplification']:.3f} | {r['shed_gib']:.3f} | {r['prefetch_gib']:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## 24-Run L1 Capacity Sweep (`{SWEEP_REGIME}`, L1 = 4 / 8 / 16 / 32 GiB)",
            "",
            "| L1 (GiB) | Policy | L1 Hit % | L2 Hit % | L3 Hit % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Read Amp |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sweep_rows:
        lines.append(
            f"| {int(r['l1_gib'])} | `{r['policy']}` | {r['l1_hit_rate']*100:.2f}% | "
            f"{r['l2_hit_rate']*100:.2f}% | {r['l3_hit_rate']*100:.2f}% | "
            f"{r['ttft_mean_ms']:.2f} | {r['ttft_p95_ms']:.2f} | {r['l3_read_gib']:.3f} | "
            f"{r['l3_read_amplification']:.3f} |"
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
    replay_snapshots: dict[str, Any] = {
        "seed": seed,
        "hardware_config": cfg.to_dict(),
        "policies": list(REPLAY_POLICIES),
        "regimes": {},
    }

    for regime in PRODUCTION_REGIMES:
        events = traces[regime]
        sample_indices = _select_synchronized_sample_indices(events, max_frames=120)
        regime_timelines: dict[str, list[dict[str, Any]]] = {}
        regime_summaries: dict[str, dict[str, Any]] = {}

        for policy_name in POLICY_NAMES:
            want_timeline = policy_name in REPLAY_POLICIES
            res: SimulationResult = simulate_trace(
                events,
                policy=policy_name,
                config=cfg,
                verify_invariants=verify_invariants,
                record_timeline=want_timeline,
            )
            summary = res.summary_dict()
            ablation_rows.append(summary)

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
    for row in sanity_rows:
        if row["l1_hit_rate"] != 0.0 or row["total_prefix_hit_rate"] != 0.0:
            raise AssertionError(
                f"Pathological zero-sharing failed for {row['policy']}: "
                f"total_prefix_hit_rate={row['total_prefix_hit_rate']}"
            )
        if abs(row["ttft_p95_ms"] - base_p95) > 1e-6:
            raise AssertionError(
                f"Pathological zero-sharing TTFT P95 mismatch for {row['policy']}: "
                f"{row['ttft_p95_ms']} vs {base_p95}"
            )

    headline = _build_headline_comparisons(ablation_rows)

    summary_payload: dict[str, Any] = {
        "metadata": {
            "package": "radixpulse",
            "version": "1.0.0",
            "seed": seed,
            "total_runs": len(ablation_rows) + len(sweep_rows) + len(sanity_rows),
            "production_regimes": list(PRODUCTION_REGIMES),
            "policies": list(POLICY_NAMES),
            "sweep_regime": SWEEP_REGIME,
            "sweep_l1_gib": list(SWEEP_L1_GIB_VALUES),
            "pathological_regime": PATHOLOGICAL_REGIME,
        },
        "hardware_config": cfg.to_dict(),
        "headline_comparisons": headline,
        "ablation_30run": ablation_rows,
        "capacity_sweep_24run": sweep_rows,
        "zero_sharing_sanity_6run": sanity_rows,
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(ablation_rows, out_dir / "ablation_30run.csv")
    _write_csv(sweep_rows, out_dir / "capacity_sweep.csv")
    (out_dir / "BENCHMARK_TABLES.md").write_text(
        _render_markdown_tables(ablation_rows, sweep_rows, sanity_rows, cfg, seed),
        encoding="utf-8",
    )
    (out_dir / "replay_snapshots.json").write_text(
        json.dumps(replay_snapshots, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    return summary_payload
