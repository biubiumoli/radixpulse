"""Command-line interface for RadixPulse (`python3 -m radixpulse.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmark import run_benchmark_suite
from .policies import POLICY_NAMES
from .schema import GIB, HardwareConfig, load_trace_jsonl, validate_float
from .simulator import simulate_trace
from .traces import write_all_traces


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radixpulse",
        description="RadixPulse Agentic KV-Cache Trace Corpus, Replayer & 3-Tier Simulator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run the 60-run benchmark suite and export artifacts.")
    p_bench.add_argument("--output-dir", type=str, default="results", help="Output directory for results.")
    p_bench.add_argument("--seed", type=int, default=2027, help="Deterministic RNG seed.")
    p_bench.add_argument(
        "--verify-invariants",
        action="store_true",
        help="Verify byte conservation & exclusivity after every single event.",
    )

    # replay
    p_replay = sub.add_parser("replay", help="Replay a single JSONL trace under a chosen policy.")
    p_replay.add_argument("--trace", type=str, required=True, help="Path to input .jsonl trace file.")
    p_replay.add_argument(
        "--policy",
        type=str,
        default="PhaseGuard-KV",
        choices=list(POLICY_NAMES),
        help="Eviction/orchestration policy name.",
    )
    p_replay.add_argument("--l1-gib", type=float, default=8.0, help="L1 GPU HBM capacity in GiB.")
    p_replay.add_argument("--l2-gib", type=float, default=16.0, help="L2 Host DRAM capacity in GiB.")
    p_replay.add_argument("--l3-gib", type=float, default=256.0, help="L3 NVMe SSD capacity in GiB.")
    p_replay.add_argument(
        "--verify-invariants",
        action="store_true",
        help="Verify invariants at every event step.",
    )
    p_replay.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional file path to write JSON summary output.",
    )

    # generate-traces
    p_gen = sub.add_parser("generate-traces", help="Generate all 6 canonical JSONL trace files.")
    p_gen.add_argument("--output-dir", type=str, default="traces", help="Output directory for traces.")
    p_gen.add_argument("--seed", type=int, default=2027, help="Deterministic RNG seed.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        summary = run_benchmark_suite(
            output_dir=args.output_dir,
            seed=args.seed,
            verify_invariants=args.verify_invariants,
        )
        meta = summary["metadata"]
        print(
            f"RadixPulse benchmark complete: {meta['total_runs']} runs "
            f"(seed={meta['seed']}) -> {Path(args.output_dir)}"
        )
        for regime, comp in summary["headline_comparisons"].items():
            print(
                f"  {regime:26s} | P95 TTFT: "
                f"LRU={comp['lru_ttft_p95_ms']:6.2f}ms, "
                f"RadixLRU={comp['radix_lru_ttft_p95_ms']:6.2f}ms, "
                f"S3FIFO={comp['s3fifo_ttft_p95_ms']:6.2f}ms, "
                f"PhaseGuard={comp['phaseguard_ttft_p95_ms']:6.2f}ms "
                f"(P95 reduction {comp['ttft_p95_reduction_vs_radix_lru_pct']:+.1f}% vs RadixLRU) | "
                f"L3 Read: Radix={comp['radix_lru_l3_read_gib']:.2f}GiB -> PG={comp['phaseguard_l3_read_gib']:.2f}GiB"
            )
        return 0

    if args.command == "replay":
        events = load_trace_jsonl(args.trace)
        l1_gib = validate_float("l1_gib", args.l1_gib, strict_positive=True)
        l2_gib = validate_float("l2_gib", args.l2_gib, min_value=0.0)
        l3_gib = validate_float("l3_gib", args.l3_gib, min_value=0.0)
        cfg = HardwareConfig(
            l1_hbm_capacity_bytes=int(round(l1_gib * GIB)),
            l2_dram_capacity_bytes=int(round(l2_gib * GIB)),
            l3_ssd_capacity_bytes=int(round(l3_gib * GIB)),
        )
        res = simulate_trace(
            events,
            policy=args.policy,
            config=cfg,
            verify_invariants=args.verify_invariants,
        )
        payload = res.summary_dict()
        rendered = json.dumps(payload, indent=2)
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    if args.command == "generate-traces":
        written = write_all_traces(output_dir=args.output_dir, seed=args.seed)
        print(f"Generated {len(written)} trace files (seed={args.seed}) in {Path(args.output_dir)}:")
        for regime, path in written.items():
            print(f"  {regime}: {path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
