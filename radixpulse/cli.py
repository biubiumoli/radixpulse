"""Command-line interface for RadixPulse (`python3 -m radixpulse.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .adapters import detect_and_load_trace, export_mooncake_jsonl
from .benchmark import run_benchmark_suite
from .policies import ALL_SUPPORTED_POLICY_NAMES, POLICY_NAMES, SGLANG_T32_POLICIES
from .schema import GIB, HardwareConfig, load_trace_jsonl, validate_float
from .sglang_trace import (
    ClosedLoopReplayer,
    OfflineSimulatorBackend,
    evaluate_sglang_t32_matrix,
    export_sglang_agentic_trace_json,
    export_sglang_agentic_trace_jsonl,
    load_sglang_agentic_trace,
)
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
    p_replay = sub.add_parser(
        "replay",
        help="Replay a RadixPulse, SGLang agentic-trace, Mooncake FAST'25, or BurstGPT/vLLM trace.",
    )
    p_replay.add_argument("--trace", type=str, required=True, help="Path to input .jsonl or .csv trace file.")
    p_replay.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "radixpulse", "sglang-agentic", "mooncake", "burstgpt"],
        help="Input trace schema format (auto-detected by default).",
    )
    p_replay.add_argument(
        "--policy",
        type=str,
        default="PhaseGuard-KV",
        choices=list(ALL_SUPPORTED_POLICY_NAMES),
        help="Eviction/orchestration policy name (incl. SGLang T3.2 lru/slru/tlru/priority).",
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

    # export-mooncake
    p_mc = sub.add_parser(
        "export-mooncake",
        help="Export a RadixPulse trace into Mooncake FAST'25 / SGLang bench_serving JSONL.",
    )
    p_mc.add_argument("--trace", type=str, required=True, help="Path to input RadixPulse .jsonl trace.")
    p_mc.add_argument("--output", type=str, required=True, help="Path to output Mooncake-format .jsonl file.")
    p_mc.add_argument("--chunk-tokens", type=int, default=512, help="Tokens per Mooncake hash_id chunk (default 512).")

    # export-sglang-trace
    p_sg = sub.add_parser(
        "export-sglang-trace",
        help="Export a RadixPulse trace into native upstream SGLang agentic-trace JSON (.json) or JSONL (.jsonl).",
    )
    p_sg.add_argument("--trace", type=str, required=True, help="Path to input RadixPulse .jsonl trace.")
    p_sg.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output SGLang agentic-trace .json (native) or .jsonl file.",
    )
    p_sg.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "json", "jsonl"],
        help="Output format: auto (infer from suffix; .json -> native SGLang AgenticTraceDataset), json, or jsonl.",
    )
    p_sg.add_argument("--page-size", type=int, default=16, help="Page size in tokens (default 16).")

    # replay-closed-loop
    p_cl = sub.add_parser(
        "replay-closed-loop",
        help="Run pure-CPU ClosedLoopReplayer on a SGLang agentic-trace (.json/.jsonl) or AgentX Weka trace across T3.2 policies.",
    )
    p_cl.add_argument("--trace", type=str, required=True, help="Path to SGLang agentic-trace (.json/.jsonl) or AgentX Weka trace.")
    p_cl.add_argument(
        "--policies",
        type=str,
        default="lru,slru,tlru,priority,PhaseGuard-KV",
        help="Comma-separated eviction policies (default: lru,slru,tlru,priority,PhaseGuard-KV).",
    )
    p_cl.add_argument(
        "--capacities-gib",
        type=str,
        default="4,8,16",
        help="Comma-separated L1 capacities in GiB (default: 4,8,16).",
    )
    p_cl.add_argument(
        "--recorded-history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use recorded assistant replies for deterministic prefix-history replay (default True).",
    )
    p_cl.add_argument(
        "--verify-invariants",
        action="store_true",
        help="Verify cache invariants at every closed-loop event step.",
    )
    p_cl.add_argument("--output-json", type=str, default=None, help="Optional file path to write JSON matrix output.")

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
        imp_rows = summary.get("imperfect_signal_ablation", [])
        if imp_rows:
            print("Imperfect lifecycle-signal robustness ablation (PhaseGuard-KV):")
            for row in imp_rows:
                print(
                    f"  {row['scenario']:28s} | P95={row['ttft_p95_ms']:7.2f}ms "
                    f"(ideal={row['ideal_ttft_p95_ms']:6.2f}ms, RadixLRU={row['radix_lru_ttft_p95_ms']:7.2f}ms, "
                    f"retention={row['p95_gain_retention_pct']:6.2f}%)"
                )
        return 0

    if args.command == "replay":
        events = detect_and_load_trace(args.trace, fmt=args.format)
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

    if args.command == "export-mooncake":
        events = load_trace_jsonl(args.trace)
        out = export_mooncake_jsonl(events, args.output, chunk_tokens=args.chunk_tokens)
        print(f"Exported Mooncake FAST'25 / SGLang trace -> {out}")
        return 0

    if args.command == "export-sglang-trace":
        events = load_trace_jsonl(args.trace)
        out_p = Path(args.output)
        fmt = args.format
        if fmt == "auto":
            fmt = "json" if out_p.suffix.lower() == ".json" else "jsonl"
        if fmt == "json":
            out = export_sglang_agentic_trace_json(events, out_p, page_size=args.page_size)
            print(f"Exported native upstream SGLang agentic-trace JSON -> {out}")
        else:
            out = export_sglang_agentic_trace_jsonl(events, out_p, page_size=args.page_size)
            print(f"Exported SGLang agentic-trace JSONL -> {out}")
        return 0

    if args.command == "replay-closed-loop":
        sessions = load_sglang_agentic_trace(args.trace)
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
        caps = [validate_float("capacity_gib", float(c.strip()), strict_positive=True) for c in args.capacities_gib.split(",") if c.strip()]
        use_rec = bool(args.recorded_history)
        verify_inv = bool(args.verify_invariants)
        if len(caps) == 1 and len(policies) == 1:
            cfg = HardwareConfig(l1_hbm_capacity_bytes=int(round(caps[0] * GIB)), l2_dram_capacity_bytes=0, l3_ssd_capacity_bytes=0)
            backend = OfflineSimulatorBackend(
                policy=policies[0],
                config=cfg,
                l1_only_sglang_mode=True,
                emit_tool_hooks=(policies[0] in ("PhaseGuard-KV", "tlru", "TLRU", "priority", "Priority")),
                verify_invariants=verify_inv,
            )
            res = ClosedLoopReplayer(backend, use_recorded_assistant_history=use_rec).replay(sessions)
            payload: dict[str, object] = res.summary_dict()
        else:
            matrix = evaluate_sglang_t32_matrix(
                sessions,
                capacities_gib=caps,
                policies=policies,
                l1_only_sglang_mode=True,
                use_recorded_assistant_history=use_rec,
                verify_invariants=verify_inv,
            )
            payload = {
                "trace": str(args.trace),
                "use_recorded_assistant_history": use_rec,
                "verify_invariants": verify_inv,
                "policies": policies,
                "capacities_gib": caps,
                "matrix": matrix,
            }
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
