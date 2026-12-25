# RadixPulse v2.1

**Agentic Workload Trace Corpus, Open-Format Replayer, 3-Tier KV-Cache Simulator & Live 60fps Policy Race Console**

Built for **ModelScope AI Hackathon Tour 2027 — Direction 3 · Topic 3.2 (Inference Economics)** (`Apache-2.0`).

- **Live 60fps Dual-Engine Interactive Console**: [https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/)
- **Runtime Dependencies**: Pure Python 3.11+ standard library (`pytest` optional for running the 91-case verification suite; `playwright` optional for running the bundled frontend E2E and 4-viewport zero-jitter checks in `scripts/`).
- **Open-Format Trace Compatibility**: **Mooncake FAST'25 JSONL Schema Compatible (Self-Roundtrip Verified; Real Cluster Calibration Planned for Phase 2)** bidirectional import & export (`hash_ids` 512-token chunks with strictly request-unique unhashed tails) and import-only conservative non-fabricating **vLLM / BurstGPT CSV** ingestion (`shared_system_blocks=0`, `inherit_session_history=False` by default, `Session ID` parsing & truncation metadata in `radixpulse/adapters.py`).
- **Assumed Baseline Hardware Profile (Uncalibrated to Physical GPU Hardware)**: Qwen2.5-32B-Instruct BF16 KV geometry (`64` layers, `8` GQA KV heads, `128` head dim, `2 B` BF16 = `262,144 B/token` = `4,194,304 B / 16-token block`), L1 HBM swept across `4 / 8 / 16 / 32 GiB` (`8 GiB` capacity-wall reference slice), `L2 = 16 GiB` pinned DRAM (full-duplex PCIe Gen5 H2D/D2H at `32 GB/s` each, `0.35 ms` overhead), `L3 = 256 GiB` NVMe (shared R/W bus at `6 GB/s`, `1.80 ms` overhead; 2-hop L3 read via Host DRAM + PCIe H2D; immutable `resident_in_l3` clean-block writeback skip), `12,000 tok/s` prefill, `12.0 ms` base decode step. These constants are analytical calibration baselines rather than live physical-GPU measurements; physical SGLang/vLLM/Mooncake cluster calibration is scheduled for Phase 2 (2027-03).

## Quickstart (One-Command Reproduction)

```bash
# 1. Generate all 6 deterministic JSONL agentic traces (seed=2027)
python3 -m radixpulse.cli generate-traces --output-dir traces --seed 2027

# 2. Run the full 78-run benchmark (60 primary + 5 Mooncake schema + 3 paired hooks-off + 10 imperfect-signal)
python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

# 3. Replay a RadixPulse, Mooncake FAST'25 JSONL, or BurstGPT/vLLM CSV trace (auto-detected)
python3 -m radixpulse.cli replay --format mooncake --trace results/mooncake_compat_sample.jsonl --policy PhaseGuard-KV --verify-invariants

# 4. Export any RadixPulse trace to Mooncake FAST'25 JSONL schema
python3 -m radixpulse.cli export-mooncake --trace traces/mixed_production_diurnal.jsonl --output results/mooncake_compat_sample.jsonl --chunk-tokens 512

# 5. Run the full 91-case verification test suite
pytest -ra tests/test_radixpulse.py

# 6. Optional: run Playwright E2E + 4-viewport zero-jitter verification against local web/
python3 scripts/verify_layout_stability.py --web-dir web
python3 scripts/verify_web_e2e.py --web-dir web --fps-seconds 30
```

Or run `./reproduce.sh` to execute Steps 1–5 end-to-end.

## Core Architecture & Physical Invariants (v2.1)

1. **Canonical Chained Radix Prefix Addressing**: `prefix_key[i] = SHA256(prefix_key[i-1] || chunk_id[i])[:20]`. Identical token chunks following different prefixes never collide; longest contiguous prefix matching across `L1 U L2 U L3` stops at the first total cache miss and recomputes the remaining suffix.
2. **Immutable KV Content-Addressed L3 Residency (`resident_in_l3`)**: Because each KV block is uniquely identified by its chained SHA-256 `prefix_key`, a block already persisted on L3 (or reloaded from L3) retains a clean immutable SSD copy (tracked by a bounded physical residency ledger `<= l3_capacity_blocks`). Subsequent `L2 -> L3` re-evictions of a clean block update metadata only, skipping redundant `l3_write_bytes` accumulation and NVMe writeback bus queuing (`l3_clean_relink_bytes`).
3. **2-Hop L3 Read Path & Non-Overlapping Interval Bus Scheduling**: L3 hits traverse the realistic two-hop hardware path: Hop 1 reads from shared NVMe SSD into Host DRAM (`6 GB/s`, `1.80 ms` overhead), and Hop 2 transfers from Host DRAM over full-duplex PCIe Gen5 H2D into GPU HBM (`32 GB/s`, `0.35 ms` overhead). All three physical buses (`pcie_h2d`, `pcie_d2h`, `nvme`) use strict non-overlapping interval scheduling so dependent future transfers (such as Hop 2 of an L3 read or writeback of an in-flight decode block) never illegally overlap while avoiding phantom head-of-line blocking during idle windows. Every block carries a unified readiness barrier `ready_ms` (including incremental per-block `12.0 ms/tok` decode completion).
4. **Exclusive 3-Tier Byte Conservation & Zero-Oracle Causality**: Every event step verifies `0 <= tier.used_bytes == len(tier.blocks) * 4 MiB <= tier.capacity_bytes`, strict tier exclusivity, zero refcount leaks, bounded L3 residency ledger consistency, and parent-above-child Radix monotonicity. Full un-truncated trace mutation tests at `25%`, `50%`, and `75%` cutpoints via read-only `step_observer` prove bit-identical simulator state digests at `t <= t_cut`.

## Full L1 Capacity Boundary Curve (`4 / 8 / 16 / 32 GiB`, `mixed_production_diurnal`)

`PhaseGuard-KV`'s latency advantage is a **capacity-wall effect**, not an unconditional constant across all hardware sizes. On `mixed_production_diurnal` (`L2 = 16 GiB`, `L3 = 256 GiB`, `seed=2027`), large P95 reductions appear when L1 sits near or below the active working-set wall (`4–8 GiB`), and naturally converge as L1 becomes abundant (`16–32 GiB`):

| L1 Capacity | `RadixLRU` (Leaf-Priority Radix Attention approx.) P95 | `S3FIFO-Prefix` P95 | `PhaseGuard-KV` P95 | P95 vs `RadixLRU` | `RadixLRU` -> `PhaseGuard-KV` L1 Hit | `RadixLRU` -> `PhaseGuard-KV` L3 Read (GiB) | Regime Behavior |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **4 GiB** | 3460.88 ms | 4012.54 ms | **163.90 ms** | **-95.26%** | 30.70% -> 39.58% | 15.430 -> **2.395** (-84.48%) | Severe L1 wall; baseline NVMe thrashing |
| **8 GiB** | 2210.09 ms | 2718.53 ms | **150.01 ms** | **-93.21%** | 42.14% -> 54.44% | 10.184 -> **0.270** (-97.35%) | Working-set boundary wall (default slice) |
| **16 GiB** | 153.00 ms | 164.38 ms | **145.00 ms** | **-5.23%** | 55.92% -> 66.83% | 1.965 -> **0.270** (-86.28%) | L1 covers hot set; P95 converges, L3 read still drops |
| **32 GiB** | 145.00 ms | 145.00 ms | **145.00 ms** | **0.00%** | 66.94% -> 67.68% | 0.270 -> **0.000** (-100.00%) | Capacity abundant; all policies converge to cold-prefill floor |

## Verified 30-Run Ablation at L1 = 8 GiB Capacity-Wall Slice (`seed=2027`)

All metrics below match `results/benchmark_summary.json` and `results/BENCHMARK_TABLES.md` identically. Baseline `RadixLRU` models Leaf-Priority Radix Attention approx. (not full production SGLang HiCache heuristics).

| Regime | `RadixLRU` P95 (ms) | `S3FIFO-Prefix` P95 (ms) | `PhaseGuard-KV` P95 (ms) | P95 vs `RadixLRU` | `RadixLRU` L3 Rd / Wr (GiB) | `PhaseGuard-KV` L3 Rd / Wr (GiB) | Shed / Prefetch (GiB) | PF Waste % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 2362.69 | 2267.19 | **137.33** | **-94.19%** | 32.180 / 87.629 | **0.191** / 79.051 | 0.000 / 45.289 | 6.93% |
| `fanout_subagent_tree` | 3222.68 | 5306.40 | **155.74** | **-95.17%** | 6.625 / 79.512 | **0.000** / 77.332 | 0.000 / 16.887 | 20.19% |
| `rag_shared_corpus` | 308.15 | 303.73 | **303.73** | **-1.43%** *(mean -4.43%)* | 6.566 / 75.887 | **4.812** / 77.785 | 0.000 / 11.941 | 1.01% |
| `speculative_branch_prune` | 2346.91 | 3593.52 | **142.67** | **-93.92%** | 10.613 / 76.062 | **0.000** / 53.242 | 20.805 / 37.008 | 2.87% |
| `mixed_production_diurnal` | 2210.09 | 2718.53 | **150.01** | **-93.21%** | 10.184 / 57.008 | **0.270** / 43.531 | 9.312 / 25.199 | 7.91% |
| `zero_sharing_random` *(sanity)* | 242.67 | 242.67 | **242.67** | **0.00% (0% hit)** | 0.000 / 46.844 | 0.000 / 46.844 | 0.000 / 0.000 | 0.00% |

### Normalized Offered NVMe Bandwidth Demand ($\rho_{\text{offered}}$), Clean-Block Relink Savings & Backlog

Eliminating duplicate writebacks of immutable `resident_in_l3` blocks removes `3.652–23.602 GiB` of artificial clean rewrites under `RadixLRU` (`-21.8%` on `multi_turn_tool_loop`, `-11.1%` on `speculative_branch_prune`, `-9.2%` on `mixed_production_diurnal`), materially lowering baseline NVMe offered load ($\rho_{\text{offered}} = (B_{\text{L3,read}} + B_{\text{L3,write}}) / (6\times 10^9 \cdot T_{\text{trace}})$) and draining end-of-trace queues on 4 of 5 regimes (`results/benchmark_summary.json::nvme_offered_bandwidth_table`):

| Regime | Trace Duration (s) | `RadixLRU` L3 Rd / Wr / CleanSkip (GiB) | `RadixLRU` $\rho_{\text{offered}}$ / Backlog (ms) | `PhaseGuard-KV` L3 Rd / Wr / CleanSkip (GiB) | `PhaseGuard-KV` $\rho_{\text{offered}}$ / Backlog (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 38.87 | 32.180 / 87.629 / 23.602 | 0.5516 / 0.00 | 0.191 / 79.051 / 0.191 | 0.3648 / 0.00 |
| `fanout_subagent_tree` | 17.43 | 6.625 / 79.512 / 4.445 | 0.8842 / 2868.35 | 0.000 / 77.332 / 0.000 | 0.7938 / 1251.29 |
| `rag_shared_corpus` | 31.05 | 6.566 / 75.887 / 3.652 | 0.4752 / 0.00 | 4.812 / 77.785 / 0.000 | 0.4761 / 0.00 |
| `speculative_branch_prune` | 21.64 | 10.613 / 76.062 / 8.598 | 0.7167 / 0.00 | 0.000 / 53.242 / 0.000 | 0.4402 / 0.00 |
| `mixed_production_diurnal` | 37.26 | 10.184 / 57.008 / 5.750 | 0.3227 / 0.00 | 0.270 / 43.531 / 0.000 | 0.2104 / 0.00 |

On `fanout_subagent_tree`, `PhaseGuard-KV` eliminates foreground L3 reads (`0.000 GiB`, `155.74 ms` P95) while still ending the trace with `1251.29 ms` of background `L2 -> L3` writeback queue backlog (`\rho_{\text{offered}} = 0.7938`).

### Imperfect / Delayed / Dropped Lifecycle Signal Robustness Ablation (`imperfect_signal_ablation`)

Real orchestrator-to-engine integrations experience IPC/RPC delays, stale arrivals, and dropped lifecycle callbacks. To quantify sensitivity beyond idealized hook timing, we perturb lifecycle signals causally (`SignalNoiseConfig` + `apply_signal_imperfections`, discarding any delayed signal arriving at or after the next `LLM_STEP`/`SESSION_COMPLETE`) across 10 scenarios (`results/imperfect_signal_ablation.csv`):

| Scenario | Regime | Signal Degradation | L1 Hit % | Mean (ms) | TTFT P95 (ms) | TTFT P99 (ms) | P95 vs `RadixLRU` | P95 Gain Retention | L3 Rd / Wr (GiB) | Shed / PF (GiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_emit_delay_150ms` | `mixed_production_diurnal` | `TOOL_CALL_EMIT` `+150 ms` | 57.36% | 104.06 | 150.01 | 203.67 | -93.21% | 100.00% | 0.270 / 43.531 | 9.312 / 29.629 |
| `tool_emit_delay_300ms` | `mixed_production_diurnal` | `TOOL_CALL_EMIT` `+300 ms` | 58.50% | 103.73 | 150.01 | 203.67 | -93.21% | 100.00% | 0.270 / 43.531 | 9.312 / 31.059 |
| `branch_pruned_drop_20pct` | `mixed_production_diurnal` | `BRANCH_PRUNED` `20%` drop | 54.38% | 105.18 | 150.39 | 203.67 | -93.20% | 99.98% | 0.539 / 45.754 | 7.359 / 25.199 |
| `prefetch_delay_25ms` | `mixed_production_diurnal` | `PREFETCH_HINT` `+25 ms` (13 stale dropped) | 51.39% | 106.11 | 147.67 | 203.67 | -93.32% | 100.11% | 0.270 / 43.531 | 9.312 / 16.832 |
| `prefetch_drop_20pct` | `mixed_production_diurnal` | `PREFETCH_HINT` `20%` drop | 52.29% | 105.50 | 150.01 | 203.67 | -93.21% | 100.00% | 0.270 / 43.531 | 9.312 / 20.055 |
| `combined_degraded_20pct` | `mixed_production_diurnal` | `+150 ms` tool / `+25 ms` PF / `20%` all-hook drop | 52.81% | 112.32 | **153.67** | 350.96 | **-93.05%** | **99.82%** | 1.785 / 46.191 | 7.043 / 17.320 |
| `severe_hook_drop_50pct` | `mixed_production_diurnal` | `+150 ms` tool / `50%` all-hook drop | 51.49% | 125.46 | **180.39** | 876.09 | **-91.84%** | **98.53%** | 3.098 / 48.273 | 5.695 / 15.676 |
| `extreme_hook_drop_70pct` | `mixed_production_diurnal` | `+300 ms` tool / `70%` all-hook drop | 48.41% | 175.62 | **550.77** | 1672.43 | **-75.08%** | **80.55%** | 5.477 / 52.031 | 2.590 / 11.289 |
| `multi_turn_tool_emit_300ms` | `multi_turn_tool_loop` | `TOOL_CALL_EMIT` `+300 ms` | 52.38% | 103.06 | 137.33 | 140.00 | -94.19% | 100.00% | 0.191 / 79.051 | 0.000 / 61.137 |
| `prune_branch_drop_20pct` | `speculative_branch_prune` | `BRANCH_PRUNED` `20%` drop | 53.95% | 116.07 | 142.67 | 165.09 | -93.92% | 100.00% | 0.000 / 58.125 | 15.922 / 37.008 |

Key takeaways: (1) Under realistic `20%` combined IPC loss + `+150 ms` tool delay + `+25 ms` prefetch lag, `PhaseGuard-KV` retains **`99.82%`** of its ideal P95 reduction over `RadixLRU` (`153.67 ms` vs `2210.09 ms`), while honestly paying higher P99 (`203.67 -> 350.96 ms`) and L3 reads (`0.270 -> 1.785 GiB`). (2) Under late `TOOL_CALL_EMIT` (`+150/+300 ms`), L1 hit rises slightly (`54.44% -> 57.36%/58.50%`) because delayed soft-pinning temporarily frees L1 space for concurrent sessions and shifts waiting prefixes into L2 to be reloaded via `PREFETCH_HINT`, at the explicit cost of `+4.43/+5.86 GiB` extra PCIe H2D prefetch DMA (`25.20 -> 29.63/31.06 GiB` on `mixed`, `45.29 -> 61.14 GiB` on `multi_turn`); meanwhile `20%` missed `BRANCH_PRUNED` increases L3 writebacks (`43.53 -> 45.75 GiB` on `mixed`, `53.24 -> 58.13 GiB` on `prune`). (3) `prefetch_delay_25ms` reaches `100.11%` P95 retention (`147.67` vs `150.01 ms`) because filtering 13 stale hints cuts unconsumed prefetch waste from `7.91%` down to `2.53%` (at a minor Mean TTFT trade-off of `104.90 -> 106.11 ms`), indicating the default prefetch lead window is slightly aggressive. (4) Under extreme `50%–70%` all-hook loss, performance degrades smoothly (`180.39 ms` -> `550.77 ms` P95, `80.55%` gain retention) toward the `hooks-off` bound (`2718.53 ms`). Phase 2 (2027-03) will additionally incorporate `expected_tool_wait_ms` prior estimation bias into the signal-noise matrix alongside live GPU calibration.

### Paired `hooks-off` Controlled Ablation & Mooncake Schema Self-Roundtrip Check

- **Paired `hooks-off` controlled causal ablation (`mixed_production_diurnal`, exact same 286 `LLM_STEP` requests with lifecycle hooks stripped)**: Without lifecycle events, `PhaseGuard-KV` matches `S3FIFO-Prefix` identically (`42.93%` L1 hit, `2718.53 ms` P95, `388.03 ms` mean, `10.277 GiB` L3 read), compared to `RadixLRU` (`42.14%` L1 hit, `2210.09 ms` P95, `10.184 GiB` L3 read). Re-enabling lifecycle hooks on the exact same requests lowers `PhaseGuard-KV` P95 from `2718.53 ms` to **`150.01 ms` (`-94.48%`)**, lifts L1 hit by `+11.51 pp` (`42.93% -> 54.44%`), and cuts L3 reads by `-97.38%` (`10.277 -> 0.270 GiB`).
- **Mooncake FAST'25 JSONL Schema Compatible (Self-Roundtrip Verified; Real Cluster Calibration Planned for Phase 2)**: Exporting `mixed_production_diurnal` to 512-token Mooncake `hash_ids` chunks (`results/mooncake_compat_sample.jsonl`) coarsens prefix granularity (total recompute rises from `32.21%` to `38.26%`, independent of lifecycle hooks). On this hooks-off roundtrip trace, `PhaseGuard-KV` and `S3FIFO-Prefix` record `39.92%` L1 hit, `3160.38 ms` P95, `464.74 ms` mean, and `10.492 GiB` L3 read, versus `RadixLRU` (`39.43%` L1 hit, `3158.42 ms` P95, `463.82 ms` mean, `11.289 GiB` L3 read).

## Local Live 60fps Telemetry Console Preview

```bash
python3 -m http.server 8080 --directory web
# Open http://127.0.0.1:8080/
```

## Repository Layout

- `radixpulse/`: Pure stdlib Python 3 package (`schema.py`, `traces.py`, `adapters.py`, `policies.py`, `simulator.py`, `benchmark.py`, `cli.py`).
- `tests/test_radixpulse.py`: 91 parametrized unit, algebra, invariant, immutable-L3 zero-rewrite, 2-hop L3 read, interval-bus, incremental decode `ready_ms`, multi-cutpoint full-trace causal-mutation, imperfect-signal robustness, open-trace adapter, and CLI tests.
- `scripts/`: Standalone Playwright verification suite (`verify_web_e2e.py`, `verify_layout_stability.py`) and demo production scripts (`build_demo_video.py`, `synth_narration.py`).
- `results/`: Deterministic benchmark JSON, CSVs (`ablation_30run.csv`, `capacity_sweep.csv`, `imperfect_signal_ablation.csv`), Markdown tables, Mooncake FAST'25 schema sample JSONL, and Web UI 150-frame Radix-Tree replay snapshots.
- `web/`: Self-contained zero-dependency dark-field 60fps dual-engine Radix-Tree & L1/L2/L3 fluid race console.
- `SPEC.md`: Physical specification, hardware assumptions, and invariant definitions.
- `reproduce.sh`: One-command end-to-end reproduction script.
