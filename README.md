# RadixPulse v4.1

**Agentic Workload Trace Corpus, Analytical Adaptive 3-Tier KV-Cache Simulator, Live `vLLM` `PhaseGuardEvictor` Module (Proven on Real NVIDIA A100-40GB at 100% KV-Pool Saturation), & Judge-Narrative Interactive Physics Workbench**

Built for **ModelScope AI Hackathon Tour 2027 — Direction 3 · Topic 3.2 (Inference Economics)** (`Apache-2.0`).

- **Live 60fps Dual-Engine Race & Judge-Narrative Workbench (`v4.1`)**: [https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/) — features a dynamic 1-line **Causal Narrator Strip**, one-click **`▶ 10 秒看懂完整事故` (10s Guided Story)** 3-beat spotlight walkthrough, default **Tab 01 Real A100 + vLLM Proof & 3 Core Mechanisms Strip**, and calibrated **Tab 02 Interactive L3 Inversion Sandbox**.
- **Runtime Dependencies**: Pure Python 3.11+ standard library (`pytest` optional for the **116-case** verification suite — `115` fast unit/invariant/evictor tests + `1` slow end-to-end CLI benchmark; `playwright` optional for bundled 4-viewport zero-jitter & E2E checks in `scripts/`).
- **Real `vLLM 0.6.3.post1` `PhaseGuardEvictor` + Live NVIDIA A100-40GB 100% KV-Pool Eviction Proof**: Implemented `radixpulse/vllm_evictor.py` (pure-Python `evictor_v2.Evictor` with lazy-deletion min-heaps, bounded `max_protected_blocks` anti-deadlock escape valve, and pre-boot `make_evictor` hook; verified by 15 dedicated unit & local 3-stage victim-replay tests). On a real Vertex AI Spot **NVIDIA A100-SXM4-40GB** (`Qwen/Qwen2.5-7B-Instruct` BF16, `num_gpu_blocks_override=2048` = `1.750 GiB` token-equivalent KV wall, balanced 4-replicate `Stock -> PG -> Stock -> PG` isolated subprocesses, `$0.23` Spot cost), `Stock vLLM LRUEvictor` evicted **`1,200 / 1,200`** paused agent prefix blocks (`0.00%` GPU prefix hit, resume P50 `174.3 ms` / P95 `188.3 ms`), whereas live-injected **`PhaseGuardEvictor`** evicted **`0 / 1,200`** agent blocks (`22.66%` exact GPU prefix hit = `19,200 / 84,736` tokens), slashing real A100 Agent-resume TTFT by **`-76.78%` P50 (`40.5 ms`)** and **`-72.52%` P95 (`51.7 ms`)** with **zero penalty on background fillers (`-0.91% P50 / -2.68% P95`)** and **`+3.11%` net throughput** (`results/real_gpu_eviction.json`, `results/raw/real_gpu_eviction_v4_raw.json`).
- **Analytical Adaptive Framework (`PhaseGuard-KV`)**: Eliminates static capacity/duration magic constants (`MAX_PIN_RATIO=0.50`, `MAX_PIN_DURATION_MS=6000.0`, `PIN_PRIOR_MULTIPLIER=1.5`, `MAX_PREFETCH_L1_RATIO=0.25`, trunk heat cap `24`, retaining only standard online control hyperparameters such as step size, EWMA decay, and Laplace smoothing) in favor of unified marginal value density (`saved(b) = min(fetch, recompute)`), an online shadow-price $\lambda_{L1}$ multiplicative controller with dynamic free pin budget, per-tool-class online wait residual quantile $Q_\rho$, and a Three-Gate Prefetch controller (Value/Admission + H2D Backpressure + Physical Deadline). Refactored `radixpulse/policies.py` shrunk from `1,185` to **`1,002 LOC (-15.4%)`** while running at **`2,245.3 us/event`** on `mixed_production_diurnal` (`47%` faster than `RadixLRU` at `4,234.6 us/event`, measured with `verify_invariants=False` on single-thread Apple Silicon; enabling per-step invariant scans adds verification overhead).
- **Real NVIDIA A100-40GB Hardware Calibration & L3 Crossover**: Measured pinned PCIe H2D (`12.34 GB/s`) / D2H (`13.18 GB/s`), local `pd-ssd` (`0.331 GB/s` seq read, `0.328 ms` 4K p50), concurrent H2D DMA → BF16 decode interference (`+3.19%`), and live Run A/B/C replay (`results/real_gpu_calibration.json`, `results/REAL_GPU_VALIDATION.md`). Relative prefix-cache resume speedup matches live A100 vLLM to **`0.04 pp`** (`67.55%` live vs `67.51%` predicted), while absolute concurrent TTFT honestly exposes a `43.3–50.4%` Mean / `61.6–63.1%` P95 unmodeled GPU continuous-batching queueing gap and discovers a real-hardware **L3 latency inversion** on `0.331 GB/s` cloud `pd-ssd` (`3.8×` slower than 7B recompute; break-even `1.094 GB/s`, auto-bypass `-29.15% P95`).
- **Open-Format Trace Compatibility**: **Mooncake FAST'25 JSONL Schema Compatible (Self-Roundtrip Verified; Real Cluster Calibration Planned for Phase 2)** bidirectional import & export and import-only conservative non-fabricating **vLLM / BurstGPT CSV** ingestion (`shared_system_blocks=0`, `inherit_session_history=False` by default).

## Quickstart (One-Command Reproduction)

```bash
# 1. Generate all 6 deterministic JSONL agentic traces (seed=2027)
python3 -m radixpulse.cli generate-traces --output-dir traces --seed 2027

# 2. Run the full 199-invocation benchmark -> 174 JSON summary records
#    (78 core per-step verified + 30 cross-model [10 cells x 3 policies -> 10 rows] + 81 Pareto grid + 10 chunked-overlap [5 regimes x 2 policies -> 5 rows])
python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

# 3. Reproduce the real NVIDIA A100-40GB calibration report out of the box from packaged raw data
python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json

# 4. Replay a RadixPulse, Mooncake FAST'25 JSONL, or BurstGPT/vLLM CSV trace (auto-detected)
python3 -m radixpulse.cli replay --format mooncake --trace results/mooncake_compat_sample.jsonl --policy PhaseGuard-KV --verify-invariants

# 5. Run unit tests: fast unit/invariant/vLLM-evictor suite (115/115 tests, ~5 min) or full suite incl. end-to-end benchmark CLI (116/116 tests, ~11 min)
pytest -ra -m "not slow" tests/test_radixpulse.py
pytest -ra tests/test_radixpulse.py

# 6. Optional: run Playwright E2E + 4-viewport zero-jitter verification against local web/
python3 scripts/verify_layout_stability.py --web-dir web
python3 scripts/verify_web_e2e.py --web-dir web --fps-seconds 30
```

Or run `./reproduce.sh` to execute Steps 1–4 end-to-end.

## Core Architecture & Physical Invariants (v4.0)

1. **Canonical Chained Radix Prefix Addressing**: `prefix_key[i] = SHA256(prefix_key[i-1] || chunk_id[i])[:20]`. Longest contiguous prefix matching across `L1 U L2 U L3` stops at the first total miss and recomputes the suffix.
2. **Immutable KV Content-Addressed L3 Residency (`resident_in_l3`)**: Blocks already persisted on L3 skip redundant `l3_write_bytes` accumulation and NVMe writeback bus queuing (`l3_clean_relink_bytes`) on subsequent `L2 -> L3` demotions.
3. **2-Hop L3 Read Path, Interval Bus Scheduling & Optional Chunked Prefill Overlap**: L3 hits traverse `NVMe -> Host DRAM -> PCIe H2D -> GPU HBM` via strict non-overlapping `_BusChannel` interval scheduling with unified per-block `ready_ms` barriers and per-interval `source` tagging to measure exact `demand_stall_attributed_to_prefetch_ms`.
4. **Analytical Adaptive `PhaseGuard-KV v3` (No Static Capacity/Duration Magic Constants)**:
   - **Marginal Value Density & Compute-vs-Fetch Gate**: `saved(b) = min(fetch_cost(b), recompute_cost(b))`, `density(b) = P(resume) * saved(b) / (MiB * tau)`.
   - **Online Shadow Price $\lambda_{L1}$ & Dynamic Pin Budget**: Multiplicative dual update on step reloads paired with `pin_budget = L1_cap - decode_reserve - prefetch_reserve` (eliminating static `MAX_PIN_RATIO=0.50` in both policy and simulator invariant checks).
   - **Online Per-Tool Residual Quantile $Q_\rho$**: Per-tool-class online wait residuals replace hardcoded `6000 ms` / `1.5x` pin lifetimes.
   - **Three-Gate Prefetch Controller**: Gates async `L2 -> L1` DMA on (1) unbiased Laplace-smoothed waste-adjusted value admission, (2) H2D queue backpressure, and (3) physical transfer deadline (`now + overhead + bytes/bw + backlog <= resume_ts`).
   - **Live-Reader Trunk Density**: `live_children * saved(b) / bytes` decays naturally as subagents finish (removing hardcoded `24` cap and manual decrements).
   - **Pure Read-Only Getters & Deduplicated Policy Hierarchy**: Merged `FIFO`/`LRU` (`_FlatQueuePolicy`), unified `RadixLRU`/`S3FIFO-Prefix`, unified `_evict_from_queue` template, and moved pin expiry out of `get_pinned_l1_bytes()` into explicit `on_tick(now_ms)`.

## Full L1 Capacity Boundary Curve (`4 / 8 / 16 / 32 GiB`, `mixed_production_diurnal`)

`PhaseGuard-KV v3`'s latency advantage is a **capacity-wall effect**, not an unconditional constant across all hardware sizes (`Qwen2.5-32B BF16`, `L2 = 16 GiB`, `L3 = 256 GiB`, `seed=2027`):

| L1 Capacity | `RadixLRU` (Leaf-Priority Radix Attention approx.) P95 | `S3FIFO-Prefix` P95 | `PhaseGuard-KV v3` P95 | P95 vs `RadixLRU` | `RadixLRU` -> `PhaseGuard-KV` L1 Hit | `RadixLRU` -> `PhaseGuard-KV` L3 Read (GiB) | Regime Behavior |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **4 GiB** | 3460.88 ms | 4012.54 ms | **163.90 ms** | **-95.26%** | 30.70% -> 38.91% | 15.430 -> **2.395** (-84.48%) | Severe L1 wall; baseline NVMe thrashing |
| **8 GiB** | 2210.09 ms | 2718.53 ms | **150.01 ms** | **-93.21%** | 42.14% -> 54.70% | 10.184 -> **0.270** (-97.35%) | Working-set boundary wall (default slice) |
| **16 GiB** | 153.00 ms | 164.38 ms | **145.00 ms** | **-5.23%** | 55.92% -> 66.82% | 1.965 -> **0.270** (-86.28%) | L1 covers hot set; P95 converges, L3 read still drops |
| **32 GiB** | 145.00 ms | 145.00 ms | **145.00 ms** | **0.00%** | 66.94% -> 67.68% | 0.270 -> **0.000** (-100.00%) | Capacity abundant; all policies converge to cold-prefill floor |

## Verified 30-Run Ablation at L1 = 8 GiB Capacity-Wall Slice (`seed=2027`)

All metrics below match `results/benchmark_summary.json` and `results/BENCHMARK_TABLES.md` identically. Baseline `RadixLRU` models Leaf-Priority Radix Attention approx. (not full production SGLang HiCache heuristics).

| Regime | `RadixLRU` P95 (ms) | `S3FIFO-Prefix` P95 (ms) | `PhaseGuard-KV v3` P95 (ms) | P95 vs `RadixLRU` | `RadixLRU` L3 Rd / Wr (GiB) | `PhaseGuard-KV v3` L3 Rd / Wr (GiB) | Shed / Prefetch (GiB) | PF Waste % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 2362.69 | 2267.19 | **137.33** | **-94.19%** | 32.180 / 87.629 | **0.191** / 79.051 | 0.000 / 34.520 | 7.73% |
| `fanout_subagent_tree` | 3222.68 | 5306.40 | **156.67** | **-95.14%** | 6.625 / 79.512 | **0.000** / 77.332 | 0.000 / **1.586** | 46.55% *(0.74 GiB)* |
| `rag_shared_corpus` | 308.15 | 303.73 | **303.73** | **-1.43%** *(mean -4.44%)* | 6.566 / 75.887 | **4.812** / 77.785 | 0.000 / 11.980 | 1.01% |
| `speculative_branch_prune` | 2346.91 | 3593.52 | **142.67** | **-93.92%** | 10.613 / 76.062 | **0.000** / 53.242 | 20.805 / 35.250 | 2.05% |
| `mixed_production_diurnal` | 2210.09 | 2718.53 | **150.01** | **-93.21%** | 10.184 / 57.008 | **0.270** / 43.531 | 9.312 / 22.867 | 8.71% |
| `zero_sharing_random` *(sanity)* | 242.67 | 242.67 | **242.67** | **0.00% (0% hit)** | 0.000 / 46.844 | 0.000 / 46.844 | 0.000 / 0.000 | 0.00% |

Note on `fanout_subagent_tree`: percentage prefetch waste rose (`20.19% -> 46.55%`) solely because Gate 1 throttled total prefetch volume by `10.6x` (`16.887 -> 1.586 GiB`), while **absolute wasted PCIe traffic dropped `4.6x` (`3.41 -> 0.738 GiB`)** and `demand_stall_attributed_to_prefetch_ms` dropped to `0.00 ms`.

## Honest Cost Trade-Off Ledger (`Solved X -> Caused Y`), Pareto Frontier Gap & Overlap

| Regime | Non-Pinned L1 Hit (`RL -> PG`) | Live Evictions (`RL -> PG`) | Demand Stall from Prefetch (ms) | Wasted Prefetch (GiB / %) | Shed-Reuse Recompute (GiB) | Gap to Best of 27 Static Grid (ms) | Chunked Overlap P95 Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 7.49% -> 7.49% (`+0.00 pp`) | 27,427 -> 25,387 | 36.06 ms | 2.668 GiB (7.73%) | 0.000 | **+0.00 ms** (`137.33 vs 137.33`) | -94.07% |
| `fanout_subagent_tree` | 39.71% -> 43.45% (`+3.75 pp`) | 30,173 -> 28,432 | **0.00 ms** | 0.738 GiB (46.55%) | 0.000 | **+0.93 ms** (`156.67 vs 155.74`) | -95.30% |
| `rag_shared_corpus` | 35.98% -> 37.54% (`+1.56 pp`) | 9,834 -> 7,194 | 20.12 ms | 0.121 GiB (1.01%) | 0.000 | — | 0.00% |
| `speculative_branch_prune` | 44.48% -> 44.17% (`-0.31 pp`) | 26,945 -> 27,230 | 44.29 ms | 0.723 GiB (2.05%) | 0.000 | — | -93.90% |
| `mixed_production_diurnal` | 49.15% -> 50.70% (`+1.55 pp`) | 20,149 -> 20,187 | 53.51 ms | 1.992 GiB (8.71%) | 0.000 | **+3.35 ms** (`150.01 vs 146.67`) | -93.10% |

## Cross-Model & Cross-Agent Generalization Matrix (Zero Re-Tuning, 10 Cells)

The exact same `PhaseGuard-KV v3` policy (no static capacity/duration magic constants; retaining only standard online control hyperparameters) generalizes across 3 distinct model KV geometries (`Qwen2.5-32B BF16`, `Qwen2.5-7B BF16`, `MLA Light-KV High-Recompute`), 3 agent wait distributions (`FastSearch_0.2x`, `SWE_1.0x`, `SlowHuman_3.0x`), and local NVMe (`6 GB/s`) vs cloud SSD (`1.5 GB/s`):

| Model Geometry | Agent / Storage | L1 Wall | `RadixLRU` P95 | `PhaseGuard v3` P95 | P95 vs `RadixLRU` | L3 Read Δ | Non-Pinned L1 (`RL -> PG`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-32B BF16` (256 KiB/tok) | `SWE_1.0x` (6 GB/s) | 8.00 GiB | 2210.09 ms | **150.01 ms** | **-93.21%** | -97.35% | 49.15% -> 50.70% |
| `Qwen2.5-32B BF16` | `FastSearch_0.2x` (6 GB/s) | 8.00 GiB | 156.20 ms | **150.87 ms** | -3.42% | -68.92% | 47.11% -> 47.69% |
| `Qwen2.5-32B BF16` | `SlowHuman_3.0x` (6 GB/s) | 8.00 GiB | 968.75 ms | **146.39 ms** | **-84.89%** | -96.36% | 52.26% -> 53.90% |
| `Qwen2.5-7B BF16` (56 KiB/tok) | `SWE_1.0x` (6 GB/s) | 1.75 GiB | 69.11 ms | **68.04 ms** | -1.56% | -96.30% | 53.71% -> 53.78% |
| `Qwen2.5-7B BF16` | `SWE_1.0x_CloudSSD` (1.5 GB/s) | 1.75 GiB | 722.39 ms | **68.50 ms** | **-90.52%** | -96.56% | 51.97% -> 54.12% |
| `Qwen2.5-7B BF16` | `SlowHuman_3.0x` (1.5 GB/s) | 1.75 GiB | 325.67 ms | **68.23 ms** | **-79.05%** | -95.95% | 55.47% -> 55.16% |
| `Qwen2.5-7B BF16` | `Fixed8GiB_NoWall` (6 GB/s) | 8.00 GiB | 67.89 ms | **67.89 ms** | 0.00% | 0.00% | 58.61% -> 58.80% |
| `MLA Light-KV` (67.5 KiB/tok, 1.65x recomp) | `SWE_1.0x` (6 GB/s) | 2.11 GiB | 175.35 ms | 175.62 ms | +0.15% | -94.49% | 50.40% -> 51.07% |
| `MLA Light-KV` | `SWE_1.0x_CloudSSD` (1.5 GB/s) | 2.11 GiB | 2604.93 ms | **175.62 ms** | **-93.26%** | -94.83% | 48.34% -> 51.14% |
| `MLA Light-KV` | `SlowHuman_3.0x` (1.5 GB/s) | 2.11 GiB | 1229.58 ms | **174.59 ms** | **-85.80%** | -96.09% | 53.20% -> 54.52% |

## Real NVIDIA A100-40GB GPU Validation & First-Principles L3 Crossover (`results/REAL_GPU_VALIDATION.md`)

Executed on Vertex AI Spot `a2-highgpu-1g` (**NVIDIA A100-SXM4-40GB**, PyTorch `2.4.0+cu124`, `vLLM 0.6.3.post1`, `Qwen/Qwen2.5-7B-Instruct` BF16, `150 GB pd-ssd`):

1. **Measured Hardware Constants**: Pinned PCIe **H2D `12.34 GB/s`** (`0.0175 ms` intercept), **D2H `13.18 GB/s`** (`0.0110 ms`); uncached `pd-ssd` **`0.331 GB/s`** seq read (`0.374 GB/s` rand 4 MiB, `0.290 GB/s` write, `0.328 ms` 4K p50); concurrent H2D DMA → 7B BF16 decode interference **`+3.19%`** (`3.070 -> 3.168 ms`); isolated `vLLM` microprobes **`19,076.2 tok/s`** cold prefill, **`25.56 ms`** batch-1 ITL, **`0.36 ms`** in-process engine overhead.
2. **Live vLLM Multi-Turn Agent Replay vs Simulator (`Run A / B / C`)**:
   - **Relative Speedup Track (Prefix-Cache Physics Match)**: Live A100 vLLM agent-resume speedup (`Run C Prefix OFF` `304.29 ms` -> `Run A Prefix ON` `98.74 ms`) is **`67.55%`** vs simulator **`67.51%`** (**`0.04 pp` error**); all-request P95 relative speedup (`487.31 -> 288.23 / 277.54 ms`) is **`40.85–43.05%`** vs simulator **`43.13%`**.
   - **Absolute MAPE Disclosure & Run A == Run B Sim Equality**: Because `RadixPulse` models PCIe/NVMe bus queueing explicitly while treating GPU prefill compute as serial (without continuous-batching compute queueing under 9–10 concurrent requests), live absolute TTFT exceeds simulator single-request TTFT by `~1.8–1.9x` Mean (`43.3–50.4%` MAPE) and `~2.6–2.7x` P95 (`61.6–63.1%` MAPE). Simulated Run A (`2,475` blocks) and Run B (`21,424` blocks) yield identical values (`82.096 / 106.444 ms`, `43.3%` L1 hit) because the reconstructed 69-request active hot set (`~1,830` blocks) fits inside `2,475` blocks, so `RadixLRU` only evicts completed background scan blocks—matching live A100 peak KV usage (`38.0%`) where Run A and Run B P95 differed narrowly (`288.2` vs `277.5 ms`). *(Note: `35.33%` Run A / `30.71%` Run B GPU hit rates come from vLLM's periodic `metrics.py` log; per-request JSON omits hit rate, so the calibration table faithfully lists `N/A`. Raw A100 output is packaged at `results/raw/real_gpu_calibration_v4_raw.json` for out-of-the-box reproduction via `python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json`.)*
3. **First-Principles L3 Compute-vs-Fetch Crossover Discovery**: On real A100 + `0.331 GB/s` GCP `pd-ssd`, fetching one 7B block from L3 (`3.189 ms`) is **`3.8x` SLOWER** than recomputing 16 tokens on A100 (`0.839 ms`), whereas L2 PCIe (`0.092 ms`) is **`9.1x` FASTER** than recompute. Naive 3-tier offload to `pd-ssd` causes a `211x` latency inversion (`RadixLRU` `34,155.17 ms` -> `PhaseGuard` `10,661.42 ms`); honoring the analytical admission boundary `l3_bw > kv_bpt * prefill_tok_s` (`1.094 GB/s` for 7B on A100) bypasses slow L3 (`l3 = 0`), collapsing P95 to **`162.07 ms` (`RadixLRU`) vs `114.83 ms` (`PhaseGuard-KV v3`, `-29.15%`, recompute `38.74% -> 33.35%`)**.

## Imperfect Lifecycle Signal Robustness (`10N`), Paired `hooks-off` (`3P`) & Mooncake Self-Roundtrip

- **Imperfect Signals (`results/imperfect_signal_ablation.csv`, 10 runs)**: Under `20%` combined IPC loss + `+150 ms` tool delay + `+25 ms` prefetch delay, `PhaseGuard-KV v3` achieves **`150.48 ms` P95 (`99.98%` gain retention, P99 `268.87 ms`)**; under severe `50%` and `70%` all-hook drops, it degrades smoothly to `180.39 ms` (`98.53%`) and `550.77 ms` (`80.55%`).
- **Paired `hooks-off` (`3P`)**: Removing all lifecycle hooks makes `PhaseGuard-KV v3` match `S3FIFO-Prefix` bit-for-bit (`42.93%` L1 hit, `2718.53 ms` P95, `10.277 GiB` L3 read).
- **Mooncake FAST'25 Schema Self-Roundtrip (`5MC`)**: `PhaseGuard-KV v3` and `S3FIFO-Prefix` record `39.92%` L1 hit, `3160.38 ms` P95, `10.492 GiB` L3 read vs `RadixLRU` (`39.43%`, `3158.42 ms`, `11.289 GiB`).

## Repository Layout

- `radixpulse/`: Pure stdlib Python 3 package (`schema.py`, `traces.py`, `adapters.py`, `policies.py`, `simulator.py`, `benchmark.py`, `vllm_evictor.py`, `cli.py`).
- `tests/test_radixpulse.py`: **116** parametrized tests (`115` fast tests via `pytest -m "not slow"` + `1` full end-to-end benchmark CLI test), covering unit, algebra, analytical v3, cross-model, Pareto, immutable-L3, 2-hop, interval-bus, causal-mutation, imperfect-signal, adapter, and 15 dedicated `vLLM` `PhaseGuardEvictor` contract & 3-stage replay tests.
- `scripts/`: Real GPU runners & calibrator (`real_gpu_eviction_runner.py`, `real_gpu_calibration_runner.py`, `calibrate_real_gpu.py`), Playwright verification suite (`verify_web_e2e.py`, `verify_layout_stability.py`), and demo production scripts (`synth_narration.py`, `build_demo_video.py`).
- `results/`: Deterministic benchmark JSON/CSVs, `raw/real_gpu_eviction_v4_raw.json`, `real_gpu_eviction.json`, `raw/real_gpu_calibration_v4_raw.json`, `real_gpu_calibration.json`, `hardware_profile_real_gpu.json`, `REAL_GPU_VALIDATION.md`, Mooncake sample JSONL, and 150-frame Web UI replay snapshots.
- `web/`: Self-contained zero-dependency dark-field 60fps `v4.1` Judge-Narrative 4-Tab Workbench (`Hero Crisis Race + Live Causal Narrator + 10s Guided Walkthrough`, `Tab 01 Real A100 + vLLM Proof & Core Mechanisms`, `Tab 02 Interactive Physics Sandbox`, `Tab 03 Oscilloscope & Pareto`, `Tab 04 Full Ablation & Cost Ledger`).
- `SPEC.md` & `reproduce.sh`: Full physical specification and one-command reproduction script.

## Changelog (`v4.1.0`)

- **Hero Live Causal Narrator & One-Click 10s Guided Story (`web/`)**: Added a fixed-height (`0.0 px` jitter) live 1-line **Causal Narrator Strip** inside the dual-chamber viewport that dynamically explains Warmup -> Eviction Crisis -> Recovery directly from frame telemetry, plus a cancelable **`▶ 10 秒看懂完整事故` (`▶ 10s Guided Story`)** 3-beat spotlight walkthrough highlighting left NVMe stalls, right `λ_L1` soft-pin + async DMA prefetch, and center P95 delta with a 1-click bridge to Tab 01.
- **Judge-First 4-Tab Narrative Reorder & Core Mechanisms Bridge**: Promoted **Real A100 + vLLM Eviction Proof** to default **Tab 01** (`01 真机 A100 + vLLM 实证与核心机理`), added a concise 3-column **Core Mechanisms** strip (`vLLM` 6-method `evictor_v2` plugin, online shadow-price `λ_L1` dynamic pinning, `1.094 GB/s` first-principles slow-disk cutoff), surfaced the `0.04 pp` relative calibration KPI, and added a 1-click bridge to **Tab 02 Interactive Physics Sandbox** (retaining 100% of `v4.0.1` exact calibrated physics).
- **Mobile `375×812` & 5-Viewport Polish**: Auto-scrolled the active regime pill (`生产混合潮汐`) into view with edge scroll fade hints on mobile (`<= 760px`), and verified `0.0 px` drift, `0 px` overflow, `0` clipped elements, and `60.0 fps` across all 5 viewports (`1440×900`, `1280×720`, `1280×800`, `1024×768`, `375×812`). Core simulator/evictor Python code, 116-case test suite, raw A100 JSONs, and verified `v4.0.1` 1080p30 demo video remain 100% untouched.

## Changelog (`v4.0.1`)

- Aligned Tab 01 interactive physics sandbox (`web/app.js`) to exact measured A100 PCIe H2D (`0.01747 ms`) and GCP `pd-ssd` (`0.3276 ms`) fixed overheads (`0.331 GB/s` default), achieving 100% numeric parity with Hero KPI #3, Tab 02, and `results/real_gpu_calibration.json` (`3.8x` slowdown, `PCIe 9.1x faster`, `0.092 ms` L2, `3.19 ms` L3, `34.2 s -> 10.7 s`, Auto-Bypass `162.1 -> 114.8 ms / -29.1%`).
- Re-rendered uncropped `v4.0.1` 1080p30 broadcast demo video (`110.13s`, `107.78 MiB`, `3.3%` frozen, `-17.0 dB`, flagship Mandarin `gemini-3.8-flash-tts` `voice_4mrcb06zqjck` ear-verified zero misreads + clean sidechain-ducked acoustic bed, `SHA-256 3dde420c571048160adb9a62107bd3813046c425f2ef487e87c282c7a10ba09c`), keeping Act 1 strictly inside the crisis segment and keeping all 5 Tab 01 sliders, bottom P95 flip cards, and Tab 04's left regime column uncropped.

## Changelog (`v4.0.0`)

- Added pure-Python `radixpulse/vllm_evictor.py` implementing the exact 6-method `vLLM 0.6.3.post1` `evictor_v2.Evictor` contract with lazy-deletion min-heaps, bounded `max_protected_blocks` anti-deadlock escape valve, pre-boot `make_evictor` monkeypatch, and symmetric `InstrumentedEvictorWrapper` (+15 dedicated unit & local 3-stage victim-replay tests, `116` total tests).
- Executed balanced 4-replicate real NVIDIA A100-40GB + live `vLLM 0.6.3.post1` (`Qwen/Qwen2.5-7B-Instruct` BF16, `num_gpu_blocks_override=2048` 100% KV-pool saturation) eviction proof (`results/real_gpu_eviction.json`, `results/raw/real_gpu_eviction_v4_raw.json`): `Stock LRUEvictor` evicted `1,200/1,200` paused agent blocks (`0.00%` hit, `188.3 ms` P95), whereas live-injected `PhaseGuardEvictor` evicted `0/1,200` (`22.66%` exact hit), slashing resume TTFT `-76.78%` P50 (`40.5 ms`) and `-72.52%` P95 (`51.7 ms`) with zero filler penalty (`-0.91% / -2.68%`), `+3.11%` throughput, and `0` deadlocks.
- Redesigned `web/` (`https://radixpulse-sim.pages.dev/`) into a breathable `v4.0` 4-Tab Interactive Physics Workbench with crisis-first Hero Race, live Bandwidth-vs-Block-Latency L3 inversion playground (`1.094 GB/s` crossover + Auto-Bypass toggle), visual-first Real A100 comparison bars, and `0.0 px` drift / `0` clipping across all 4 viewports.

## Changelog (`v3.0.1`)

- Aligned all MLA profile documentation and Web UI labels to exact `schema.py` constants (`60L × 576 latent × 2B = 69,120 B/tok = 67.5 KiB/tok`, `1,080 KiB / 16-tok block`, `16,000 tok/s`, `1.65x` recompute multiplier, `0.670 GB/s` L3 crossover).
- Packaged raw Vertex AI Spot A100 calibration output (`results/raw/real_gpu_calibration_v4_raw.json`) for zero-friction offline calibration reproduction (`python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json`).
- Unified run-count terminology (`199` simulation invocations yielding `174` JSON summary records), documented simulated Run A == Run B hot-set equality and `fanout` waste-rate vs absolute-bytes reduction, marked `test_cli_benchmark_end_to_end_and_output_schemas` with `@pytest.mark.slow` (`100/100` unit+invariant tests in ~5 min vs `101/101` full suite in ~11 min), and specified the `verify_invariants=False` single-thread Apple Silicon timing condition for `us/event`.
