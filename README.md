# RadixPulse v4.2

> **中文文档**：[简体中文 README](./README_CN.md) · [魔搭社区中文主页](https://modelscope.cn/models/biubiumoli/radixpulse)

**SGLang Topic 3.2 Agentic Trace Toolkit (`agentic-trace` / AgentX Weka), Closed-Loop Replayer, Pure-CPU Offline KV-Cache Simulator (`lru` / `slru` / `tlru` / `priority` + `PhaseGuard-KV`), Live `vLLM` `PhaseGuardEvictor` Real-A100 Proof, & Unclamped Interactive Physics Workbench**

Built for **ModelScope AI Hackathon Tour 2027 — Direction 3 · Topic 3.2 (SGLang Community: Inference Economics)** (`Apache-2.0`).

- **Official ModelScope Hub Mirror (Bidirectional Cross-Link)**: [https://modelscope.cn/models/biubiumoli/radixpulse](https://modelscope.cn/models/biubiumoli/radixpulse) (`Apache-2.0`, synchronized with [https://github.com/biubiumoli/radixpulse](https://github.com/biubiumoli/radixpulse))
- **Installable Standalone Package**: Pure Python 3.11+ standard library (`pip install -e .`, zero third-party runtime dependencies; `pytest` optional for the **131-case** verification suite — `130` fast + `1` slow end-to-end CLI benchmark; `playwright` optional for 5-viewport layout & E2E verification in `scripts/`).
- **Live 60fps Dual-Engine Race & Unclamped Physics Workbench (`v4.2`)**: [https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/) — features Hero-promoted **`▶ 10 秒看懂完整事故`** walkthrough CTA, live 1-line signed **Causal Narrator Strip**, **Tab 01 Real A100 + vLLM Proof & Core Mechanisms**, **Tab 02 Exact 2-Hop `2.188 GB/s` L3 Inversion Sandbox** (displaying signed analytical interpolations honestly, including positive regressions without clamping), and **Tab 04 SGLang T3.2 Closed-Loop 4-Policy Matrix & Stratified Background Cost Ledger (`214` invocations / `189` summary records)**.
- **SGLang Topic 3.2 Core Components (`v4.2`)**:
  - **`radixpulse/sglang_trace.py`**: Native upstream SGLang `AgenticTraceDataset` (`python/sglang/benchmark/datasets/agentic_trace.py`) `.json` (`{"metadata": ..., "conversations": [[{"messages": [...], "prompt_tokens": N}, ...]]}` with non-assistant message deltas per turn) AND backwards-compatible `.jsonl` / **AgentX Weka** adapter with deterministic synthesis of missing `arrival_ts`, `tool_wait_ms`, and `session_id` fields plus deterministic word-scaled content and `messages_to_page_block_ids()` fallback when explicit `block_ids` are absent. *Phase 1 offline CPU replay validates deterministic block-prefix traces and schema-exact `agentic-trace` JSON payloads; real model `tokenizer.encode()` and live SGLang server `sglang:cache_hit_rate` end-to-end calibration executes in Phase 2 against live SGLang servers.*
  - **`ClosedLoopReplayer` & `OpenAICompatibleSGLangBackend`**: Strict chronological min-heap discrete-event scheduler across all concurrent sessions (`TURN_START`, `LLM_STEP_END`, `TOOL_CALL_EMIT`, `TOOL_RETURN`, `SESSION_END` in monotonically non-decreasing `simulated_ts_ms` — zero future-hook leakage), optional real-time pacing (`pace_tool_waits=True`, `time_scale`), SSE streaming first-chunk TTFT (`stream=True`, `stream_options={"include_usage": True}`), fail-closed missing-`cached_tokens` checks, `use_recorded_assistant_history=True` prefix-history lock, and exact `Decimal` `reconcile_hit_rates()` grading (`EXCELLENT <= 1.0 pp`, `PASS <= 2.0 pp & max <= 5.0 pp`, requiring a complete unique 4-policy × `>= 2`-capacity matrix).
  - **4 Mandatory Pure-CPU Eviction Policies (`radixpulse/policies.py`)**: Leaf-first page-aligned Radix implementations of `lru`, `slru` (probationary + protected segments), `tlru` (TTL-aware expiration + LRU), and `priority` (session priority + LRU), plus `S3FIFO-Prefix` and analytical adaptive `PhaseGuard-KV`.
- **Real `vLLM 0.6.3.post1` `PhaseGuardEvictor` + Live NVIDIA A100-40GB 100% KV-Pool Eviction Proof**: Pure-Python 6-method `evictor_v2.Evictor` plugin (`radixpulse/vllm_evictor.py`, 15 dedicated tests). On real Vertex AI Spot **NVIDIA A100-SXM4-40GB** (`Qwen/Qwen2.5-7B-Instruct` BF16, `num_gpu_blocks_override=2048` = `1.750 GiB` constrained KV wall, balanced 4-replicate `Stock -> PG -> Stock -> PG`, `$0.23` Spot cost), `Stock LRUEvictor` evicted **`1,200 / 1,200`** paused agent blocks (`0.00%` hit, resume P50 `174.3 ms` / P95 `188.3 ms`), whereas live-injected **`PhaseGuardEvictor`** evicted **`0 / 1,200`** (`22.66%` exact hit = `19,200 / 84,736` tokens), slashing Agent-resume TTFT by **`-76.78%` P50 (`40.5 ms`)** and **`-72.52%` P95 (`51.7 ms`)** with zero filler penalty (`-0.91% P50 / -2.68% P95`) and `+3.11%` throughput (`results/real_gpu_eviction.json`, `results/raw/real_gpu_eviction_v4_raw.json`).
- **Real NVIDIA A100-40GB Calibration & Exact Full 2-Hop L3 Crossover (`2.188 GB/s`)**: Measured pinned PCIe H2D (`12.34 GB/s`, `0.0175 ms`) / D2H (`13.18 GB/s`, `0.0110 ms`), local `pd-ssd` (`0.331 GB/s` seq read, `0.3276 ms` 4K p50), concurrent H2D DMA -> BF16 decode interference (`+3.19%`), and live Run A/B/C replay (`0.04 pp` relative speedup match vs `43.3–63.1%` unmodeled GPU continuous-batching queueing MAPE). Solving the exact full 2-hop equation `t_fetch(B) = l3_overhead_ms + (block_bytes / 1e9) / B * 1000 + l2_blk_ms == t_recompute` yields exact break-even **`2.188 GB/s`** for 7B on A100 (`0.8387 ms` recompute vs `0.0918 ms` L2 PCIe [`9.1×` faster] vs `3.1886 ms` L3 `pd-ssd` [`3.8×` slower]; amortized zero-overhead 2-hop lower bound `1.200 GB/s`); auto-bypass cuts P95 from `34,155 ms` to `162.07 ms` (`RadixLRU`) and `114.83 ms` (`PhaseGuard-KV`, `-29.15%`).

## Quickstart (Install & One-Command Reproduction)

```bash
# 0. Editable install (pure stdlib, Apache-2.0)
pip install -e .

# 1. Generate all 6 deterministic JSONL agentic traces (seed=2027)
radixpulse generate-traces --output-dir traces --seed 2027

# 2. Run the full 214-invocation benchmark (214/214 per-step verified -> 189 JSON summary records)
#    (78 core + 30 cross-model [10 rows] + 81 Pareto + 10 chunked-overlap [5 rows] + 15 SGLang T3.2 closed-loop matrix rows)
radixpulse benchmark --output-dir results --seed 2027 --verify-invariants

# 3. Reproduce exact 2-hop 2.188 GB/s A100 calibration out of the box from packaged raw JSON
python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json

# 4. Export native upstream SGLang agentic-trace JSON (.json) and run pure-CPU ClosedLoopReplayer across lru/slru/tlru/priority
radixpulse export-sglang-trace --trace traces/mixed_production_diurnal.jsonl --output results/sglang_agentic_trace_native.json
radixpulse replay-closed-loop --trace results/sglang_agentic_trace_native.json --policies lru,slru,tlru,priority,PhaseGuard-KV --capacities-gib 4,8,16 --verify-invariants

# 5. Run automated tests: fast suite (130/130 PASS, ~3.5 min) or full suite incl. slow CLI benchmark (131/131 PASS)
pytest -ra -m "not slow" tests/test_radixpulse.py
pytest -ra tests/test_radixpulse.py

# 6. Optional: run 5-viewport layout stability + E2E verification against local web/
python3 scripts/verify_layout_stability.py --web-dir web
python3 scripts/verify_web_e2e.py --web-dir web --fps-seconds 30
```

Or run `./reproduce.sh` to execute Steps 1–4 end-to-end.

## SGLang Topic 3.2 Pure-CPU Closed-Loop Matrix (`lru` / `slru` / `tlru` / `priority` + `PhaseGuard-KV`)

Replayed deterministically via chronological min-heap `ClosedLoopReplayer(use_recorded_assistant_history=True)` on native upstream-compatible `results/sglang_agentic_trace_native.json` (`149` sessions, `286` turns, `936,240` prompt tokens, `16`-token page alignment, L1-only CPU mode matching `sglang:cache_hit_rate`, **`15 / 15` per-step invariant verified**):

| L1 Capacity | `lru` Hit / P95 | `slru` Hit / P95 | `tlru` Hit / P95 | `priority` Hit / P95 | `PhaseGuard-KV` Hit / P95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4 GiB** (`1,024` blk) | `20.09%` / `515.35 ms` | **`21.02%`** / **`498.33 ms`** | `20.09%` / `515.35 ms` | **`21.85%`** / `571.56 ms` | `20.85%` / `609.27 ms` |
| **8 GiB** (`2,048` blk) | `33.56%` / `428.25 ms` | `35.64%` / `428.25 ms` | `33.56%` / `428.25 ms` | `35.34%` / `428.25 ms` | **`36.51%`** / `428.25 ms` |
| **16 GiB** (`4,096` blk) | `51.09%` / `391.67 ms` | `52.96%` / `334.00 ms` | `51.09%` / `391.67 ms` | **`57.42%`** / `331.31 ms` | **`62.70%`** / **`254.00 ms`** |

*Note: Phase 1 evaluates deterministic block-prefix traces and schema-exact SGLang `agentic-trace` JSON payloads on CPU; live SGLang server `tokenizer.encode()` / `sglang:cache_hit_rate` end-to-end calibration executes in Phase 2 after mid-January screening admission. On traces without explicit per-event TTLs, `tlru` uses its default TTL (`600 s`) and converges cleanly to `lru`; when shorter TTLs or explicit `TraceEvent.ttl_ms` are supplied, expired leaves are evicted first (verified by unit tests in `tests/test_radixpulse.py`).*

## Full L1 Capacity Boundary Curve (`4 / 8 / 16 / 32 GiB`, `mixed_production_diurnal`)

`PhaseGuard-KV`'s latency advantage is a **capacity-wall effect**, not an unconditional constant across all hardware sizes (`Qwen2.5-32B BF16`: `2 (K,V) × 64L × 8 KV × 128d × 2B = 256 KiB/tok`, `L2 = 16 GiB`, `L3 = 256 GiB`, `seed=2027`):

| L1 Capacity | `RadixLRU` (Leaf-Priority Radix Attention approx.) P95 | `S3FIFO-Prefix` P95 | `PhaseGuard-KV` P95 | P95 vs `RadixLRU` | `RadixLRU` -> `PhaseGuard-KV` L1 Hit | `RadixLRU` -> `PhaseGuard-KV` L3 Read (GiB) | Regime Behavior |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **4 GiB** | 3460.88 ms | 4012.54 ms | **163.90 ms** | **-95.26%** | 30.70% -> 38.91% | 15.430 -> **2.395** (-84.48%) | Severe L1 wall; baseline NVMe thrashing |
| **8 GiB** | 2210.09 ms | 2718.53 ms | **150.01 ms** | **-93.21%** | 42.14% -> 54.70% | 10.184 -> **0.270** (-97.35%) | Working-set boundary wall (default slice) |
| **16 GiB** | 153.00 ms | 164.38 ms | **145.00 ms** | **-5.23%** | 55.92% -> 66.82% | 1.965 -> **0.270** (-86.28%) | L1 covers hot set; P95 converges, L3 read still drops |
| **32 GiB** | 145.00 ms | 145.00 ms | **145.00 ms** | **0.00%** | 66.94% -> 67.68% | 0.270 -> **0.000** (-100.00%) | Capacity abundant; all policies converge to cold-prefill floor |

## Honest Stratified Cost Trade-Off Ledger (`Solved X -> Caused Y`, `L1 = 8 GiB`)

Offline background metrics in `v4.2` strictly isolate **pure background / non-agentic sessions** (excluding Turn-0 of SWE/ToT/Fanout agentic sessions while keeping online policies strictly causal), reporting both true background L1 hit rate and true background TTFT (`Mean / P95`):

| Regime | `RadixLRU` / `PG` P95 (ms) | Pure BG Steps | Pure BG L1 (`RL -> PG`) | Pure BG TTFT P95 (`RL -> PG`) | Live Evictions (`RL -> PG`) | Demand Stall from PF | Wasted PF (GiB / %) | Gap to 27-Grid Oracle | Chunked Overlap Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 2362.69 -> **137.33** (-94.19%) | 210 (`scan_*`) | 0.00% -> 0.00% *(unique)* | 138.67 -> **138.67 ms** | 27,427 -> 25,387 | 36.06 ms | 2.668 GiB (7.73%) | **+0.00 ms** | -94.07% |
| `fanout_subagent_tree` | 3222.68 -> **156.67** (-95.14%) | 150 (`bg_tree_*`) | 0.00% -> 0.00% *(unique)* | 137.33 -> **137.33 ms** | 30,173 -> 28,432 | **0.00 ms** | 0.738 GiB (46.55%) | **+0.93 ms** | -95.30% |
| `rag_shared_corpus` | 308.15 -> **303.73** (-1.43%) | 155 (RAG+BG) | 32.37% -> **33.08%** (`+0.71 pp`) | 303.07 -> **295.62 ms** | 9,834 -> 7,194 | 20.12 ms | 0.121 GiB (1.01%) | — | 0.00% |
| `speculative_branch_prune` | 2346.91 -> **142.67** (-93.92%) | 130 (`bg_tot_*`) | 0.00% -> 0.00% *(unique)* | 138.67 -> **138.67 ms** | 26,945 -> 27,230 | 44.29 ms | 0.723 GiB (2.05%) | — | -93.90% |
| `mixed_production_diurnal` | 2210.09 -> **150.01** (-93.21%) | 80 (RAG+cold) | 17.65% -> **19.04%** (`+1.39 pp`) | 200.33 -> **173.99 ms** | 20,149 -> 20,187 | 53.51 ms | 1.992 GiB (8.71%) | **+3.35 ms** | -93.10% |

*All 5 regimes retain `0.000 GiB` shed-reuse recompute; `zero_sharing_random` sanity holds exact `0.00%` hit / `242.67 ms` P95 / `0.00%` bias across all 6 policies. On `fanout_subagent_tree`, percentage waste rose solely because Gate 1 throttled total prefetch by `10.6×` (`16.89 -> 1.59 GiB`), cutting absolute wasted PCIe traffic `4.6×` (`3.41 -> 0.74 GiB`) and demand stall to `0.00 ms`; end-of-trace NVMe writeback backlog remains `1251.29 ms`.*

## Cross-Model & Cross-Agent Generalization Matrix (10 Cells, Stratified Pure BG)

| Model Geometry | Agent / Storage | L1 Wall | `RadixLRU` P95 | `PhaseGuard` P95 | P95 Δ | Pure BG L1 (`RL -> PG`) | Pure BG P95 (`RL -> PG`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-32B BF16` (`256 KiB/tok`) | `SWE_1.0x` (`6 GB/s`) | 8.00 GiB | 2210.09 ms | **150.01 ms** | **-93.21%** | 17.65% -> 19.04% | 200.33 -> 173.99 ms |
| `Qwen2.5-32B BF16` | `FastSearch_0.2x` (`6 GB/s`) | 8.00 GiB | 156.20 ms | **150.87 ms** | -3.42% | 18.23% -> 18.71% | 200.33 -> 180.40 ms |
| `Qwen2.5-32B BF16` | `SlowHuman_3.0x` (`6 GB/s`) | 8.00 GiB | 968.75 ms | **146.39 ms** | **-84.89%** | 20.22% -> 21.19% | 200.33 -> 167.52 ms |
| `Qwen2.5-7B BF16` (`56 KiB/tok`) | `SWE_1.0x` (`6 GB/s`) | 1.75 GiB | 69.11 ms | **68.04 ms** | -1.56% | 21.55% -> 19.26% | 79.06 -> 76.28 ms |
| `Qwen2.5-7B BF16` | `SWE_1.0x_CloudSSD` (`1.5 GB/s`) | 1.75 GiB | 722.39 ms | **68.50 ms** | **-90.52%** | 20.88% -> 20.07% | 93.42 -> 76.28 ms |
| `Qwen2.5-7B BF16` | `SlowHuman_3.0x` (`1.5 GB/s`) | 1.75 GiB | 325.67 ms | **68.23 ms** | **-79.05%** | 19.78% -> 22.44% | 93.42 -> 76.28 ms |
| `Qwen2.5-7B BF16` | `Fixed8GiB_NoWall` (`6 GB/s`) | 8.00 GiB | 67.89 ms | **67.89 ms** | 0.00% | 24.81% -> 25.60% | 76.28 -> 76.28 ms |
| `MLA Light-KV` (`67.5 KiB/tok`, `1.65×`) | `SWE_1.0x` (`6 GB/s`) | 2.11 GiB | 175.35 ms | 175.62 ms | +0.15% | 19.64% -> 19.64% | 200.20 -> 200.20 ms |
| `MLA Light-KV` | `SWE_1.0x_CloudSSD` (`1.5 GB/s`) | 2.11 GiB | 2604.93 ms | **175.62 ms** | **-93.26%** | 18.46% -> 19.64% | 243.06 -> 200.20 ms |
| `MLA Light-KV` | `SlowHuman_3.0x` (`1.5 GB/s`) | 2.11 GiB | 1229.58 ms | **174.59 ms** | **-85.80%** | 19.04% -> 20.34% | 243.06 -> 198.49 ms |

## Repository Layout

- `pyproject.toml`: PEP 621 package metadata (`radixpulse==4.2.0`, `Apache-2.0`, `radixpulse` console entrypoint, pure stdlib).
- `radixpulse/`: Pure stdlib Python 3 package (`schema.py`, `traces.py`, `sglang_trace.py`, `adapters.py`, `policies.py`, `simulator.py`, `benchmark.py`, `vllm_evictor.py`, `cli.py`).
- `tests/test_radixpulse.py`: **131** parametrized tests (`130` fast via `pytest -m "not slow"` + `1` slow end-to-end CLI benchmark), including 15 `vLLM` `PhaseGuardEvictor` tests, 9 `v4.2` core tests, and 6 Round-2 hardening tests covering native upstream SGLang `AgenticTraceDataset` `.json` schema & token chunking, chronological min-heap cross-session causality, live SSE streaming TTFT / fail-closed `cached_tokens` / pacing, exact `Decimal` `reconcile_hit_rates()` boundaries & matrix completeness, pristine `background_step_count=80` invariance across ideal/hooks-off/perturbed runs, and CLI flag propagation.
- `scripts/`: Real GPU runners & calibrator (`real_gpu_eviction_runner.py`, `real_gpu_calibration_runner.py`, `calibrate_real_gpu.py`), 5-viewport layout & E2E verifiers (`verify_layout_stability.py`, `verify_web_e2e.py`), and `v4.2` broadcast demo production (`synth_narration.py`, `build_demo_video.py`).
- `results/`: Deterministic benchmark JSON/CSVs, native upstream `sglang_agentic_trace_native.json`, backwards-compatible `sglang_agentic_trace_sample.jsonl`, `mooncake_compat_sample.jsonl`, `raw/real_gpu_eviction_v4_raw.json`, `real_gpu_eviction.json`, `raw/real_gpu_calibration_v4_raw.json`, `real_gpu_calibration.json`, `hardware_profile_real_gpu.json`, `REAL_GPU_VALIDATION.md`, and 150-frame Web UI replay snapshots.
- `web/`: Self-contained zero-dependency dark-field 60fps `v4.2` Interactive Physics Workbench.
- `SPEC.md` & `reproduce.sh`: Full physical specification and 5-step one-command reproduction script.

## Changelog (`v4.2.0`)

- **Exact Full 2-Hop L3 Crossover Math (`1.094 -> 2.188 GB/s` on A100 7B)**: Added `HardwareConfig.l3_breakeven_bw_gb_s(include_overhead=True)` solving `l3_overhead_ms + (block_bytes / 1e9) / B * 1000 + l2_blk_ms == t_recompute` (`2.188 GB/s` on measured A100 7B vs `1.200 GB/s` amortized lower bound; `math.inf` if fixed overhead + L2 >= recompute). Determined Web UI `isInverted` strictly from `l3BlkMs > recompBlkMs` (`7B @ 1.50 GB/s`: `1.03 ms > 0.84 ms` strictly INVERTED) and recalibrated `results/real_gpu_calibration.json` directly from archived raw A100 JSON.
- **Unclamped Scientific Honesty in Interactive Sandbox (`web/app.js`)**: Removed `if (projPg > projRl) projPg = projRl;` completely; positive regressions (e.g. `32B · 16 GiB · 8 GB/s · 2.5 s`) now display honestly in amber/red with explicit analytical-interpolation framing.
- **True Pristine Background Session Stratification (`radixpulse/simulator.py`)**: Computed ground-truth agentic session classes from pristine traces BEFORE hook stripping or signal perturbation (`background_step_count = 80` stays identically invariant across ideal, hooks-off, and all perturbed `mixed_production_diurnal` ablations while keeping online policies strictly causal); added `background_step_count`, `background_ttft_mean_ms`, and `background_ttft_p95_ms`.
- **SGLang Topic 3.2 Native Architecture, Chronological Causality & Packaging**: Added installable `pyproject.toml` (`pip install -e .`), pure-CPU `lru`/`slru`/`tlru`/`priority` policies, `radixpulse/sglang_trace.py` (native upstream `AgenticTraceDataset` `.json` + `.jsonl` / AgentX Weka bidirectional adapter with deterministic word-scaled content & `messages_to_page_block_ids()` fallback + chronological min-heap `ClosedLoopReplayer` + streaming SSE `OpenAICompatibleSGLangBackend` with fail-closed `cached_tokens` + exact `Decimal` `reconcile_hit_rates()` completeness checks), CLI subcommands (`export-sglang-trace`, `replay-closed-loop --capacities-gib ...`), and 15/15 verified T3.2 closed-loop matrix in `benchmark.py` (`214/214` total invocations verified) and Web UI Tab 04 (`131` total tests: `130` fast + `1` slow).
- **Stitch UX Polish & Honest `v4.2` Demo Video**: Promoted `▶ 10 秒看懂完整事故` into the Hero lead row above the fold, condensed mobile `375×812` Hero KPIs into a clean 2-col strip with wrapped multi-row scenario pills (zero clipping/ellipsis), clarified L3 NVMe scale (`36G视窗/256G` + `窗口放缩视图 · 总配额 256 GiB`), raised contrast on the 4 bottom-right mechanism pills, and refreshed the 1080p30 demo video (`2.188 GB/s` crossover + honest Archived Benchmark Summary card replacing simulated terminal animation).
