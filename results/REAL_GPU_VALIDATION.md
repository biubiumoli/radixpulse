# Real NVIDIA A100-40GB GPU Validation & Simulator Calibration (`REAL_GPU_VALIDATION.md`)

- **Hardware**: `NVIDIA A100-SXM4-40GB, 40960 MiB, 580.178.04, 4, 16` (`PyTorch 2.4.0+cu124`, `vLLM 0.6.3.post1`)
- **Model**: `Qwen/Qwen2.5-7B-Instruct` BF16 (`57,344 B/token`, `896 KiB / 16-token block`)

## 1. Phase 1 Measured Hardware Constants vs Analytical Baseline Assumptions

| Parameter | Assumed Baseline (32B Gen5) | Real A100-40GB Measured | Ratio / Impact |
| :--- | ---: | ---: | :--- |
| PCIe H2D Bandwidth | 32.00 GB/s | **12.34 GB/s** | 2.6× slower (virtualized A2 PCIe Gen4) |
| PCIe D2H Bandwidth | 32.00 GB/s | **13.18 GB/s** | 2.4× slower |
| PCIe 4 MiB Overhead Intercept | 0.35 ms | **0.0175 ms** | Lower fixed DMA setup overhead |
| Local SSD Seq / Rand 4 MiB Read | 6.00 GB/s | **0.331 / 0.374 GB/s** | GCP 150 GB `pd-ssd` (~18× slower than local Gen4 NVMe) |
| Local SSD 4 KiB Random Latency (p50) | 1.80 ms | **0.3276 ms** | Raw block I/O lower, bandwidth dominates 4 MiB blocks |
| Cold Prefill Throughput (7B BF16) | 12,000 tok/s (32B) | **19076.2 tok/s** | Measured from 2,048-tok cold TTFT |
| Batch-1 Decode ITL (7B BF16) | 12.00 ms (32B) | **25.56 ms** | Measured streaming ITL p50 |
| HTTP + vLLM Engine Overhead | unmodeled (0 ms) | **0.36 ms** | Measured 8-tok roundtrip minus 1 decode step |
| Concurrent H2D DMA → Decode Interference | unmodeled (0%) | **+3.19%** | `3.070` → `3.168 ms` |

## 2. Phase 2 Live vLLM Multi-Turn Agentic Trace Replay vs RadixPulse Predictions

| Run | GPU KV Pool | Live vLLM All Mean / P95 (ms) | Sim All Mean / P95 (ms) | All Mean / P95 MAPE | Live Resume Mean / P95 (ms) | Sim Resume Mean / P95 (ms) | Live vs Sim Hit Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run A: Capacity-Wall (`util=0.44`, Prefix ON) | 2475 blks (2.1149 GiB) | 144.7 / 288.2 | 82.1 / 106.4 | 43.2% / 63.1% | 98.7 / 247.2 | 52.1 / 52.1 | N/A / 43.3% |
| Run B: Abundant KV (`util=0.85`, Prefix ON) | 21424 blks (18.3066 GiB) | 145.2 / 277.5 | 82.1 / 106.4 | 43.5% / 61.6% | 109.4 / 257.9 | 52.1 / 52.1 | N/A / 43.3% |
| Run C: No Prefix Cache (`util=0.44`, Prefix OFF) | 2475 blks (2.1149 GiB) | 252.3 / 487.3 | 125.2 / 187.2 | 50.4% / 61.6% | 304.3 / 490.5 | 160.3 / 187.2 | N/A / 0.0% |

*Note: GPU prefix hit rates (`35.33%` Run A / `30.71%` Run B) were observed in vLLM's periodic `metrics.py:365` logger; per-request JSON output does not return individual hit rates, so the `Live` column faithfully reports `N/A`. Simulated Run A (`2,475` blocks) and Run B (`21,424` blocks) yield identical metrics (`82.096 / 106.444 ms`, `43.3%` L1 hit) because the reconstructed 69-request trace's active hot set (`~1,830` blocks) fits inside `2,475` blocks, so `RadixLRU` evicts only completed background scan blocks—consistent with live A100 peak KV utilization (`38.0%`) where real Run A and Run B P95 also differed narrowly (`288.2` vs `277.5 ms`).*

*Reproduce out of the box*: `python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json`

## 3. Calibrated 3-Tier Projection & First-Principles L3 Compute-vs-Fetch Crossover (`Qwen2.5-7B`, L1 = 1.75 GiB)

- **Per-block physical cost on real A100 + `pd-ssd`**: `recompute = 0.8387 ms`, `L2 PCIe fetch = 0.0918 ms` (**9.1× faster than recompute**), `L3 pd-ssd fetch = 3.1886 ms` (**3.8× SLOWER than recompute**). Minimum profitable L3 bandwidth for 7B BF16 on A100 = **`1.094 GB/s`** vs measured `pd-ssd` **`0.331 GB/s`** -> **L3 bypass recommended (`True`)**.
- **Naive 3-Tier (offloading to `0.331 GB/s` `pd-ssd`)** *(severe L3 latency inversion)*: `RadixLRU` P95 = **`34155.17 ms`** (`3.100 GiB` L3 read), `S3FIFO-Prefix` P95 = **`34155.17 ms`**, `PhaseGuard-KV v3` P95 = **`10661.42 ms`** (**`-68.79%`**, `0.573 GiB` L3 read).
- **First-Principles Gated 2-Tier (L3 bypassed because `fetch > recompute`, HBM + PCIe DRAM only)**: `RadixLRU` P95 = **`162.07 ms`** (mean `95.70 ms`), `S3FIFO-Prefix` P95 = **`144.28 ms`**, `PhaseGuard-KV v3` P95 = **`114.83 ms`** (**`-29.15%`** vs `RadixLRU`, mean `86.90 ms`, recompute `38.74% -> 33.35%`).

## 4. Parameter Elasticity (±20% Single-Variable Sensitivity Ranking)

| Parameter | Measured Value | `RadixLRU` P95 (-20% / +20%) | `RadixLRU` Elasticity | `PhaseGuard-KV` P95 (-20% / +20%) | `PhaseGuard-KV` Elasticity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `l3_nvme_bw_bytes_per_s` | 3.313e+08 | 43966.92 / 24632.32 ms | 1.415 | 15114.51 / 7555.78 ms | 1.772 |
| `base_decode_step_ms` | 25.56 | 31802.13 / 26190.43 ms | 0.411 | 10164.12 / 13726.92 ms | 0.835 |
| `prefill_tokens_per_s` | 1.908e+04 | 34226.19 / 34144.31 ms | 0.006 | 10689.57 / 10642.65 ms | 0.011 |
| `l3_access_overhead_ms` | 0.3276 | 34144.40 / 34165.95 ms | 0.002 | 10654.99 / 10667.84 ms | 0.003 |
| `l2_pcie_bw_bytes_per_s` | 1.234e+10 | 34159.13 / 34152.53 ms | 0.000 | 10664.69 / 10659.23 ms | 0.001 |

## 5. Phase 3 Live A100-40GB 100% KV-Pool Saturation Eviction Proof (`Stock vLLM LRUEvictor` vs `PhaseGuardEvictor`)

To close the Phase 2 gap (where 69-request Run A peaked at `38.0%` KV usage and never evicted active agent prefixes), we implemented a minimal pure-Python `vLLM 0.6.3.post1` `evictor_v2.Evictor` module (`radixpulse/vllm_evictor.py`, `PhaseGuardEvictor` + symmetric zero-behavior-change `InstrumentedEvictorWrapper`) and hooked `vllm.core.block.prefix_caching_block.make_evictor` **before** `AsyncLLMEngine.from_engine_args` (zero split-brain from engine boot).

- **Constrained KV-Pool Wall (Honest Scope Definition)**: Set `num_gpu_blocks_override = 2048` (`32,768` KV tokens = `1.750 GiB` KV pool on `Qwen/Qwen2.5-7B-Instruct` BF16, `enforce_eager=True`, `max_model_len=6144`, `max_num_seqs=16`, exact token-equivalent wall to `Qwen2.5-32B @ 8 GiB`; live `nvidia-smi` VRAM `17,978–17,984 MiB / 40,960 MiB` — this measures **100% saturation of the constrained `2,048`-block KV pool**, NOT 95% of total 40 GiB HBM).
- **3-Stage Deterministic Flood (4 Balanced Isolated Subprocesses: `stock_lru_r1 -> phaseguard_r1 -> stock_lru_r2 -> phaseguard_r2`)**:
  1. **Stage 1 (Agent Establishment)**: `8` agents run exact `2,400`-token prompts (`TokensPrompt(prompt_token_ids=...)`, 100% hash parity verified with native `PrefixCachingBlock.hash_block_tokens`) -> `1,200` full blocks (`58.6%` of KV pool) enter `TOOL_WAIT` simultaneously (`agent_prefix_adds = 1,200` on BOTH engines; `protected_add_hits = 1,200` on `PhaseGuardEvictor`, passing the hard abort gate).
  2. **Stage 2 (Background Noise Flood)**: `32` unique `1,408`-token one-shot fillers (`2,816` unique blocks = `1.375×` KV pool, concurrency `<= 6`) saturate **`100.0%`** of the KV pool and force `1,986` real physical block evictions during Stage 2.
  3. **Stage 3 (Clean Phase Barrier -> Staggered Agent Resume)**: Wait for all 32 fillers to drain + `250 ms` settle barrier (eliminating flood-queue contamination), then wake all 8 agents staggered by `250 ms` (`+128` tool-output tokens).
- **Script & Raw Evidence**: `scripts/real_gpu_eviction_runner.py`, `results/raw/real_gpu_eviction_v4_raw.json` (`68,971` bytes), `results/real_gpu_eviction.json` (total Spot A100 run `332.0s`, estimated reference cost `$0.23`; audited `active_jobs=0, deployed_endpoints=0` across all 5 GCP regions).

| Metric (Balanced 4-Run Mean on Real A100-40GB + `vLLM 0.6.3.post1`) | `Stock LRUEvictor` (`r1` / `r2`) | `PhaseGuardEvictor` (`r1` / `r2`) | Real-Silicon Delta |
| :--- | ---: | ---: | ---: |
| **Constrained KV-Pool Peak Fill (`2,048` blks)** | **100.0%** (`100.0% / 100.0%`) | **100.0%** (`100.0% / 100.0%`) | Both saturated 100% |
| **Agent Prefix Blocks Evicted (Stage 2)** | **`1,200 / 1,200`** (`1200 / 1200`) | **`0 / 1,200`** (`0 / 0`) | **`-100.0%` (`1,200 -> 0`)** |
| **Background Filler Evictions (Stage 2)** | `786` (`evict_tot = 1,986` S2 / `3,261.5` final) | `1,986` (`saves = 1,986` S2 / `2,058` final) | Flood absorbed by fillers |
| **Recomputed Agent Prefix Tokens** | **`19,200` tokens** | **`0` tokens** | **`-100.0%` redundant prefill** |
| **Real `vLLM` GPU Prefix Hit Rate (`Device.GPU`)** | **`0.00%`** (`0.000000` both reps) | **`22.66%`** (`0.226586` both reps = `19,200 / 84,736`) | **`+22.66 pp`** |
| **Agent Resume TTFT Mean** | `176.3 ms` | **`41.0 ms`** | **`-76.75%` (`4.30×` faster)** |
| **Agent Resume TTFT P50** | `174.3 ms` (`175.3 / 173.3`) | **`40.5 ms`** (`42.5 / 38.4`) | **`-76.78%` (`4.31×` faster)** |
| **Agent Resume TTFT P95** | `188.3 ms` (`183.8 / 192.8`) | **`51.7 ms`** (`51.3 / 52.1`) | **`-72.52%` (`3.64×` faster)** |
| **Honest Side-Effect: Background Filler P50 / P95** | `338.7 / 521.9 ms` (`522.2 / 521.7`) | `335.6 / 507.9 ms` (`507.4 / 508.5`) | **`-0.91%` / `-2.68%` (no penalty)** |
| **End-to-End Wall Time / Total Throughput** | `12.97 s` / `6,583.6 tok/s` | **`12.58 s`** / **`6,788.1 tok/s`** | **`-3.01%` wall / `+3.11%` tok/s** |
| **Allocation Deadlocks (`zero_free_blocks`)** | `0` | **`0`** (`0` protected preemptions) | Zero OOM / zero deadlock |

*Honest note on zero background filler penalty*: Because `max_protected_blocks = 1,300` leaves `748` KV blocks free (`> 6 × 88 = 528` maximum concurrent active filler blocks), fillers never suffered preemption or starvation. Under heavier concurrency where `active_filler_blocks > (pool - protected)`, bounded pin preemption kicks in cleanly via `PhaseGuardEvictor`'s Tier 2 anti-deadlock escape valve (verified by local unit tests).

## 6. Honest Scope & Unmodeled Physical Differences

- Single-GPU A100-40GB cannot fit Qwen2.5-32B BF16 weights (65.5 GB); real GPU validation uses Qwen2.5-7B-Instruct BF16 (57,344 B/tok) with iso-token KV wall via `num_gpu_blocks_override = 2048` (`1.750 GiB`, Phase 3) and `--gpu-memory-utilization=0.44` (`2,475` blocks = `2.11 GiB`, Phase 2).
- Phase 2 simulated Run A (2,475 blocks) and Run B (21,424 blocks) produce identical values (82.096 / 106.444 ms, 0.432617 L1 hit) because the reconstructed 69-request active hot set (~1,830 blocks) fits inside the 2,475-block HBM pool, so RadixLRU only evicts completed background scan blocks — matching live A100 peak KV utilization (38.0%) where Run A vs Run B also differed only slightly (288.2 vs 277.5 ms P95). Phase 3 directly closes this gap by driving 100.0% KV-pool saturation (`1,200 -> 0` real agent prefix evictions).
- Single-node VM cannot measure cross-node RDMA L2 (Mooncake Store); L2 PCIe H2D/D2H and L3 local pd-ssd were measured directly via Phase 1 microbenchmarks.
- Phase 3 proves live single-tier HBM prefix protection directly inside `vLLM 0.6.3.post1`; multi-tier L2/L3 offloading gains (`PhaseGuard-KV` with async PCIe prefetch & dead-branch shedding) remain simulation-projected on real measured A100 hardware constants pending Phase 2 multi-tier plugin integration.
- Simulator does not model concurrent continuous-batching scheduler queueing; absolute TTFT under concurrent bursts can exceed serial-step predictions by the unmodeled queueing term, while relative cold->wall->abundant deltas isolate prefix-cache physics cleanly.
