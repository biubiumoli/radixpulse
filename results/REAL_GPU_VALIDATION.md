# Real NVIDIA A100-40GB GPU Validation & Simulator Calibration (`REAL_GPU_VALIDATION.md`)

- **Hardware**: `NVIDIA A100-SXM4-40GB, 40960 MiB, 580.178.04, 4, 16` (`PyTorch 2.4.0+cu124`, `vLLM 0.6.3.post1`)
- **Model**: `Qwen/Qwen2.5-7B-Instruct` BF16 (`2 (K,V) × 28L × 4 KV heads × 128d × 2B = 57,344 B/token`, `896 KiB / 16-token block`)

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

- **Per-block physical cost on real A100 + `pd-ssd`**: `recompute = 0.8387 ms`, `L2 PCIe fetch = 0.0918 ms` (**9.1× faster than recompute**), `L3 pd-ssd fetch = 3.1886 ms` (**3.8× SLOWER than recompute**). Exact full 2-hop break-even L3 bandwidth (`B* = (block_bytes / 1e9 × 1000) / (t_recompute - l3_overhead_ms - l2_blk_ms)`) for 7B BF16 on A100 = **`2.188 GB/s`** (amortized zero-overhead 2-hop lower bound: `1.200 GB/s`) vs measured `pd-ssd` **`0.331 GB/s`** -> **L3 bypass recommended (`True`)**.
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

## 5. Honest Scope & Unmodeled Physical Differences

- Single-GPU A100-40GB cannot fit Qwen2.5-32B BF16 weights (65.5 GB); real GPU validation uses Qwen2.5-7B-Instruct BF16 (57,344 B/tok) with iso-token KV wall via --gpu-memory-utilization.
- Simulated Run A (2,475 blocks) and Run B (21,424 blocks) produce identical values (82.096 / 106.444 ms, 0.432617 L1 hit) because the reconstructed 69-request active hot set (~1,830 blocks) fits inside the 2,475-block HBM pool, so RadixLRU only evicts completed background scan blocks — matching live A100 peak KV utilization (38.0%) where Run A vs Run B also differed only slightly (288.2 vs 277.5 ms P95).
- Single-node VM cannot measure cross-node RDMA L2 (Mooncake Store); L2 PCIe H2D/D2H and L3 local pd-ssd were measured directly via Phase 1 microbenchmarks.
- Stock vLLM prefix caching is HBM-only without native pin/prefetch sidecar hooks; live GPU runs calibrate hardware constants and verify HBM capacity-wall eviction, while 3-tier PhaseGuard-KV gains remain simulation-projected on real measured constants.
- Simulator does not model concurrent continuous-batching scheduler queueing; absolute TTFT under concurrent bursts can exceed serial-step predictions by the unmodeled queueing term, while relative cold->wall->abundant deltas isolate prefix-cache physics cleanly.
