# RadixPulse Benchmark Results

Deterministic replay seed: `2027`. Assumed baseline calibration hardware profile (uncalibrated to physical GPU hardware): `L1 = 8 GiB` HBM, `L2 = 16 GiB` DRAM (`32 GB/s` full-duplex PCIe H2D/D2H), `L3 = 256 GiB` NVMe (`6 GB/s` shared R/W + 2-hop PCIe H2D reload; immutable `resident_in_l3` clean-block writeback skip), Qwen2.5-32B BF16 KV (`4 MiB/block`, `16` tokens/block).

## Primary 30-Run Ablation (5 Production Regimes x 6 Policies, L1 = 8 GiB Capacity-Wall Slice)

| Regime | Policy | L1 Hit % | L2 Hit % | L3 Hit % | Recomp % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Write (GiB) | Clean Relink (GiB) | Shed (GiB) | Prefetch (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | `FIFO` | 18.13% | 27.15% | 13.98% | 40.74% | 374.20 | 2583.06 | 33.980 | 88.500 | 24.531 | 0.000 | 0.000 |
| `multi_turn_tool_loop` | `LRU` | 19.37% | 25.91% | 13.98% | 40.74% | 368.39 | 2583.06 | 33.980 | 88.371 | 24.660 | 0.000 | 0.000 |
| `multi_turn_tool_loop` | `LFU` | 20.10% | 25.18% | 13.98% | 40.74% | 368.27 | 2583.06 | 33.980 | 88.371 | 24.660 | 0.000 | 0.000 |
| `multi_turn_tool_loop` | `RadixLRU` | 20.02% | 26.00% | 13.24% | 40.74% | 340.27 | 2362.69 | 32.180 | 87.629 | 23.602 | 0.000 | 0.000 |
| `multi_turn_tool_loop` | `S3FIFO-Prefix` | 23.89% | 23.99% | 11.39% | 40.74% | 347.22 | 2267.19 | 27.668 | 93.793 | 12.926 | 0.000 | 0.000 |
| `multi_turn_tool_loop` | `PhaseGuard-KV` | 42.16% | 17.02% | 0.08% | 40.74% | 104.47 | 137.33 | 0.191 | 79.051 | 0.191 | 0.000 | 34.520 |
| `fanout_subagent_tree` | `FIFO` | 33.30% | 32.25% | 1.84% | 32.61% | 324.90 | 2405.78 | 5.574 | 80.637 | 2.270 | 0.000 | 0.000 |
| `fanout_subagent_tree` | `LRU` | 38.71% | 26.82% | 1.86% | 32.61% | 335.51 | 2650.55 | 5.629 | 80.691 | 2.270 | 0.000 | 0.000 |
| `fanout_subagent_tree` | `LFU` | 42.00% | 23.52% | 1.87% | 32.61% | 335.24 | 2651.95 | 5.664 | 80.719 | 2.277 | 0.000 | 0.000 |
| `fanout_subagent_tree` | `RadixLRU` | 45.32% | 19.88% | 2.19% | 32.61% | 360.36 | 3222.68 | 6.625 | 79.512 | 4.445 | 0.000 | 0.000 |
| `fanout_subagent_tree` | `S3FIFO-Prefix` | 47.16% | 16.49% | 3.75% | 32.61% | 713.20 | 5306.40 | 11.332 | 86.512 | 2.152 | 0.000 | 0.000 |
| `fanout_subagent_tree` | `PhaseGuard-KV` | 49.07% | 18.32% | 0.00% | 32.61% | 112.84 | 156.67 | 0.000 | 77.332 | 0.000 | 0.000 | 1.586 |
| `rag_shared_corpus` | `FIFO` | 32.17% | 24.14% | 2.86% | 40.83% | 138.52 | 309.30 | 6.566 | 75.887 | 3.652 | 0.000 | 0.000 |
| `rag_shared_corpus` | `LRU` | 37.29% | 19.03% | 2.86% | 40.83% | 136.94 | 308.15 | 6.566 | 75.887 | 3.652 | 0.000 | 0.000 |
| `rag_shared_corpus` | `LFU` | 37.92% | 18.38% | 2.87% | 40.83% | 136.82 | 308.15 | 6.602 | 75.887 | 3.688 | 0.000 | 0.000 |
| `rag_shared_corpus` | `RadixLRU` | 37.50% | 18.81% | 2.86% | 40.83% | 136.92 | 308.15 | 6.566 | 75.887 | 3.652 | 0.000 | 0.000 |
| `rag_shared_corpus` | `S3FIFO-Prefix` | 40.35% | 16.12% | 2.69% | 40.83% | 135.56 | 303.73 | 6.188 | 76.277 | 2.883 | 0.000 | 0.000 |
| `rag_shared_corpus` | `PhaseGuard-KV` | 53.40% | 3.67% | 2.09% | 40.83% | 130.84 | 303.73 | 4.812 | 77.785 | 0.000 | 0.000 | 11.980 |
| `speculative_branch_prune` | `FIFO` | 34.85% | 25.06% | 4.57% | 35.52% | 402.16 | 2935.38 | 12.293 | 78.496 | 7.844 | 0.000 | 0.000 |
| `speculative_branch_prune` | `LRU` | 37.65% | 22.31% | 4.52% | 35.52% | 399.58 | 2897.78 | 12.180 | 78.383 | 7.844 | 0.000 | 0.000 |
| `speculative_branch_prune` | `LFU` | 37.54% | 22.47% | 4.47% | 35.52% | 405.56 | 2851.75 | 12.043 | 78.383 | 7.707 | 0.000 | 0.000 |
| `speculative_branch_prune` | `RadixLRU` | 38.75% | 21.79% | 3.94% | 35.52% | 349.66 | 2346.91 | 10.613 | 76.062 | 8.598 | 0.000 | 0.000 |
| `speculative_branch_prune` | `S3FIFO-Prefix` | 39.21% | 20.07% | 5.20% | 35.52% | 561.88 | 3593.52 | 13.996 | 83.016 | 5.027 | 0.000 | 0.000 |
| `speculative_branch_prune` | `PhaseGuard-KV` | 54.05% | 10.43% | 0.00% | 35.52% | 115.75 | 142.67 | 0.000 | 53.242 | 0.000 | 20.805 | 35.250 |
| `mixed_production_diurnal` | `FIFO` | 35.43% | 27.84% | 4.53% | 32.21% | 327.19 | 2144.60 | 10.348 | 57.941 | 4.980 | 0.000 | 0.000 |
| `mixed_production_diurnal` | `LRU` | 38.81% | 24.54% | 4.45% | 32.21% | 333.16 | 2323.45 | 10.176 | 57.910 | 4.840 | 0.000 | 0.000 |
| `mixed_production_diurnal` | `LFU` | 39.53% | 24.07% | 4.20% | 32.21% | 327.87 | 2227.27 | 9.590 | 57.297 | 4.867 | 0.000 | 0.000 |
| `mixed_production_diurnal` | `RadixLRU` | 42.14% | 21.20% | 4.46% | 32.21% | 326.01 | 2210.09 | 10.184 | 57.008 | 5.750 | 0.000 | 0.000 |
| `mixed_production_diurnal` | `S3FIFO-Prefix` | 42.93% | 20.37% | 4.50% | 32.21% | 388.03 | 2718.53 | 10.277 | 59.664 | 3.188 | 0.000 | 0.000 |
| `mixed_production_diurnal` | `PhaseGuard-KV` | 54.70% | 12.98% | 0.12% | 32.21% | 104.71 | 150.01 | 0.270 | 43.531 | 0.000 | 9.312 | 22.867 |

## 24-Run L1 Capacity Sweep (`mixed_production_diurnal`, L1 = 4 / 8 / 16 / 32 GiB Full Boundary Curve)

| L1 (GiB) | Policy | L1 Hit % | L2 Hit % | L3 Hit % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) | L3 Write (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `FIFO` | 22.76% | 38.55% | 6.48% | 563.02 | 3283.85 | 14.816 | 61.598 |
| 4 | `LRU` | 25.50% | 35.82% | 6.48% | 531.84 | 3294.23 | 14.805 | 61.598 |
| 4 | `LFU` | 26.66% | 34.66% | 6.48% | 531.04 | 3294.23 | 14.805 | 61.598 |
| 4 | `RadixLRU` | 30.70% | 30.34% | 6.75% | 516.27 | 3460.88 | 15.430 | 61.188 |
| 4 | `S3FIFO-Prefix` | 31.79% | 29.41% | 6.59% | 652.78 | 4012.54 | 15.062 | 63.922 |
| 4 | `PhaseGuard-KV` | 38.91% | 27.84% | 1.05% | 118.13 | 163.90 | 2.395 | 48.531 |
| 8 | `FIFO` | 35.43% | 27.84% | 4.53% | 327.19 | 2144.60 | 10.348 | 57.941 |
| 8 | `LRU` | 38.81% | 24.54% | 4.45% | 333.16 | 2323.45 | 10.176 | 57.910 |
| 8 | `LFU` | 39.53% | 24.07% | 4.20% | 327.87 | 2227.27 | 9.590 | 57.297 |
| 8 | `RadixLRU` | 42.14% | 21.20% | 4.46% | 326.01 | 2210.09 | 10.184 | 57.008 |
| 8 | `S3FIFO-Prefix` | 42.93% | 20.37% | 4.50% | 388.03 | 2718.53 | 10.277 | 59.664 |
| 8 | `PhaseGuard-KV` | 54.70% | 12.98% | 0.12% | 104.71 | 150.01 | 0.270 | 43.531 |
| 16 | `FIFO` | 51.42% | 14.82% | 1.56% | 153.66 | 293.67 | 3.566 | 46.402 |
| 16 | `LRU` | 55.78% | 11.16% | 0.86% | 119.54 | 153.00 | 1.965 | 45.602 |
| 16 | `LFU` | 56.82% | 10.24% | 0.73% | 120.39 | 159.67 | 1.676 | 45.883 |
| 16 | `RadixLRU` | 55.92% | 11.02% | 0.86% | 119.50 | 153.00 | 1.965 | 45.602 |
| 16 | `S3FIFO-Prefix` | 53.31% | 13.79% | 0.70% | 126.57 | 164.38 | 1.594 | 46.129 |
| 16 | `PhaseGuard-KV` | 66.82% | 0.85% | 0.12% | 100.57 | 145.00 | 0.270 | 35.531 |
| 32 | `FIFO` | 62.85% | 4.79% | 0.16% | 101.59 | 145.33 | 0.363 | 28.938 |
| 32 | `LRU` | 66.94% | 0.74% | 0.12% | 100.48 | 145.00 | 0.270 | 28.844 |
| 32 | `LFU` | 67.14% | 0.54% | 0.12% | 100.43 | 145.00 | 0.270 | 28.844 |
| 32 | `RadixLRU` | 66.94% | 0.74% | 0.12% | 100.48 | 145.00 | 0.270 | 28.844 |
| 32 | `S3FIFO-Prefix` | 66.59% | 1.09% | 0.12% | 100.58 | 145.00 | 0.270 | 28.844 |
| 32 | `PhaseGuard-KV` | 67.68% | 0.12% | 0.00% | 100.03 | 145.00 | 0.000 | 19.262 |

## Imperfect / Delayed / Dropped Lifecycle Signal Robustness Ablation (`PhaseGuard-KV`)

| Scenario | Regime | Signal Degradation | L1 Hit % | TTFT P95 (ms) | Ideal P95 (ms) | RadixLRU P95 (ms) | P95 vs RadixLRU | P95 Gain Retention | L3 Read (GiB) | Shed (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_emit_delay_150ms` | `mixed_production_diurnal` | TOOL_CALL_EMIT +150ms delay | 57.39% | 150.01 | 150.01 | 2210.09 | -93.21% | 100.00% | 0.270 | 9.312 |
| `tool_emit_delay_300ms` | `mixed_production_diurnal` | TOOL_CALL_EMIT +300ms delay | 58.22% | 150.01 | 150.01 | 2210.09 | -93.21% | 100.00% | 0.270 | 9.312 |
| `branch_pruned_drop_20pct` | `mixed_production_diurnal` | BRANCH_PRUNED 20% drop | 54.68% | 150.01 | 150.01 | 2210.09 | -93.21% | 100.00% | 0.539 | 7.359 |
| `prefetch_delay_25ms` | `mixed_production_diurnal` | PREFETCH_HINT +25ms delay | 52.03% | 147.42 | 150.01 | 2210.09 | -93.33% | 100.13% | 0.270 | 9.312 |
| `prefetch_drop_20pct` | `mixed_production_diurnal` | PREFETCH_HINT 20% drop | 53.18% | 150.01 | 150.01 | 2210.09 | -93.21% | 100.00% | 0.270 | 9.312 |
| `combined_degraded_20pct` | `mixed_production_diurnal` | Combined (+150ms tool / +25ms PF / 20% all-hook drop) | 51.42% | 150.48 | 150.01 | 2210.09 | -93.19% | 99.98% | 1.785 | 7.043 |
| `severe_hook_drop_50pct` | `mixed_production_diurnal` | Severe (+150ms tool / 50% all-hook drop) | 50.32% | 180.39 | 150.01 | 2210.09 | -91.84% | 98.53% | 3.098 | 5.695 |
| `extreme_hook_drop_70pct` | `mixed_production_diurnal` | Extreme (+300ms tool / 70% all-hook drop) | 46.00% | 550.77 | 150.01 | 2210.09 | -75.08% | 80.55% | 5.477 | 2.590 |
| `multi_turn_tool_emit_300ms` | `multi_turn_tool_loop` | multi_turn TOOL_CALL_EMIT +300ms delay | 50.73% | 137.33 | 137.33 | 2362.69 | -94.19% | 100.00% | 0.191 | 0.000 |
| `prune_branch_drop_20pct` | `speculative_branch_prune` | prune BRANCH_PRUNED 20% drop | 54.05% | 142.67 | 142.67 | 2346.91 | -93.92% | 100.00% | 0.000 | 15.922 |

## 6-Run Pathological Zero-Sharing Counterexample (`zero_sharing_random`)

| Policy | L1 Hit % | Total Prefix Hit % | Recomp % | TTFT Mean (ms) | TTFT P95 (ms) | L3 Read (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FIFO` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
| `LRU` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
| `LFU` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
| `RadixLRU` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
| `S3FIFO-Prefix` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
| `PhaseGuard-KV` | 0.00% | 0.00% | 100.00% | 174.15 | 242.67 | 0.000 |
