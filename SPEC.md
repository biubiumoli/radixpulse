# RadixPulse Technical Specification (`SPEC.md`)

**Version**: 4.0.0 (Live `vLLM 0.6.3.post1` `PhaseGuardEvictor` Module + Real NVIDIA A100-40GB 100% KV-Pool Saturation Eviction Proof, Analytical Adaptive `PhaseGuard-KV`, Cross-Model Generalization, Honest Side-Effect Attribution, & Redesigned 4-Tab Interactive Physics Workbench)  
**License**: Apache-2.0  
**Runtime Dependencies**: Python 3.11+ standard library only for the `radixpulse` package (`pytest` for unit tests; `playwright` optional for frontend verification scripts in `scripts/`).

## 1. System Overview

`RadixPulse` is a deterministic, offline Agentic KV-Cache trace corpus, open-format replayer, and 3-tier memory hierarchy simulator (L1 GPU HBM -> L2 Host DRAM -> L3 NVMe SSD) comparing flat baselines (`FIFO`, `LRU`, `LFU`), `RadixLRU` (**Leaf-Priority Radix Attention approx.**), `S3FIFO-Prefix`, and the analytical session-FSM orchestrator **`PhaseGuard-KV v3`**.

## 2. Physical KV Geometry, Multi-Model Profiles & Real GPU Calibration (`RSI-010`)

`schema.py` defines exact KV byte formulas across three distinct model profiles (`MODEL_PROFILES`) plus real A100-measured calibration (`results/hardware_profile_real_gpu.json`):

1. **`qwen25_32b_bf16` (Default Analytical Baseline)**: `64L x 8 KV heads x 128d x 2B` = `262,144 B/tok` (`256 KiB/tok`, `4 MiB / 16-tok block`), `prefill = 12,000 tok/s`, `base_decode_step = 12.0 ms`, `L1` swept `4 / 8 / 16 / 32 GiB`, `L2 = 16 GiB` (`32 GB/s` Gen5 PCIe, `0.35 ms`), `L3 = 256 GiB` (`6 GB/s` NVMe, `1.80 ms`).
2. **`qwen25_7b_bf16`**: `28L x 4 KV heads x 128d x 2B` = `57,344 B/tok` (`56 KiB/tok`, `896 KiB / 16-tok block`), analytical baseline `prefill = 26,000 tok/s`, `base_decode_step = 6.5 ms`, iso-token wall `1.75 GiB` (`2,048` blocks).
3. **`mla_light_kv_high_recompute`**: MLA compressed latent KV `60L x 576 latent x 2B` = `69,120 B/tok` (`67.5 KiB/tok`, `1,080 KiB / 16-tok block`), `prefill = 16,000 tok/s`, `base_decode_step = 10.0 ms`, `prefill_recompute_multiplier = 1.65` (effective recompute rate `9,697 tok/s`), iso-token wall `2.11 GiB` (`2,048` blocks).
4. **Real NVIDIA A100-40GB Measured Profile (`results/hardware_profile_real_gpu.json`)**: Measured on Vertex AI Spot `a2-highgpu-1g` (`Qwen/Qwen2.5-7B-Instruct` BF16, `vLLM 0.6.3.post1`, `150 GB pd-ssd`): PCIe H2D `12.34 GB/s` (`0.0175 ms`), D2H `13.18 GB/s` (`0.0110 ms`), `pd-ssd` seq read `0.331 GB/s` (`0.3276 ms` 4K p50), cold prefill `19,076.2 tok/s`, batch-1 decode ITL `25.56 ms`, in-process engine overhead `0.36 ms`, concurrent H2D DMA -> decode interference `+3.19%`.

All trace generators in `traces.py` read `prefill_tokens_per_s`, `base_decode_step_ms`, and `block_size_tokens` directly from `HardwareConfig` (eliminating hardcoded `12,000` / `12.0 ms` timestamp coupling) and support `tool_wait_scale` (`0.2x` FastSearch, `1.0x` SWE, `3.0x` SlowHuman).

### Strict Input Validation (`RSI-010`)
All numerical fields in `HardwareConfig`, `SignalNoiseConfig`, and `TraceEvent` enforce `math.isfinite(x)` and explicit domain bounds (`> 0` for bandwidths/prefill/multiplier, `>= 0` for overheads/engine overhead/delays/timestamps, `[0.0, 1.0]` for probabilities). Invalid values fail closed with `ValueError`.

## 3. Canonical Prefix-Keyed Radix Addressing & 3-Tier Bus Physics

- **Chained Prefix Keys**: `prefix_key[i] = sha256(f"{prefix_key[i-1]}|{block_ids[i]}").hexdigest()[:20]`; longest contiguous match across `L1 U L2 U L3` stops at the first total miss and recomputes the suffix.
- **Exclusive 3-Tier Storage & Byte Conservation**: Every `prefix_key` resides in at most one active tier; every step verifies `0 <= used_bytes == len(blocks) * block_bytes <= capacity_bytes`, zero refcount leaks, bounded `_l3_persisted` residency ledger (`resident_in_l3` clean-block zero-rewrite), and Radix parent-above-child monotonicity.
- **2-Hop L3 Read Path & Source-Tagged Interval Bus Scheduler (`_BusChannel`)**:
  - Three independent buses (`pcie_h2d`, `pcie_d2h`, `nvme`) schedule non-overlapping `[start, end, source]` intervals (`source` in `{"demand_l2", "demand_l3_hop2", "prefetch", "evict_l1_l2", "demand_l3_hop1", "evict_l2_l3"}`).
  - L3 hits chain Hop 1 (`nvme`) -> Hop 2 (`pcie_h2d`) with unified per-block `ready_ms` barriers and incremental per-block decode readiness.
  - Every `demand_l2` / `demand_l3_hop2` transfer on `pcie_h2d` compares its actual start time against a counterfactual schedule excluding `"prefetch"` intervals to attribute exact `demand_stall_attributed_to_prefetch_ms`.
- **Optional Chunked Prefill Overlap (`chunked_prefill_overlap: bool`)**: When enabled, models pipelined DMA/compute overlap (`max(kv_ready_wait_ms, prefill_ms)`) alongside the conservative serial default (`kv_ready_wait_ms + prefill_ms`).
- **First-Principles L3 Compute-vs-Fetch Boundary**: L3 storage offloading is physically profitable iff `l3_bw > (kv_bytes_per_token * prefill_tokens_per_s) / prefill_recompute_multiplier` (`1.094 GB/s` for 7B on A100 [`1.0x`], `3.146 GB/s` for 32B analytical [`1.0x`], `0.670 GB/s` for MLA [`69,120 B/tok`, `16,000 tok/s`, `1.65x` recompute multiplier; `1.106 GB/s` before the `1.65x` multiplier]). Below this threshold (e.g., `0.331 GB/s` GCP `pd-ssd` for 7B), bypassing L3 (`l3_ssd_capacity_bytes = 0`) eliminates severe latency inversion (`34,155 -> 162.07 ms` `RadixLRU`, `10,661 -> 114.83 ms` `PhaseGuard-KV v3`).

## 4. Analytical Adaptive `PhaseGuard-KV v3` Policy (`policies.py`)

`policies.py` was deduplicated (`1,185 -> 1,002 LOC`, `-15.4%`) by merging `FIFO`/`LRU` into `_FlatQueuePolicy`, unifying `RadixLRU` and `S3FIFO-Prefix`, consolidating four duplicated `_evict_*` loops into `_evict_from_queue(..., is_protected=...)`, and making `get_pinned_l1_bytes()` / `pinned_l1_keys()` pure read-only with explicit `on_tick(now_ms)` expiry sweeps.

`PhaseGuard-KV v3` eliminates static capacity/duration magic constants (retaining only standard online control hyperparameters such as multiplicative step size, EWMA decay, and Laplace smoothing) via five analytical controllers:

1. **Marginal Value Density & Compute-vs-Fetch Admission**:
   - `saved_l2(b) = min(block_l2_fetch_ms, block_recompute_ms)`, `saved_l3(b) = min(block_l3_fetch_ms, block_recompute_ms)`.
   - `density(b) = P(resume) * saved(b) / (block_mib * tau_s)` (units: `ms / (MiB * s)`).
2. **Online Shadow Price $\lambda_{L1}$ & Dynamic Pin Budget**:
   - Replaces static `MAX_PIN_RATIO = 0.50` with `pin_budget = max(0, L1_cap - decode_reserve - prefetch_reserve)` (verified dynamically in `simulator.verify_invariants` via `policy.get_pin_budget_bytes(now_ms)`).
   - Updates $\lambda_{L1}$ multiplicatively at the **step level** (`on_step_reloaded`) comparing evicted-vs-protected marginal value; admits/preempts pins whenever `density(b) >= lambda_l1` and within dynamic budget.
3. **Per-Tool-Class Online Wait Residual Quantile $Q_\rho$**:
   - Replaces static `MAX_PIN_DURATION_MS = 6000.0` and `PIN_PRIOR_MULTIPLIER = 1.5` with online empirical residuals per tool wait bucket (`pin_until = now + Q_rho(tau_hat)`).
4. **Three-Gate Prefetch Controller**:
   - Replaces static `MAX_PREFETCH_L1_RATIO = 0.25` with:
     - **Gate 1 (Value / Waste Admission)**: Unbiased Laplace-smoothed cumulative waste rate `wasted / (consumed + wasted + 64)` gates prefetch profitability against `saved_l2(b)` vs L1 displacement cost.
     - **Gate 2 (H2D Backpressure)**: Caps queued prefetch backlog so demand reads are not starved.
     - **Gate 3 (Physical Deadline)**: Admits prefetch only if `now + h2d_overhead + bytes/bw + h2d_backlog <= resume_ts`.
5. **Live-Reader Trunk Density**:
   - Replaces static `24` cap and manual `-1` decrements with `live_children * saved(b) / block_mib` decaying naturally as child subagents complete.

## 5. Honest Cost & Side-Effect Telemetry (`simulator.py`, `benchmark.py`)

Every simulation run now exports:
- `non_pinned_l1_hit_rate`: L1 hit rate restricted strictly to co-located non-tool / unpinned requests (verifying whether soft-pinning starves bystanders).
- `live_evictions`: Count of L1 evictions of blocks later re-read (`L2/L3` miss caused by premature L1 ejection).
- `demand_stall_attributed_to_prefetch_ms`: Exact extra PCIe H2D wait imposed on demand reads by active `"prefetch"` intervals.
- `shed_reuse_recompute_bytes`: Bytes recomputed due to a pruned/shed block being requested again later (`0.000 GiB` across all verified runs).
- `policy_diagnostics`: Online $\lambda_{L1}$, $\lambda_{\text{ref}}$, $Q_\rho$, EWMA L1 turnover, online prefetch waste rate, dynamic pin budget ratio, and per-block `saved_l2` / `saved_l3`.

## 6. Reproducible Benchmark Suite (`199` Invocations / `174` Summary Records) & Verification Gate (`116` Tests)

`python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants` executes **`199` simulation invocations** producing **`174` JSON summary records**:
1. **78 Core Per-Step Verified Invocations (`78` records)**: `30` primary ablation (`L1 = 8 GiB`) + `24` L1 capacity sweep (`4/8/16/32 GiB`) + `6` `zero_sharing_random` sanity + `5` Mooncake FAST'25 schema self-roundtrip + `3` paired `hooks-off` + `10` imperfect-signal robustness (`results/imperfect_signal_ablation.csv`).
2. **30 Cross-Model & Cross-Agent Generalization Invocations (`10` summary rows)**: `10` model/agent/storage cells × `3` policies (`RadixLRU`, `S3FIFO-Prefix`, `PhaseGuard-KV v3`) across `32B`, `7B`, and `MLA`.
3. **81 Offline Pareto Grid Invocations (`81` grid records)**: `3` regimes × `27` static `(pin_ratio, prefetch_ratio, pin_mult)` combinations proving adaptive `PhaseGuard-KV v3` stays within `+0.00 / +0.93 / +3.35 ms` of the best static oracle.
4. **10 Chunked Prefill Overlap Invocations (`5` comparison rows)**: `5` regimes × `2` policies (`RadixLRU` vs `PhaseGuard-KV v3`).
5. **Verification Suite (`tests/test_radixpulse.py`, `116` Tests)**:
   - Unit, per-step invariant & `vLLM` evictor suite: `pytest -ra -m "not slow" tests/test_radixpulse.py` (`115 / 115 PASS`, ~5 min, including 15 dedicated `PhaseGuardEvictor` contract, state-machine invariant & local 3-stage victim-replay tests).
   - Full suite (incl. `@pytest.mark.slow` `test_cli_benchmark_end_to_end_and_output_schemas`): `pytest -ra tests/test_radixpulse.py` (`116 / 116 PASS`, ~11 min).
6. **Real NVIDIA A100-40GB Evidence & Reproduction**:
   - Hardware calibration out-of-the-box: `python3 scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json`.
   - Live `vLLM 0.6.3.post1` 100% KV-pool eviction proof: `radixpulse/vllm_evictor.py`, `scripts/real_gpu_eviction_runner.py`, `results/raw/real_gpu_eviction_v4_raw.json`, `results/real_gpu_eviction.json` (balanced 4-run A100 proof: `Stock LRUEvictor` `1,200/1,200` agent blocks evicted, `0.00%` hit, `188.3 ms` resume P95 vs `PhaseGuardEvictor` `0/1,200` evicted, `22.66%` exact hit, `51.7 ms` resume P95 `-72.52%`, filler P95 `-2.68%`).

### `v4.0.0` Product & Real-GPU Proof Notes
Added pure-Python `radixpulse/vllm_evictor.py` implementing the exact 6-method `vLLM 0.6.3.post1` `evictor_v2.Evictor` contract with pre-boot `make_evictor` injection, validated head-to-head on real Vertex AI Spot NVIDIA A100-40GB under 100% constrained KV-pool saturation (`num_gpu_blocks_override=2048` = `1.750 GiB`, `-72.52%` agent-resume P95, `-76.78%` P50, `+22.66 pp` exact prefix hit rate, zero filler penalty), and redesigned `web/` into a 4-tab progressive-disclosure interactive physics workbench (`RSI-UX-01`) with live L3 inversion dual-curve sandbox and dramatic crisis-first landing frame.
