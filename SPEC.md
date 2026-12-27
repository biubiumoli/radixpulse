# RadixPulse Technical Specification (`SPEC.md`)

**Version**: 4.2.0 (SGLang Topic 3.2 `agentic-trace` + `ClosedLoopReplayer` + Pure-CPU `lru`/`slru`/`tlru`/`priority` + Installable `pyproject.toml`, Exact Full 2-Hop `2.188 GB/s` L3 Crossover, True Background Session Stratification, Live `vLLM` `PhaseGuardEvictor` Real-A100 Proof, & Unclamped Interactive Physics Workbench)
**License**: Apache-2.0
**Runtime Dependencies**: Python 3.11+ standard library only for the `radixpulse` package (`pip install -e .`; `pytest` optional for unit tests; `playwright` optional for frontend verification scripts in `scripts/`).

## 1. System Overview & SGLang Topic 3.2 Alignment

`RadixPulse` is a deterministic, pure-CPU offline Agentic KV-Cache trace toolkit, closed-loop replayer, and 3-tier memory hierarchy simulator (L1 GPU HBM -> L2 Host DRAM -> L3 NVMe SSD) engineered for **ModelScope AI Hackathon Tour 2027 — Direction 3 · Topic 3.2 (SGLang Community: Agentic Workload Trace Corpus, Closed-Loop Replayer & Offline KV-Cache Simulator)**.

It supports:
1. **SGLang `bench_serving` `agentic-trace` Compatibility & AgentX Weka Synthesis (`radixpulse/sglang_trace.py`)**: Bidirectional JSONL conversion compatible with SGLang's `agentic-trace` (`session_id`, `arrival_ts`, `tool_wait_ms`, `turns`, recorded `assistant` reply history), synthesizing missing `arrival_ts`, `tool_wait_ms`, and `session_id` fields deterministically for AgentX Weka ingestion.
2. **Closed-Loop Replayer (`ClosedLoopReplayer`)**: Dispatches turn `k+1` strictly after turn `k` completes plus `tool_wait_ms`, supporting `use_recorded_assistant_history=True` so the offline CPU simulator and a live SGLang server observe identical prefix tokens for `cached_tokens` / `sglang:cache_hit_rate` reconciliation (`<= 1.0 pp` MAE target, `<= 2.0 pp` pass, `<= 5.0 pp` max single-cell error).
3. **Pure-CPU Eviction Policies (`radixpulse/policies.py`)**: All four Topic 3.2 mandatory page-aligned Radix policies — `lru` (`RadixLRU`, leaf-priority Radix Attention approx.), `slru` (`SLRUPolicy`, probationary + protected segmented Radix LRU), `tlru` (`TLRUPolicy`, TTL/recency-weighted Radix LRU), and `priority` (`PriorityRadixPolicy`, priority-aware Radix LRU) — alongside flat baselines (`FIFO`, `LRU`, `LFU`), `S3FIFO-Prefix`, and the analytical session-FSM orchestrator **`PhaseGuard-KV`**.
4. **Live GPU Evictor Plugin (`radixpulse/vllm_evictor.py`)**: Pure-Python 6-method `vLLM 0.6.3.post1` `evictor_v2.Evictor` implementation validated on real NVIDIA A100-SXM4-40GB under 100% constrained KV-pool saturation, serving as Phase 1 silicon proof ahead of Phase 2 SGLang HiSim / `mem_cache` alignment.

## 2. Physical KV Geometry, Multi-Model Profiles & Real GPU Calibration (`RSI-010`)

`schema.py` defines exact KV byte formulas (explicitly accounting for **`2 (K,V)`** tensors on GQA models and single compressed latent vector on MLA) across three model profiles (`MODEL_PROFILES`) plus real A100-measured calibration (`results/hardware_profile_real_gpu.json`):

1. **`qwen25_32b_bf16` (Default Analytical Baseline)**: `2 (K,V) x 64L x 8 KV heads x 128d x 2B` = `262,144 B/tok` (`256 KiB/tok`, `4 MiB / 16-tok block`), `prefill = 12,000 tok/s`, `base_decode_step = 12.0 ms`, `L1` swept `4 / 8 / 16 / 32 GiB`, `L2 = 16 GiB` (`32 GB/s` Gen5 PCIe, `0.35 ms`), `L3 = 256 GiB` (`6 GB/s` NVMe, `1.80 ms`).
2. **`qwen25_7b_bf16`**: `2 (K,V) x 28L x 4 KV heads x 128d x 2B` = `57,344 B/tok` (`56 KiB/tok`, `896 KiB = 917,504 B / 16-tok block`), analytical baseline `prefill = 26,000 tok/s`, `base_decode_step = 6.5 ms`, iso-token wall `1.75 GiB` (`2,048` blocks).
3. **`mla_light_kv_high_recompute`**: MLA single compressed KV latent `60L x 576 latent x 2B` = `69,120 B/tok` (`67.5 KiB/tok`, `1,080 KiB / 16-tok block`; no `x 2` factor because MLA caches one joint latent vector per layer), `prefill = 16,000 tok/s`, `base_decode_step = 10.0 ms`, `prefill_recompute_multiplier = 1.65` (effective recompute rate `9,697 tok/s`), iso-token wall `2.11 GiB` (`2,048` blocks).
4. **Real NVIDIA A100-40GB Measured Profile (`results/hardware_profile_real_gpu.json`)**: Measured on Vertex AI Spot `a2-highgpu-1g` (`Qwen/Qwen2.5-7B-Instruct` BF16, `vLLM 0.6.3.post1`, `150 GB pd-ssd`): PCIe H2D `12.34 GB/s` (`0.0175 ms`), D2H `13.18 GB/s` (`0.0110 ms`), `pd-ssd` seq read `0.331 GB/s` (`0.3276 ms` 4K p50), cold prefill `19,076.2 tok/s`, batch-1 decode ITL `25.56 ms`, in-process engine overhead `0.36 ms`, concurrent H2D DMA -> decode interference `+3.19%`.

All trace generators in `traces.py` read `prefill_tokens_per_s`, `base_decode_step_ms`, and `block_size_tokens` directly from `HardwareConfig` and support `tool_wait_scale` (`0.2x` FastSearch, `1.0x` SWE, `3.0x` SlowHuman).

### Strict Input Validation (`RSI-010`)
All numerical fields in `HardwareConfig`, `SignalNoiseConfig`, and `TraceEvent` (including optional `priority: int` and `ttl_ms: float | None`) enforce `math.isfinite(x)` and explicit domain bounds (`> 0` for bandwidths/prefill/multiplier/ttl, `>= 0` for overheads/engine overhead/delays/timestamps, `[0.0, 1.0]` for probabilities). Invalid values fail closed with `ValueError`.

## 3. Canonical Prefix-Keyed Radix Addressing, 2-Hop Physics & Exact L3 Crossover

- **Chained Prefix Keys**: `prefix_key[i] = sha256(f"{prefix_key[i-1]}|{block_ids[i]}").hexdigest()[:20]`; longest contiguous match across `L1 U L2 U L3` stops at the first total miss and recomputes the suffix.
- **Exclusive 3-Tier Storage & Byte Conservation**: Every `prefix_key` resides in at most one active tier; every step verifies `0 <= used_bytes == len(blocks) * block_bytes <= capacity_bytes`, zero refcount leaks, bounded `_l3_persisted` residency ledger (`resident_in_l3` clean-block zero-rewrite), and Radix parent-above-child monotonicity.
- **2-Hop L3 Read Path & Source-Tagged Interval Bus Scheduler (`_BusChannel`)**:
  - Three independent buses (`pcie_h2d`, `pcie_d2h`, `nvme`) schedule non-overlapping `[start, end, source]` intervals (`source` in `{"demand_l2", "demand_l3_hop2", "prefetch", "evict_l1_l2", "demand_l3_hop1", "evict_l2_l3"}`).
  - L3 hits chain Hop 1 (`nvme`) -> Hop 2 (`pcie_h2d`) with unified per-block `ready_ms` barriers and incremental per-block decode readiness.
  - Every `demand_l2` / `demand_l3_hop2` transfer on `pcie_h2d` compares its actual start time against a counterfactual schedule excluding `"prefetch"` intervals to attribute exact `demand_stall_attributed_to_prefetch_ms`.
- **Optional Chunked Prefill Overlap (`chunked_prefill_overlap: bool`)**: When enabled, models pipelined DMA/compute overlap (`max(kv_ready_wait_ms, prefill_ms)`) alongside the conservative serial default (`kv_ready_wait_ms + prefill_ms`).
- **Exact Full 2-Hop L3 Compute-vs-Fetch Crossover (`HardwareConfig.l3_breakeven_bw_gb_s`)**:
  - Full 2-hop block fetch latency is `t_fetch(B) = l3_overhead_ms + (block_bytes / 1e9) / B * 1000 + l2_blk_ms`, compared strictly against `t_recompute = (block_tokens / prefill_tokens_per_s) * 1000 * prefill_recompute_multiplier`.
  - Solving `t_fetch(B*) == t_recompute` yields the exact break-even L3 bandwidth:
    `B* = (block_bytes / 1e9 * 1000) / (t_recompute - l3_overhead_ms - l2_blk_ms)` (returning `math.inf` if `t_recompute <= l3_overhead_ms + l2_blk_ms`).
  - **Real A100 7B (`917,504 B`, `t_recompute = 0.8387 ms`, `l2_blk = 0.0918 ms`, `l3_ov = 0.3276 ms`)**: **`B* = 2.188 GB/s`** (amortized zero-overhead 2-hop lower bound: `1.200 GB/s`). At `1.50 GB/s`, `t_fetch = 1.031 ms > 0.839 ms`, strictly inverted! On measured `0.331 GB/s` GCP `pd-ssd` (`3.189 ms/block`, `3.8x` slower than recompute), bypassing L3 (`l3 = 0`) eliminates severe latency inversion (`34,155 -> 162.07 ms` `RadixLRU`, `10,661 -> 114.83 ms` `PhaseGuard-KV`, `-29.15%`).
  - **Interactive Sandbox Profiles (`l2_ov = 0.02 ms`, `l3_ov = 0.35 ms`)**: `Qwen2.5-32B` `B* = 5.040 GB/s` (amortized zero-overhead `3.489 GB/s`; unamortized single-block default `1.80 ms` exceeds `1.333 ms` recompute -> `inf`), `MLA Light-KV` `B* = 0.888 GB/s` (amortized zero-overhead `0.685 GB/s`).

## 4. Pure-CPU Eviction Policies & Analytical `PhaseGuard-KV` (`policies.py`)

`policies.py` provides:
- **SGLang T3.2 4 Mandatory Policies**:
  - `lru` (`RadixLRU`): Leaf-priority Radix Attention LRU approximation.
  - `slru` (`SLRUPolicy`): Leaf-first Segmented Radix LRU splitting each tier into probationary (`~40%`) and protected (`~60%`) segments, promoting blocks on second hit to shield reusable prefixes from one-shot scan floods.
  - `tlru` (`TLRUPolicy`): Leaf-first Time-aware / TTL-weighted Radix LRU prioritizing expired leaves (`now_ms >= inserted_ms + ttl_ms`) before falling back to LRU among live leaves.
  - `priority` (`PriorityRadixPolicy`): Leaf-first Priority-aware Radix LRU protecting higher-priority session leaves (`TraceEvent.priority`, with tie-breaking by LRU recency).
- **Analytical Adaptive `PhaseGuard-KV` (No Static Capacity/Duration Magic Constants)**:
  1. **Marginal Value Density & Compute-vs-Fetch Admission**: `saved(b) = min(fetch_cost(b), recompute_cost(b))`, `density(b) = P(resume) * saved(b) / (block_mib * tau_s)`.
  2. **Online Shadow Price $\lambda_{L1}$ & Dynamic Pin Budget**: Multiplicative dual update on step reloads paired with `pin_budget = max(0, L1_cap - decode_reserve - prefetch_reserve)`.
  3. **Per-Tool-Class Online Wait Residual Quantile $Q_\rho$**: Online empirical residuals per tool wait bucket (`pin_until = now + Q_rho(tau_hat)`).
  4. **Three-Gate Prefetch Controller**: Gates async `L2 -> L1` DMA on (1) unbiased Laplace-smoothed waste-adjusted value admission, (2) H2D queue backpressure, and (3) physical transfer deadline.
  5. **Live-Reader Trunk Density**: `live_children * saved(b) / block_mib` decaying naturally as child subagents complete.

## 5. Honest Cost, Stratified Background Metrics & Side-Effect Telemetry (`simulator.py`, `benchmark.py`)

In `v4.2`, offline metric stratification strictly isolates **true background / non-agentic sessions** (excluding every session that participates in `TOOL_CALL_EMIT`, `SUBAGENT_FANOUT`, `BRANCH_PRUNED`, or has `parent_session_id is not None`, so pre-tool Turn-0 of SWE/ToT/Fanout agents never contaminates background metrics, while online policy execution remains 100% strictly causal). Every simulation run exports:
- `background_step_count`: Count of pure non-agentic background steps.
- `non_pinned_l1_hit_rate`: True background L1 hit rate across `background_step_count` requests (`0.00%` on unique single-turn scans; `32.37% -> 33.08%` on `rag_shared_corpus`, `17.65% -> 19.04%` on `mixed_production_diurnal`).
- `background_ttft_mean_ms` & `background_ttft_p95_ms`: True background TTFT mean and P95 (`121.73 / 138.67 ms` identical on `multi_turn_tool_loop`; `200.33 -> 173.99 ms` on `mixed_production_diurnal`).
- `live_evictions`, `demand_stall_attributed_to_prefetch_ms`, `shed_reuse_recompute_bytes`, and `policy_diagnostics`.

## 6. Reproducible Benchmark Suite (`214` Invocations / `189` Summary Records) & Verification Gate (`125` Tests)

`python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants` executes **`214` simulation invocations** producing **`189` JSON summary records**:
1. **78 Core Per-Step Verified Invocations (`78` records)**: `30` primary ablation (`L1 = 8 GiB`) + `24` L1 capacity sweep (`4/8/16/32 GiB`) + `6` `zero_sharing_random` sanity + `5` Mooncake FAST'25 schema self-roundtrip + `3` paired `hooks-off` + `10` imperfect-signal robustness.
2. **30 Cross-Model & Cross-Agent Generalization Invocations (`10` summary rows)**: `10` model/agent/storage cells x `3` policies across `32B`, `7B`, and `MLA`.
3. **81 Offline Pareto Grid Invocations (`81` grid records)**: `3` regimes x `27` static `(pin_ratio, prefetch_ratio, pin_mult)` combinations.
4. **10 Chunked Prefill Overlap Invocations (`5` comparison rows)**: `5` regimes x `2` policies.
5. **15 SGLang Topic 3.2 Closed-Loop Policy Matrix Invocations (`15` rows)**: `3` capacities (`4 / 8 / 16 GiB`) x `5` policies (`lru`, `slru`, `tlru`, `priority`, `PhaseGuard-KV`) replayed via `ClosedLoopReplayer(use_recorded_assistant_history=True)` on `results/sglang_agentic_trace_sample.jsonl` (`149` sessions, `286` turns, `936,240` prompt tokens).
6. **Verification Suite (`tests/test_radixpulse.py`, `125` Tests)**:
   - Fast suite (`pytest -ra -m "not slow"`): **`124 / 124 PASS`** (covering unit, algebra, analytical `PhaseGuard-KV`, cross-model, Pareto, immutable-L3, 2-hop, interval-bus, causal-mutation, imperfect-signal, adapter, 15 `vLLM` `PhaseGuardEvictor` tests, and 9 `v4.2` tests for exact `2.188 GB/s` 2-hop crossover, stratified background metrics, `slru`/`tlru`/`priority` policies, `sglang_trace` AgentX Weka adapter, `ClosedLoopReplayer`, and hit-rate reconciliation).
   - Full suite (`pytest -ra tests/test_radixpulse.py`, incl. `@pytest.mark.slow` end-to-end benchmark CLI): **`125 / 125 PASS`**.
