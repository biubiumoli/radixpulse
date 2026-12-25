# RadixPulse Technical Specification (`SPEC.md`)

**Version**: 2.1.0 (Immutable `resident_in_l3` Zero-Rewrite, 2-Hop L3 Read Path, Interval Bus Scheduling, Imperfect-Signal Robustness Ablation & Non-Fabricating Open-Trace Adapters)  
**License**: Apache-2.0  
**Runtime Dependencies**: Python 3.11+ standard library only for the `radixpulse` package (`pytest` for unit tests; `playwright` optional for frontend verification scripts in `scripts/`).

## 1. System Overview

`RadixPulse` is a deterministic, offline Agentic KV-Cache trace corpus, replayer, and 3-tier memory hierarchy simulator (L1 GPU HBM -> L2 Host DRAM -> L3 NVMe SSD) comparing flat baselines (`FIFO`, `LRU`, `LFU`), a `RadixLRU` baseline (**Leaf-Priority Radix Attention approx.**), `S3FIFO-Prefix`, and a strictly causal session-FSM orchestrator policy (`PhaseGuard-KV`).

## 2. Physical KV Geometry & Assumed Baseline Hardware Parameters (`RSI-010`)

Reference LLM KV geometry: **Qwen2.5-32B-Instruct** (BF16 KV cache, exact architectural formula):
- `num_hidden_layers = 64`
- `num_key_value_heads = 8` (GQA 5:1; `num_attention_heads = 40`)
- `head_dim = 128` (`hidden_size = 5120`)
- `kv_dtype_bytes = 2` (BF16)
- `kv_bytes_per_token = 2 * num_hidden_layers * num_key_value_heads * head_dim * kv_dtype_bytes = 262_144` bytes/token (exact `256 KiB/token`)
- `block_size_tokens = 16` tokens/block
- `kv_bytes_per_block = block_size_tokens * kv_bytes_per_token = 4_194_304` bytes/block (exact `4 MiB/block`)

Default 3-tier hardware profile (`HardwareConfig` — **assumed baseline calibration parameters, uncalibrated to live physical GPU hardware**; physical GPU cluster calibration against SGLang/vLLM/Mooncake is planned for Phase 2):
- `block_size_tokens: int = 16` (must be integer `>= 1`)
- `kv_bytes_per_token: int = 262_144` (must be integer `>= 1`)
- `l1_hbm_capacity_bytes: int = 8 * 1024**3` (`8 GiB` = `2,048` blocks = `32,768` tokens capacity-wall slice; full boundary sweep: `4, 8, 16, 32 GiB`)
- `l2_dram_capacity_bytes: int = 16 * 1024**3` (`16 GiB` = `4,096` blocks = `65,536` tokens)
- `l3_ssd_capacity_bytes: int = 256 * 1024**3` (`256 GiB` = `65,536` blocks = `1,048,576` tokens)
- `l2_pcie_bw_bytes_per_s: float = 32e9` (`32 GB/s` assumed full-duplex PCIe Gen5 x16 pinned DMA per direction)
- `l3_nvme_bw_bytes_per_s: float = 6e9` (`6 GB/s` assumed single-NVMe sequential/burst throughput)
- `l2_access_overhead_ms: float = 0.35` (ms assumed fixed DMA setup overhead per L2 transfer burst)
- `l3_access_overhead_ms: float = 1.80` (ms assumed fixed NVMe lookup/queue overhead per L3 transfer burst)
- `prefill_tokens_per_s: float = 12_000.0` (tokens/s assumed BF16 prefill throughput on a single H100/H800-class slice)
- `base_decode_step_ms: float = 12.0` (ms assumed fixed scheduler + decode step interval)

### Strict Input Validation (`RSI-010`)
All numerical fields in `HardwareConfig`, `SignalNoiseConfig`, and `TraceEvent` MUST validate:
- Float parameters: `math.isfinite(x)` and explicit domain bounds (`> 0` for bandwidths, prefill throughput, capacities; `>= 0` for overheads, delays, timestamps; `[0.0, 1.0]` for signal drop probabilities).
- Integer parameters: `isinstance(x, int) and not isinstance(x, bool)` and domain bounds (`block_size_tokens >= 1`, `kv_bytes_per_token >= 1`, `capacity_bytes >= kv_bytes_per_block` for L1, `>= 0` for L2/L3).
- Any `NaN`, `Inf`, `-Inf`, negative value, out-of-range probability, or request whose total block bytes exceed `l1_hbm_capacity_bytes` MUST raise `ValueError` explicitly (fail-closed, zero silent clamping).

## 3. Canonical Prefix-Keyed Radix Addressing & Transformer Causality

Transformer attention KV states for block $i$ depend causally on all preceding blocks $0 \dots i-1$.
Every block token chunk identifier `chunk_id` in a request's `block_ids: list[str]` is converted deterministically into a **chained prefix key**:
- `prefix_key[0] = sha256(f"ROOT|{block_ids[0]}").hexdigest()[:20]`
- `prefix_key[i] = sha256(f"{prefix_key[i-1]}|{block_ids[i]}").hexdigest()[:20]`

Two requests share block $i$ if and only if their entire prefix `block_ids[0..i]` is identical.

### Longest Contiguous Prefix Match Across Tiers (`L1 U L2 U L3`)
When an inference event (`LLM_STEP`) arrives with prefix keys `K = [k_0, k_1, ..., k_{m-1}]`:
1. Scan $i = 0 \dots m-1$ sequentially:
   - If `k_i` is in L1: classify as **L1 hit** (`l1_hit_blocks += 1`).
   - Else if `k_i` is in L2: classify as **L2 hit** (`l2_hit_blocks += 1`).
   - Else if `k_i` is in L3: classify as **L3 hit** (`l3_hit_blocks += 1`).
   - Else (absent from all 3 tiers): **STOP contiguous prefix match** at `first_miss = i`. All remaining blocks `i .. m-1` MUST be recomputed via GPU prefill (`recompute_blocks = m - first_miss`).
2. Uncached prompt tokens are `uncached_tokens = prompt_tokens - matched_prefix_tokens`, where `matched_prefix_tokens = min(prompt_tokens, (l1_hit_blocks + l2_hit_blocks + l3_hit_blocks) * block_size_tokens)`.
3. After execution, any newly generated output KV blocks (`output_block_ids`) are materialized into L1 along the same causal prefix chain.

## 4. Exclusive 3-Tier Storage, Immutable L3 Residency & 2-Hop Bus Physics

The simulator maintains an **exclusive** active 3-tier block placement paired with a bounded physical L3 SSD persistence ledger:
1. **Tier Exclusivity**: At every instant, any `prefix_key` resides in AT MOST ONE active tier of `{L1, L2, L3}`.
2. **Strict Byte Conservation**: At every event step $t$ and for every tier $T \in \{L1, L2, L3\}$:
   `0 <= T.used_bytes == len(T.blocks) * kv_bytes_per_block <= T.capacity_bytes`.
3. **Immutable Content-Addressed L3 Clean-Block Residency (`BlockRecord.resident_in_l3`)**:
   - KV blocks are immutable content-addressed artifacts keyed by chained SHA-256 `prefix_key`. Once written to L3 (or read from L3), `rec.resident_in_l3 = True` and the block is tracked in a bounded physical SSD residency ledger (`len(_l3_persisted) <= l3_capacity_blocks`).
   - If a clean block (`rec.resident_in_l3 == True`) is later demoted `L2 -> L3` (or `L1 -> L3` when `L2 == 0`), the simulator performs a **metadata-only relink**: it increments `l3_clean_relink_bytes`, skips `l3_write_bytes`, and strictly skips NVMe writeback bus queuing.
   - If a block is evicted out of L3 SSD, overwritten due to physical `l3_capacity_blocks` saturation, or discarded via `BRANCH_PRUNED`, its L3 persistence marker is cleared (`resident_in_l3 = False`).
4. **Reference Count Zero-Leak**:
   - During execution of an `LLM_STEP`, all blocks belonging to that request's active sequence (`K` plus `output_keys`) hold `ref_count >= 1` so an active request can NEVER evict its own prefix blocks while running.
   - Immediately upon step completion, `ref_count` is decremented back; at simulation completion, `sum(b.ref_count for b in all_blocks) == 0` MUST hold strictly.
5. **Physical Latency, 2-Hop L3 Read Path & Non-Overlapping Interval Bus Scheduling**:
   - **Three Physical Bus Channels (`_BusChannel`)**:
     - `pcie_h2d`: full-duplex PCIe Gen5 Host-to-Device (`32 GB/s`, `0.35 ms` overhead) serving `L2 -> L1` demand reads, async `PREFETCH_HINT` promotions, and **Hop 2** of L3 reloads.
     - `pcie_d2h`: independent full-duplex PCIe Gen5 Device-to-Host (`32 GB/s`, `0.35 ms` overhead) serving `L1 -> L2` evictions.
     - `nvme`: shared NVMe SSD channel (`6 GB/s`, `1.80 ms` overhead) serving **Hop 1** of L3 demand reads AND new (`resident_in_l3 == False`) `L2 -> L3` writebacks.
   - **2-Hop L3 Read Path (`NVMe -> Host DRAM -> PCIe H2D -> GPU HBM`)**:
     When an `LLM_STEP` hits `l3_fetch_bytes > 0` in L3:
     1. Hop 1 schedules `nvme_xfer = l3_access_overhead_ms + (l3_fetch_bytes / 6e9) * 1000` on `nvme` starting no earlier than `max(now_ms, max_l3_dep_ms)` -> `nvme_done_ms`.
     2. Hop 2 causally chains `h2d_xfer = l2_access_overhead_ms + (l3_fetch_bytes / 32e9) * 1000` on `pcie_h2d` starting no earlier than `nvme_done_ms` -> `l3_done_ms`.
     3. Promoted L3 blocks set `ready_ms = l3_done_ms` (`ready_source = "l3_promote"`), so concurrent readers arriving during either Hop 1 or Hop 2 strictly wait until `l3_done_ms`.
   - **Strict Non-Overlapping Interval Scheduling**: Each bus maintains a sorted list of active busy intervals `[start, end)` and places each new transfer `(now_ms, dep_ready_ms, duration_ms)` into the earliest non-overlapping slot `>= max(now_ms, dep_ready_ms)`. This guarantees zero illegal bus overlap while preventing phantom head-of-line idle blocking when a future-dependent transfer (e.g., Hop 2 of a queued L3 read) is scheduled ahead of an otherwise-idle bus window.
   - **Total Request TTFT & Per-Block Incremental Decode Readiness**:
     - `kv_ready_wait_ms = max(l2_stall_ms, l3_stall_ms, inflight_prefill_wait_ms)`
     - `prefill_ms = (uncached_tokens / prefill_tokens_per_s) * 1000.0`
     - `ttft_ms = base_decode_step_ms + kv_ready_wait_ms + prefill_ms`
     - Recomputed prompt blocks set `ready_ms = timestamp_ms + kv_ready_wait_ms + prefill_ms`.
     - Generated output KV block $k$ ($0$-indexed) becomes readable incrementally at:
       `output_block_ready_ms[k] = timestamp_ms + ttft_ms + (min(output_tokens, (k + 1) * block_size_tokens) - 1) * base_decode_step_ms`.
   - **Normalized Offered NVMe Bandwidth Demand**: `benchmark.py` reports $\rho_{\text{offered}} = (B_{\text{L3,read}} + B_{\text{L3,write}}) / (6\times 10^9 \cdot T_{\text{trace}})$, `l3_clean_relink_gib`, and `end_nvme_backlog_ms = max(0, nvme_bus_free_ms - last_event_ts)` across all 5 production regimes.
   - **Open-Trace Adapter Non-Fabrication Guarantee (`radixpulse/adapters.py`)**:
     - **Mooncake FAST'25 JSONL Schema Compatible (Self-Roundtrip Verified; Real Cluster Calibration Planned for Phase 2)**: Bidirectional import/export via `load_mooncake_jsonl` / `export_mooncake_jsonl`; missing/partial `hash_ids` tail blocks receive strictly request-unique IDs (`mc_tail_{request_uid}_{tail_idx:04d}`), guaranteeing `0.00%` false cross-request sharing.
     - **vLLM / BurstGPT CSV (import-only)**: Conservative defaults `shared_system_blocks=0` and `inherit_session_history=False`, parses `Session ID` / `Conversation ID` / `session_id`, and exports explicit `AdapterMetadata`.
   - **Byte Counters (Integer Bytes)**: `l2_read_bytes`, `l2_write_bytes`, `l3_read_bytes`, `l3_write_bytes`, `l3_clean_relink_bytes`, `prefetch_bytes`, `wasted_prefetch_bytes`, `shed_bytes`, and `l3_read_amplification = l3_read_bytes / total_unique_prompt_kv_bytes`.

## 5. Standardized Agentic Trace Schema & Imperfect-Signal Model

Each line in a trace `.jsonl` file is a valid JSON object representing a strictly time-ordered causal event (`events[i].timestamp_ms <= events[i+1].timestamp_ms`):
- `event_type` in `{"LLM_STEP", "TOOL_CALL_EMIT", "PREFETCH_HINT", "SUBAGENT_FANOUT", "BRANCH_PRUNED", "SESSION_COMPLETE"}`
- `phase` in `{"INIT_SYSTEM", "REASONING_STEP", "TOOL_WAIT_RESUME", "SUBAGENT_TASK", "SPECULATIVE_BRANCH", "SYNTHESIS"}`

### Causal Zero-Oracle Rules & Imperfect Lifecycle Signals (`SignalNoiseConfig`)
1. `expected_tool_wait_ms` on `TOOL_CALL_EMIT` is a **noisy causal prior** (lognormal perturbation of actual wait time).
2. `PREFETCH_HINT` is emitted ONLY after the external tool returns, `lead_time_ms` (`22–45 ms`) before the resuming `LLM_STEP`.
3. `apply_signal_imperfections(events, SignalNoiseConfig)` models non-ideal real-world orchestrator IPC:
   - `tool_emit_delay_ms`: delays `TOOL_CALL_EMIT` arrival (`+150 ms`, `+300 ms`), leaving prefixes unpinned during the delay window; drops stale signals arriving at or after the resuming `LLM_STEP`/`SESSION_COMPLETE`.
   - `branch_pruned_drop_prob`: probabilistically drops `BRANCH_PRUNED` callbacks (e.g., `20%`), forcing dead branches through normal eviction.
   - `prefetch_hint_delay_ms` & `prefetch_hint_drop_prob`: delays (`+25 ms`, discarding hints whose original lead time is exceeded) or drops (`20%`) `PREFETCH_HINT` signals.
   - `global_hook_drop_prob`: uniformly drops all lifecycle hooks (`50%`, `70%`) to map the graceful-degradation curve toward the `hooks-off` lower bound.

## 6. Five Production Regimes + One Pathological Sanity Regime

Deterministic trace generator (`radixpulse/traces.py`, `seed=2027`):
1. **`multi_turn_tool_loop`**: 24 SWE-agent sessions (6–9 turns, shared 1,024-token prompt, tool waits 700–4,200 ms) + 210 background 1-turn scans.
2. **`fanout_subagent_tree`**: 14 multi-agent trees (3,392–4,352-token parent trunks, 5–7 child subagents + parent synthesis) + 150 background scans.
3. **`rag_shared_corpus`**: 160 Zipf(`s=1.15`) RAG queries over 32 corpus docs + 20% cold tail scans + 45% follow-ups + 60 background scans.
4. **`speculative_branch_prune`**: 18 ToT / Best-of-N verification tasks (5 branches, causal pruning of 3–4 losing branches, deep continuation on survivors).
5. **`mixed_production_diurnal`**: Combined realistic workload (all 4 patterns + 18% single-turn cold queries) with diurnal arrival burst (`286` `LLM_STEP`s, `635` total events).
6. **`zero_sharing_random`** *(Pathological Counterexample, `RSI-010`)*: 80 independent unique-prefix single-turn requests. Prefix hit rate MUST be `0.0%` and `PhaseGuard-KV` MUST show `0.0%` speedup over all baselines.

## 7. Six Implemented Eviction & Orchestration Policies (`radixpulse/policies.py`)

1. **`FIFO`**: Flat per-tier First-In-First-Out eviction.
2. **`LRU`**: Flat per-tier Least-Recently-Used eviction.
3. **`LFU`**: Flat per-tier Least-Frequently-Used eviction with LRU tie-breaking and periodic aging.
4. **`RadixLRU`** *(Leaf-Priority Radix Attention approx.)*: Leaf-first Radix Prefix Tree LRU eviction per tier. Note: this models leaf-priority Radix tree eviction rather than full production SGLang HiCache access-frequency protection heuristics.
5. **`S3FIFO-Prefix`** *(Yang et al., SOSP 2023 adapted to Radix Prefix Tree)*: Leaf-first 3-queue eviction (`Small` 10% / `Main` 90% / `Ghost`).
6. **`PhaseGuard-KV`** *(Proposed Session-FSM Causal Orchestrator)*: Leaf-first Radix S3-FIFO + 4 strictly causal mechanisms (bounded `<= 50%` L1 `TOOL_WAIT` soft pinning with anti-deadlock preemption; instant unshared `BRANCH_PRUNED` leaf shedding + tiered `SESSION_COMPLETE` cooling; `SUBAGENT_FANOUT` parent trunk heat; causal async `L2 -> L1` `PREFETCH_HINT` DMA with transparent `wasted_prefetch_bytes`).

## 8. CLI & Reproducible Benchmark Artifacts (`radixpulse/benchmark.py`, `radixpulse/cli.py`)

`python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants` runs **78 verified simulations**:
1. **30-run primary ablation** (`5` regimes × `6` policies at `L1 = 8 GiB` capacity-wall slice).
2. **24-run L1 capacity boundary sweep** (`4 / 8 / 16 / 32 GiB` on `mixed_production_diurnal` × `6` policies).
3. **6-run pathological zero-sharing sanity check** (`zero_sharing_random`).
4. **5-run Mooncake FAST'25 schema self-roundtrip replay** (`results/mooncake_compat_sample.jsonl`).
5. **3-run paired `hooks-off` controlled causal ablation** (`mixed_production_diurnal` pure `LLM_STEP`).
6. **10-run imperfect lifecycle-signal robustness ablation** (`results/imperfect_signal_ablation.csv`).
7. Exports `results/benchmark_summary.json`, `results/ablation_30run.csv`, `results/capacity_sweep.csv`, `results/imperfect_signal_ablation.csv`, `results/BENCHMARK_TABLES.md`, `results/mooncake_compat_sample.jsonl`, and `results/replay_snapshots.json`.

## 9. Acceptance Criteria (`tests/test_radixpulse.py`, `91` Tests)

1. Per-step strict byte conservation, tier exclusivity, refcount zero-leak, bounded `_l3_persisted` residency ledger consistency, and Radix tier-rank monotonicity across all 30 ablation runs.
2. `P0-1` immutable L3 residency proof: clean block re-eviction incurs `0` `l3_write_bytes` and `0` NVMe bus advance; tiny-L3 capacity overwrite clears `resident_in_l3` and restores real NVMe writeback; `BRANCH_PRUNED` clears `resident_in_l3`.
3. `P0-2` 2-hop L3 read & interval bus proof: `< 1e-9` closed-form verification of Hop-1 (`NVMe -> DRAM`) + Hop-2 (`DRAM -> PCIe H2D -> HBM`), concurrent reader blocking during Hop 2, zero phantom HOL stall during idle PCIe H2D gaps, and strict serialization on Hop-2 window collision.
4. `P0-3` imperfect-signal validation & robustness tests: `SignalNoiseConfig` `RSI-010` domain rejection, deterministic delay/drop/stale-RPC filtering, visible `shed_bytes`/`prefetch_bytes` response, `> 90%` P95 gain retention under `20%` combined IPC noise, and smooth degradation under `70%` global drop.
5. Full-trace multi-cutpoint (`25%`, `50%`, `75%`) zero-time-travel state digest proof (including `resident_in_l3`, `l3_clean_relink_bytes`, and all 3 bus active interval schedules).
6. Anti-deadlock pin-flood & L2-full single-slot prefetch tests, non-fabricating Mooncake/BurstGPT negative controls, pathological zero-sharing `0.00%` hit/bias gate, and CLI end-to-end output schema verification.
