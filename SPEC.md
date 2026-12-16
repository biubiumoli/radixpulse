# RadixPulse Technical Specification (`SPEC.md`)

**Version**: 1.0 (Frozen Gate 0 Baseline)  
**License**: Apache-2.0  
**Runtime Dependencies**: Python 3.11+ standard library only for the `radixpulse` package (`pytest` for testing only).

## 1. System Overview

`RadixPulse` is a deterministic, physically grounded, offline Agentic KV-Cache trace corpus, replayer, and 3-tier memory hierarchy simulator (L1 GPU HBM -> L2 Host DRAM -> L3 NVMe SSD) with a SGLang HiCache (`RadixLRU`) baseline and a strictly causal session-FSM orchestrator policy (`PhaseGuard-KV`).

## 2. Physical Hardware & Model Constants (Explicit Units, `RSI-010`)

Reference LLM architecture: **Qwen2.5-32B-Instruct** (BF16 KV cache):
- `num_hidden_layers = 64`
- `num_key_value_heads = 8` (GQA 5:1; `num_attention_heads = 40`)
- `head_dim = 128` (`hidden_size = 5120`)
- `kv_dtype_bytes = 2` (BF16)
- `kv_bytes_per_token = 2 * num_hidden_layers * num_key_value_heads * head_dim * kv_dtype_bytes = 262_144` bytes/token (exact `256 KiB/token`)
- `block_size_tokens = 16` tokens/block
- `kv_bytes_per_block = block_size_tokens * kv_bytes_per_token = 4_194_304` bytes/block (exact `4 MiB/block`)

Default 3-tier hardware profile (`HardwareConfig`):
- `block_size_tokens: int = 16` (must be integer `>= 1`)
- `kv_bytes_per_token: int = 262_144` (must be integer `>= 1`)
- `l1_hbm_capacity_bytes: int = 8 * 1024**3` (`8 GiB` = `2,048` blocks = `32,768` tokens; sweep values: `4, 8, 16, 32 GiB`)
- `l2_dram_capacity_bytes: int = 16 * 1024**3` (`16 GiB` = `4,096` blocks = `65,536` tokens)
- `l3_ssd_capacity_bytes: int = 256 * 1024**3` (`256 GiB` = `65,536` blocks = `1,048,576` tokens)
- `l2_pcie_bw_bytes_per_s: float = 32e9` (`32 GB/s` sustained PCIe Gen5 x16 pinned DMA)
- `l3_nvme_bw_bytes_per_s: float = 6e9` (`6 GB/s` sustained NVMe SSD sequential/burst read)
- `l2_access_overhead_ms: float = 0.35` (ms fixed DMA setup overhead per L2 transfer burst)
- `l3_access_overhead_ms: float = 1.80` (ms fixed NVMe lookup/queue overhead per L3 transfer burst)
- `prefill_tokens_per_s: float = 12_000.0` (tokens/s BF16 prefill throughput on 1x H100/H800-class serving slice)
- `base_decode_step_ms: float = 12.0` (ms fixed scheduler + first decode token latency)

### Strict Input Validation (`RSI-010`)
All numerical config fields and event fields MUST validate:
- Float parameters: `math.isfinite(x)` and strict positive domain bounds (`> 0` for bandwidths, prefill throughput, capacities; `>= 0` for overheads and timestamps).
- Integer parameters: `isinstance(x, int) and not isinstance(x, bool)` and domain bounds (`block_size_tokens >= 1`, `kv_bytes_per_token >= 1`, `capacity_bytes >= kv_bytes_per_block` for L1, `>= 0` for L2/L3).
- Any `NaN`, `Inf`, `-Inf`, negative value, or request whose total block bytes exceed `l1_hbm_capacity_bytes` MUST raise `ValueError` explicitly (fail-closed, zero silent clamping).

## 3. Canonical Prefix-Keyed Radix Addressing & Transformer Causality

Transformer attention KV states for block $i$ depend causally on all preceding blocks $0 \dots i-1$.
Therefore, every block token chunk identifier `chunk_id` in a request's `block_ids: list[str]` is converted deterministically into a **chained prefix key**:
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
2. Uncached prompt tokens are `uncached_tokens = prompt_tokens - matched_prefix_tokens` (`0` on an exact full block-aligned match, otherwise `>= 1`), where `matched_prefix_tokens = min(prompt_tokens, (l1_hit_blocks + l2_hit_blocks + l3_hit_blocks) * block_size_tokens)`.
3. After execution, any newly generated output KV blocks (`output_block_ids`) are also materialized into L1 along the same causal prefix chain.

## 4. Exclusive 3-Tier Storage & Byte-Conservation Invariants

The simulator maintains an **exclusive** 3-tier block placement:
1. **Tier Exclusivity**: At every instant, any `prefix_key` resides in AT MOST ONE of `{L1, L2, L3}`.
2. **Strict Byte Conservation**: At every event step $t$ and for every tier $T \in \{L1, L2, L3\}$:
   `0 <= T.used_bytes == len(T.blocks) * kv_bytes_per_block <= T.capacity_bytes`.
3. **Reference Count Zero-Leak**:
   - During execution of an `LLM_STEP`, all blocks belonging to that request's active sequence (`K` plus `output_keys`) hold `ref_count >= 1` so an active request can NEVER evict its own prefix blocks while running.
   - Immediately upon step completion, `ref_count` is decremented back; at simulation completion, `sum(b.ref_count for b in all_blocks) == 0` MUST hold strictly.
4. **Physical Latency & Bandwidth Accounting (Causal Serialized Buses)**:
   - Track monotonic bus availability clocks: `pcie_bus_free_ms` (shared by L2->L1 promotions, L1->L2 demotions if counted or L2->L1 prefetch DMA) and `nvme_bus_free_ms` (shared by L3->L1 fetches).
   - Specifically, for an `LLM_STEP` arriving at `timestamp_ms`:
     - Any L2 blocks NOT already promoted to L1 by an earlier completed prefetch must be promoted L2 -> L1 over PCIe:
       - `l2_fetch_bytes = remaining_l2_hit_blocks * kv_bytes_per_block`
       - If `l2_fetch_bytes > 0`:
         - `bus_start = max(timestamp_ms, pcie_bus_free_ms)`
         - `l2_transfer_ms = l2_access_overhead_ms + (l2_fetch_bytes / l2_pcie_bw_bytes_per_s) * 1000.0`
         - `pcie_bus_free_ms = bus_start + l2_transfer_ms`
         - `l2_stall_ms = pcie_bus_free_ms - timestamp_ms`
       - Else if an in-flight async prefetch for this request has `prefetch_done_ms > timestamp_ms`:
         - `l2_stall_ms = prefetch_done_ms - timestamp_ms` (partial overlap only!)
       - Else: `l2_stall_ms = 0.0`.
     - Any L3 blocks must be fetched L3 -> L1 over NVMe (and PCIe):
       - `l3_fetch_bytes = l3_hit_blocks * kv_bytes_per_block`
       - If `l3_fetch_bytes > 0`:
         - `nvme_start = max(timestamp_ms, nvme_bus_free_ms)`
         - `l3_transfer_ms = l3_access_overhead_ms + (l3_fetch_bytes / l3_nvme_bw_bytes_per_s) * 1000.0`
         - `nvme_bus_free_ms = nvme_start + l3_transfer_ms`
         - `l3_stall_ms = nvme_bus_free_ms - timestamp_ms`
       - Else: `l3_stall_ms = 0.0`.
     - Prefill compute latency for uncached tokens:
       - `uncached_tokens = prompt_tokens - matched_prefix_tokens` (at least `1` when `prompt_tokens > matched_prefix_tokens`, else `0` if full block-aligned match, though realistic agent turns append new prompt/tool tokens)
       - `prefill_ms = (uncached_tokens / prefill_tokens_per_s) * 1000.0`
     - **Total Request TTFT**:
       - `ttft_ms = base_decode_step_ms + max(l2_stall_ms, l3_stall_ms) + prefill_ms` (L2 PCIe and L3 NVMe fetches overlap with each other on independent DMA/NVMe queues, followed by prefill compute and first decode step).
   - **Byte Counters (Integer Bytes)**:
     - `l2_read_bytes`: total bytes read from L2 -> L1 (demand + prefetch)
     - `l2_write_bytes`: total bytes demoted L1 -> L2
     - `l3_read_bytes`: total bytes read from L3 -> L1
     - `l3_write_bytes`: total bytes demoted L2 -> L3
     - `prefetch_bytes`: total bytes asynchronously prefetched L2 -> L1
     - `wasted_prefetch_bytes`: prefetched bytes evicted before ever being hit by a subsequent `LLM_STEP`
     - `shed_bytes`: dead branch bytes cleanly discarded on `BRANCH_PRUNED` without demoting to L2/L3
     - **L3 Read Amplification**:
       - `l3_read_amplification = l3_read_bytes / total_unique_prompt_kv_bytes` (dimensionless ratio, `>= 0.0`, also reported alongside raw `l3_read_gib` and `l3_write_gib`).

## 5. Standardized Agentic Trace Schema (JSONL)

Each line in a trace `.jsonl` file is a valid JSON object representing a strictly time-ordered causal event (`events[i].timestamp_ms <= events[i+1].timestamp_ms`):

```json
{
  "event_id": "evt_000001",
  "timestamp_ms": 1240.0,
  "event_type": "LLM_STEP | TOOL_CALL_EMIT | PREFETCH_HINT | SUBAGENT_FANOUT | BRANCH_PRUNED | SESSION_COMPLETE",
  "regime": "multi_turn_tool_loop",
  "session_id": "sess_004",
  "parent_session_id": null,
  "branch_id": "main",
  "phase": "INIT_SYSTEM | REASONING_STEP | TOOL_WAIT_RESUME | SUBAGENT_TASK | SPECULATIVE_BRANCH | SYNTHESIS",
  "prompt_tokens": 4096,
  "output_tokens": 256,
  "block_ids": ["sys_coding_0", "sys_coding_1", "..."],
  "output_block_ids": ["s004_t01_out_0", "..."],
  "expected_tool_wait_ms": 1200.0,
  "fanout_width": 0,
  "lead_time_ms": 0.0
}
```

### Causal Zero-Oracle Rules for Trace Fields
1. `expected_tool_wait_ms` on `TOOL_CALL_EMIT` is a **noisy causal prior** (e.g., tool-class median estimate perturbed from actual wait time by lognormal noise so it is NEVER exact future knowledge!).
2. `PREFETCH_HINT` is emitted ONLY after the external tool has actually finished and returned to the agent harness, `lead_time_ms` (`20–45 ms`) before the resulting `LLM_STEP` enters the inference engine (modeling real JSON deserialization, truncation, and prompt tokenization lead time).
3. `BRANCH_PRUNED` is emitted ONLY at the causal timestamp when the verifier scores and drops losing branches.
4. `SUBAGENT_FANOUT` is emitted ONLY at the causal timestamp when the parent spawns child subagents.

## 6. Five Production Regimes + One Pathological Sanity Regime

Deterministic trace generator (`radixpulse/traces.py`, seeded with `seed: int = 2027`):
1. **`multi_turn_tool_loop`**: 24 concurrent/staggered SWE-agent sessions (each 6–9 turns, shared 1,024-token coding system prompt, growing context up to ~7.9K tokens, realistic tool waits 700–4,200 ms) interleaved with 210 background 1-turn scan queries creating L1/L2 pressure.
2. **`fanout_subagent_tree`**: 14 multi-agent trees; each parent builds a 3,520–4,480-token shared dossier prefix and spawns 5–7 parallel child subagents sharing the full parent trunk, followed by a parent synthesis turn, interleaved with 150 background scan queries.
3. **`rag_shared_corpus`**: 160 RAG queries drawing 1–3 document blocks from a Zipf-distributed corpus (`s=1.15`, 32 corpus chunks of 1,024–2,048 tokens) plus 20% cold tail scans, 45% multi-turn follow-ups, and 60 short background scan queries.
4. **`speculative_branch_prune`**: 18 Tree-of-Thought / Best-of-N verification tasks; each generates a shared 3,008–3,840-token problem trunk, forks 5 speculative branches (each 960–1,408 prompt tokens + output), prunes 3–4 losing branches via `BRANCH_PRUNED`, and continues deep reasoning on the 1–2 surviving branches.
5. **`mixed_production_diurnal`**: Combined realistic production workload (all 4 agentic patterns + 18% single-turn cold queries) with a diurnal burst arrival wave (low -> peak burst -> recovery) totaling 286 `LLM_STEP` events (635 total events).
6. **`zero_sharing_random`** *(Pathological Counterexample, `RSI-010`)*: 80 completely independent single-turn requests with unique random block IDs, zero shared system prompt, zero tool loops, and zero branches. Under ALL 6 policies, prefix hit rate MUST be `0.0%` and `PhaseGuard-KV` MUST deliver `0.0%` speedup over `LRU`/`RadixLRU` (no hallucinated reuse!).

## 7. Six Implemented Eviction & Orchestration Policies (`radixpulse/policies.py`)

All 6 policies implement a clean common `CachePolicy` interface and run through the exact same physical tier engine (`radixpulse/simulator.py`):
1. **`FIFO`**: Flat per-tier First-In-First-Out eviction (`L1 -> L2 -> L3 -> drop`).
2. **`LRU`**: Flat per-tier Least-Recently-Used eviction (`L1 -> L2 -> L3 -> drop`).
3. **`LFU`**: Flat per-tier Least-Frequently-Used eviction with recency tie-breaking and periodic frequency aging.
4. **`RadixLRU`** *(SGLang HiCache Baseline)*: Leaf-first Radix Prefix Tree LRU eviction per tier (only evicts unreferenced tier-leaves, preserving shared interior prefix trunks in higher tiers).
5. **`S3FIFO-Prefix`** *(Yang et al., SOSP 2023 adapted to Radix Prefix Tree)*: Leaf-first 3-queue eviction (`Small` 10% capacity probationary FIFO, `Main` 90% capacity protected FIFO with 2nd-chance hit counter `freq <= 3`, `Ghost` metadata FIFO tracking evicted keys for direct `Main` promotion on re-reference).
6. **`PhaseGuard-KV`** *(Proposed Session-FSM Causal Orchestrator)*: Leaf-first Radix Prefix Tree + S3-FIFO scan resistance + 4 strictly causal orchestrator mechanisms:
   - **Bounded `TOOL_WAIT` Pinning**: On `TOOL_CALL_EMIT`, soft-pins session prefix blocks in L1 with causal expiration `pin_until_ms = timestamp_ms + min(1.5 * expected_tool_wait_ms, 6000.0)` subject to strict global cap `pinned_l1_bytes <= 0.50 * l1_hbm_capacity_bytes` (oldest pins released first when budget is full; active execution can ALWAYS preempt pins if needed so deadlock is impossible).
   - **Instant Dead-Branch Shedding**: On `BRANCH_PRUNED`, immediately evicts zero-refcount, unshared private leaf blocks of that pruned branch directly from L1/L2 (and records `shed_bytes`), skipping wasteful L2/L3 write-back! On `SESSION_COMPLETE`, marks private unshared suffix blocks as cold-priority eviction candidates.
   - **Fanout Trunk Protection**: On `SUBAGENT_FANOUT(fanout_width)`, boosts parent trunk block retention priority (`trunk_heat += fanout_width`) in L1 so shared parent trunks survive while child subagents cycle through.
   - **Causal Async L2->L1 Prefetch**: On `PREFETCH_HINT`, for the session's prefix blocks currently residing in L2 (up to `min(l2_blocks, 0.25 * l1_capacity_blocks)`), initiates asynchronous PCIe DMA promotion L2->L1 on the shared serialized `pcie_bus_free_ms` clock. Tracks `prefetch_bytes` and `wasted_prefetch_bytes` honestly.

## 8. CLI & Reproducible Benchmark Artifacts (`radixpulse/benchmark.py`, `radixpulse/cli.py`)

CLI entrypoint: `python3 -m radixpulse.cli`:
- `python3 -m radixpulse.cli benchmark --output-dir results --seed 2027`
  Runs:
  1. **30-run primary ablation**: 5 production regimes × 6 policies at default `l1_hbm_capacity_bytes = 8 GiB`, `l2_dram_capacity_bytes = 16 GiB`, `l3_ssd_capacity_bytes = 256 GiB`.
  2. **24-run L1 capacity sweep**: `4 GiB`, `8 GiB`, `16 GiB`, `32 GiB` on `mixed_production_diurnal` across all 6 policies.
  3. **Pathological zero-sharing sanity check**: `zero_sharing_random` across all 6 policies (`6` runs), asserting `l1_hit_rate == 0.0` and `ttft_p95_ms` equality within `1e-6`.
  4. **Replay snapshots for Web UI**: Exports compact, real stepped timeline JSON traces (`results/replay_snapshots.json`) for interactive inspection in the Swiss-Grid Web UI (strictly generated from the exact same simulator run!).
  5. Outputs:
     - `results/benchmark_summary.json`
     - `results/ablation_30run.csv`
     - `results/capacity_sweep.csv`
     - `results/BENCHMARK_TABLES.md`
     - `results/replay_snapshots.json`
- `python3 -m radixpulse.cli replay --trace <path.jsonl> --policy PhaseGuard-KV --l1-gib 8`
- `python3 -m radixpulse.cli generate-traces --output-dir traces --seed 2027`

### Working-Set Sizing Calibration
At `kv_bytes_per_block = 4 MiB` (`16` tokens/block):
- Default **`l1_hbm_capacity_bytes = 8 GiB`** = **`2,048` blocks = `32,768` tokens**.
- Default **`l2_dram_capacity_bytes = 16 GiB`** = **`4,096` blocks = `65,536` tokens**, and **`l3_ssd_capacity_bytes = 256 GiB`** = **`65,536` blocks = `1,048,576` tokens**.
- Across the 5 production regimes, active + warm working sets span `~48,000–120,000` tokens (`~12–30 GiB` of KV blocks), producing genuine multi-tier L1/L2/L3 contention at `4 GiB` and `8 GiB` L1 and smooth convergence toward the cache ceiling at `16–32 GiB` L1.
- Every single request's total `prompt + output` length is bounded to `<= 7,936` tokens (`496` blocks `< 2 GiB`), fitting cleanly even at the `4 GiB` L1 sweep point.

## 9. Acceptance Criteria (`tests/test_radixpulse.py`, `>= 25` Tests)

1. Strict byte conservation (`0 <= used_bytes <= capacity_bytes`) verified at EVERY single event step across all 6 policies and all 5 regimes.
2. Tier exclusivity verified at every step (no `prefix_key` in two tiers simultaneously).
3. Refcount zero-leak verified (`ref_count == 0` for every block at end of simulation; active request never evicts its own blocks).
4. Radix prefix causality verified: identical token chunk after different preceding prefix produces distinct `prefix_key` and NEVER hits; missing middle block stops contiguous prefix match and triggers recomputation from that block onward.
5. `RSI-010` input domain & `math.isfinite` validation: rejects `NaN`, `Inf`, `-Inf`, negative capacities/bandwidths, boolean-as-int, non-monotonic trace timestamps, and requests larger than L1 capacity.
6. Deterministic bit-equality: two runs with identical trace and config produce byte-identical JSON reports and identical per-step latencies.
7. Causal zero-time-travel test: mutating future events (`t > t_now`) produces bit-identical simulation state and metrics for all events at `t <= t_now` (proving mathematically that `PhaseGuard-KV` NEVER peeks into the future!).
8. Pin budget cap & anti-deadlock test: flooding 30 simultaneous `TOOL_WAIT` sessions with `expected_tool_wait_ms=5000` never exceeds `50%` L1 pin cap and never deadlocks subsequent large `LLM_STEP` requests.
9. Prune shedding test: `BRANCH_PRUNED` frees unshared private branch blocks without incrementing `l2_write_bytes`/`l3_write_bytes`, while NEVER deleting shared parent trunk blocks still referenced or shared with surviving sibling branches!
10. Pathological zero-sharing random workload test: prefix hit rate `== 0.0%` across all 6 policies; `PhaseGuard-KV` TTFT P95 equals `LRU`/`RadixLRU` (zero fake speedup).
11. Textbook algebra check: handcrafted 1-step & 2-step traces verified against closed-form hand-calculated `ttft_ms`, `l2_read_bytes`, `l3_read_bytes`, and `prefill_ms` to `< 1e-9` tolerance.
12. CLI end-to-end smoke test and JSON/CSV schema verification.
