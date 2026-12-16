# RadixPulse

**Agentic Workload Trace Corpus, Deterministic Replayer & 3-Tier KV-Cache Orchestrator Simulator**

Built for **ModelScope AI Hackathon Tour 2027 — Direction 3 (Inference Economics)** (`Apache-2.0`).

- **Live Swiss-Grid Interactive Instrument**: [https://radixpulse-sim.pages.dev/](https://radixpulse-sim.pages.dev/)
- **Runtime Dependencies**: Pure Python 3.11+ standard library (`pytest` optional for running the 67-case verification suite).
- **Reference Hardware Slice**: Qwen2.5-32B-Instruct BF16 KV cache (`64` layers, `8` GQA KV heads, `128` head dim, `2 B` BF16 = `262,144 B/token` = `4,194,304 B / 16-token block`), `L1 = 8 GiB` HBM, `L2 = 16 GiB` pinned DRAM (`32 GB/s` full-duplex PCIe Gen5 H2D, `0.35 ms` overhead), `L3 = 256 GiB` NVMe (`6 GB/s`, `1.80 ms` overhead), `12,000 tok/s` prefill, `12.0 ms` base decode step.

## Quickstart (One-Command Reproduction)

```bash
# 1. Generate all 6 deterministic JSONL agentic traces (seed=2027)
python3 -m radixpulse.cli generate-traces --output-dir traces --seed 2027

# 2. Run the full 60-run benchmark with per-step conservation invariants
python3 -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

# 3. Replay a single JSONL trace under any of the 6 policies
python3 -m radixpulse.cli replay --trace traces/mixed_production_diurnal.jsonl --policy PhaseGuard-KV --l1-gib 8 --verify-invariants

# 4. Run the full 67-case verification test suite
pytest -v
```

Or run `./reproduce.sh` to execute all steps end-to-end.

## Core Architecture & Physical Invariants

1. **Canonical Chained Radix Prefix Addressing**: `prefix_key[i] = SHA256(prefix_key[i-1] || chunk_id[i])[:20]`. Identical token chunks following different prefixes never falsely collide; longest contiguous prefix matching across `L1 U L2 U L3` stops at the first total cache miss and recomputes the remaining suffix.
2. **Exclusive 3-Tier Byte Conservation**: Every event step verifies `0 <= tier.used_bytes == len(tier.blocks) * 4 MiB <= tier.capacity_bytes`, strict tier exclusivity (a `prefix_key` resides in at most one tier), zero refcount leaks (`sum(ref_count) == 0` on exit), and parent-above-child Radix hierarchy monotonicity for leaf-first policies.
3. **Serialized Physical Bus Contention**: Independent monotonic clocks (`pcie_bus_free_ms`, `nvme_bus_free_ms`) serialize L2->L1 promotions/prefetches and L3->L1 NVMe reads. Every concurrent reader hitting an in-flight prefetched block waits until `prefetch_ready_ms`.
4. **Strict Zero-Oracle Causality (`PhaseGuard-KV`)**: Mutating all future events (`t > t_cut`) leaves every state and latency at `t <= t_cut` bit-identical. `TOOL_CALL_EMIT` uses noisy lognormal latency priors (capped at `<= 50%` L1 pin budget with anti-deadlock preemption); `BRANCH_PRUNED` sheds only unshared dead private leaves without touching sibling trunks; `SUBAGENT_FANOUT` boosts parent trunk retention; `PREFETCH_HINT` initiates causal L2->L1 DMA during harness prompt assembly (`22–45 ms` lead time) while tracking `wasted_prefetch_bytes` honestly.

## Verified 60-Run Benchmark Highlights (`seed=2027`, `L1 = 8 GiB`)

All metrics below match `results/benchmark_summary.json` and `results/BENCHMARK_TABLES.md` identically.

| Regime | RadixLRU P95 (ms) | S3FIFO-Prefix P95 (ms) | PhaseGuard-KV P95 (ms) | P95 vs RadixLRU | RadixLRU L3 Read (GiB) | PhaseGuard-KV L3 Read (GiB) | Shed / Prefetch (GiB) | PF Waste % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_tool_loop` | 492.67 | 315.93 | **120.00** | **-75.6%** | 60.770 | **0.000** | 0.000 / 84.812 | 2.7% |
| `fanout_subagent_tree` | 139.46 | 183.36 | **137.00** | -1.8% | 10.867 | **0.000** | 0.000 / 19.906 | 14.5% |
| `rag_shared_corpus` | 242.67 | 244.16 | **238.67** | -1.6% | 6.816 | **2.531** | 0.000 / 2.508 | 1.6% |
| `speculative_branch_prune` | 489.85 | 174.24 | **146.64** | **-70.1%** | 28.680 | **0.000** | 24.055 / 36.820 | 1.7% |
| `mixed_production_diurnal` | 254.91 | 161.02 | **141.04** | **-44.7%** | 15.578 | **0.539** | 9.531 / 21.777 | 7.8% |
| `zero_sharing_random` *(sanity)* | 242.67 | 242.67 | **242.67** | **0.0% (0% hit)** | 0.000 | 0.000 | 0.000 / 0.000 | 0.0% |

### L1 Capacity Sweep (`mixed_production_diurnal`, 4 -> 32 GiB)

- **4 GiB L1**: `RadixLRU` `304.58 ms` P95 (`21.254 GiB` L3 read) -> `PhaseGuard-KV` **`147.97 ms`** (`-51.4%`, `1.000 GiB` L3 read).
- **8 GiB L1**: `RadixLRU` `254.91 ms` P95 (`15.578 GiB` L3 read) -> `PhaseGuard-KV` **`141.04 ms`** (`-44.7%`, `0.539 GiB` L3 read).
- **16 GiB L1**: `RadixLRU` `151.32 ms` P95 (`6.605 GiB` L3 read) -> `PhaseGuard-KV` **`139.67 ms`** (`0.000 GiB` L3 read).
- **32 GiB L1**: All LRU/LFU/Radix/S3FIFO policies eliminate L3 reads (`0.000 GiB`, P95 `137.00–138.33 ms`, `PhaseGuard-KV` `72.03%` L1 hit), while flat `FIFO` retains `1.453 GiB` L3 read (`138.67 ms` P95).

## Local Web Instrument Preview

```bash
python3 -m http.server 8080 --directory web
# Open http://127.0.0.1:8080/
```

## Repository Layout

- `radixpulse/`: Pure stdlib Python 3 package (`schema.py`, `traces.py`, `policies.py`, `simulator.py`, `benchmark.py`, `cli.py`).
- `tests/test_radixpulse.py`: 67 parametrized unit, algebra, invariant, causal-mutation, and CLI tests.
- `results/`: Deterministic benchmark JSON, CSVs, Markdown tables, and Web UI replay snapshots.
- `web/`: Self-contained zero-dependency Swiss-Grid interactive replayer and ablation visualizer.
- `SPEC.md`: Frozen physical specification and invariant definitions.
- `reproduce.sh`: One-command end-to-end reproduction script.
