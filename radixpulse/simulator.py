"""Exclusive 3-tier physical KV-cache simulator (L1 HBM -> L2 DRAM -> L3 NVMe) with invariant checks."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import math
import random
from typing import AbstractSet, Any, Callable, Sequence

from .policies import TIERS, CachePolicy, create_policy
from .schema import (
    GIB,
    HardwareConfig,
    SignalNoiseConfig,
    TraceEvent,
    compute_prefix_keys,
    validate_trace_events,
)


def percentile(values: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated percentile (q in [0, 100])."""
    if not values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


@dataclass
class BlockRecord:
    """Metadata for a single canonical prefix-addressed KV block."""

    prefix_key: str
    parent_key: str | None
    depth: int
    tier: str | None = None
    ref_count: int = 0
    owners: set[tuple[str, str]] = field(default_factory=set)
    seen_sessions: set[str] = field(default_factory=set)
    is_private_suffix: bool = False
    prefetched_unconsumed: bool = False
    ready_ms: float = 0.0
    ready_source: str = ""
    resident_in_l3: bool = False
    l3_ready_ms: float = 0.0

    @property
    def prefetch_ready_ms(self) -> float:
        return self.ready_ms if self.ready_source == "prefetch" else 0.0

    @prefetch_ready_ms.setter
    def prefetch_ready_ms(self, val: float) -> None:
        self.ready_ms = val
        if val > 0.0:
            self.ready_source = "prefetch"


def classify_agentic_lifecycle_sessions(events: Sequence[TraceEvent]) -> frozenset[str]:
    """Identify ground-truth agentic lifecycle session IDs from a pristine (unperturbed) trace.

    Used strictly for offline post-run metric stratification (never visible to online causal
    policies) so `background_step_count` stays invariant across ideal, hooks-off, and
    signal-perturbed ablations.
    """
    return frozenset(
        evt.session_id
        for evt in events
        if evt.event_type in ("TOOL_CALL_EMIT", "SUBAGENT_FANOUT", "BRANCH_PRUNED")
        or evt.parent_session_id is not None
    )


def apply_signal_imperfections(
    events: Sequence[TraceEvent],
    noise: SignalNoiseConfig,
) -> tuple[list[TraceEvent], dict[str, int]]:
    """Deterministically apply causal lifecycle-signal delays and drops (zero time-travel).

    - Delayed TOOL_CALL_EMIT / PREFETCH_HINT events are shifted later in time; if a delayed
      signal would arrive at or after the session/branch's next LLM_STEP or SESSION_COMPLETE,
      it is discarded as stale upon arrival (matching real step-versioned RPC filtering).
    - BRANCH_PRUNED and PREFETCH_HINT drops use a deterministic seeded PRNG.
    - All LLM_STEP, SUBAGENT_FANOUT, and SESSION_COMPLETE events remain untouched.
    """
    validated = validate_trace_events(events)
    stats: dict[str, int] = {
        "tool_emit_total": 0,
        "tool_emit_delayed": 0,
        "tool_emit_dropped": 0,
        "tool_emit_dropped_stale": 0,
        "branch_pruned_total": 0,
        "branch_pruned_dropped": 0,
        "prefetch_hint_total": 0,
        "prefetch_hint_delayed": 0,
        "prefetch_hint_dropped": 0,
        "prefetch_hint_dropped_stale": 0,
        "other_hooks_dropped": 0,
    }
    if noise.is_ideal:
        for evt in validated:
            if evt.event_type == "TOOL_CALL_EMIT":
                stats["tool_emit_total"] += 1
            elif evt.event_type == "BRANCH_PRUNED":
                stats["branch_pruned_total"] += 1
            elif evt.event_type == "PREFETCH_HINT":
                stats["prefetch_hint_total"] += 1
        return validated, stats

    # Precompute causal next LLM_STEP / SESSION_COMPLETE timestamp for each event index
    next_boundary_ts: list[float | None] = [None] * len(validated)
    next_branch_ts: dict[tuple[str, str], float] = {}
    next_session_complete_ts: dict[str, float] = {}
    for idx in range(len(validated) - 1, -1, -1):
        evt = validated[idx]
        bkey = (evt.session_id, evt.branch_id)
        b_ts = next_branch_ts.get(bkey)
        s_ts = next_session_complete_ts.get(evt.session_id)
        if b_ts is not None and s_ts is not None:
            next_boundary_ts[idx] = min(b_ts, s_ts)
        elif b_ts is not None:
            next_boundary_ts[idx] = b_ts
        elif s_ts is not None:
            next_boundary_ts[idx] = s_ts

        if evt.event_type == "LLM_STEP":
            next_branch_ts[bkey] = evt.timestamp_ms
        elif evt.event_type == "SESSION_COMPLETE":
            next_session_complete_ts[evt.session_id] = evt.timestamp_ms

    rng = random.Random(noise.seed)
    gh = noise.global_hook_drop_prob
    bp_eff = 1.0 - (1.0 - noise.branch_pruned_drop_prob) * (1.0 - gh)
    pf_eff = 1.0 - (1.0 - noise.prefetch_hint_drop_prob) * (1.0 - gh)
    perturbed: list[tuple[float, int, TraceEvent]] = []

    for idx, evt in enumerate(validated):
        bound_ts = next_boundary_ts[idx]
        if evt.event_type == "TOOL_CALL_EMIT":
            stats["tool_emit_total"] += 1
            if gh > 0.0 and rng.random() < gh:
                stats["tool_emit_dropped"] += 1
                continue
            if noise.tool_emit_delay_ms > 0.0:
                new_ts = round(evt.timestamp_ms + noise.tool_emit_delay_ms, 3)
                if bound_ts is not None and new_ts >= bound_ts:
                    stats["tool_emit_dropped_stale"] += 1
                    continue
                stats["tool_emit_delayed"] += 1
                delayed = replace(evt, timestamp_ms=new_ts)
                perturbed.append((new_ts, idx, delayed))
            else:
                perturbed.append((evt.timestamp_ms, idx, evt))
        elif evt.event_type == "BRANCH_PRUNED":
            stats["branch_pruned_total"] += 1
            if bp_eff > 0.0 and rng.random() < bp_eff:
                stats["branch_pruned_dropped"] += 1
                continue
            perturbed.append((evt.timestamp_ms, idx, evt))
        elif evt.event_type == "PREFETCH_HINT":
            stats["prefetch_hint_total"] += 1
            if pf_eff > 0.0 and rng.random() < pf_eff:
                stats["prefetch_hint_dropped"] += 1
                continue
            if noise.prefetch_hint_delay_ms > 0.0:
                new_ts = round(evt.timestamp_ms + noise.prefetch_hint_delay_ms, 3)
                if bound_ts is not None and new_ts >= bound_ts:
                    stats["prefetch_hint_dropped_stale"] += 1
                    continue
                stats["prefetch_hint_delayed"] += 1
                new_lead = max(0.0, round(evt.lead_time_ms - noise.prefetch_hint_delay_ms, 3))
                delayed = replace(evt, timestamp_ms=new_ts, lead_time_ms=new_lead)
                perturbed.append((new_ts, idx, delayed))
            else:
                perturbed.append((evt.timestamp_ms, idx, evt))
        elif evt.event_type in ("SUBAGENT_FANOUT", "SESSION_COMPLETE"):
            if gh > 0.0 and rng.random() < gh:
                stats["other_hooks_dropped"] += 1
                continue
            perturbed.append((evt.timestamp_ms, idx, evt))
        else:
            perturbed.append((evt.timestamp_ms, idx, evt))

    perturbed.sort(key=lambda item: (item[0], item[1]))
    out_events = validate_trace_events([item[2] for item in perturbed])
    return out_events, stats


@dataclass(frozen=True)
class StepRecord:
    """Per-LLM_STEP physical accounting record."""

    event_id: str
    timestamp_ms: float
    session_id: str
    branch_id: str
    phase: str
    prompt_tokens: int
    output_tokens: int
    prompt_blocks: int
    l1_hit_blocks: int
    l2_hit_blocks: int
    l3_hit_blocks: int
    recompute_blocks: int
    uncached_tokens: int
    l2_stall_ms: float
    l3_stall_ms: float
    prefill_ms: float
    ttft_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp_ms": self.timestamp_ms,
            "session_id": self.session_id,
            "branch_id": self.branch_id,
            "phase": self.phase,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "prompt_blocks": self.prompt_blocks,
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "l3_hit_blocks": self.l3_hit_blocks,
            "recompute_blocks": self.recompute_blocks,
            "uncached_tokens": self.uncached_tokens,
            "l2_stall_ms": self.l2_stall_ms,
            "l3_stall_ms": self.l3_stall_ms,
            "prefill_ms": self.prefill_ms,
            "ttft_ms": self.ttft_ms,
        }


@dataclass(frozen=True)
class TimelineFrame:
    """Compact stepped telemetry frame for interactive Web UI 60fps race & Radix-Tree replay."""

    event_index: int
    timestamp_ms: float
    event_type: str
    session_id: str
    branch_id: str
    phase: str
    l1_used_gib: float
    l2_used_gib: float
    l3_used_gib: float
    l1_pinned_gib: float
    l1_hit_blocks: int
    l2_hit_blocks: int
    l3_hit_blocks: int
    recompute_blocks: int
    ttft_ms: float
    cumulative_l3_read_gib: float
    shed_blocks: int
    prefetch_blocks: int
    evicted_l1_to_l2: int = 0
    evicted_l2_to_l3: int = 0
    l2_stall_ms: float = 0.0
    l3_stall_ms: float = 0.0
    prefill_ms: float = 0.0
    running_p95_ms: float | None = None
    running_l1_hit_rate: float = 0.0
    cumulative_shed_gib: float = 0.0
    cumulative_prefetch_gib: float = 0.0
    radix_branches: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_index": self.event_index,
            "timestamp_ms": round(self.timestamp_ms, 3),
            "event_type": self.event_type,
            "session_id": self.session_id,
            "branch_id": self.branch_id,
            "phase": self.phase,
            "l1_used_gib": round(self.l1_used_gib, 4),
            "l2_used_gib": round(self.l2_used_gib, 4),
            "l3_used_gib": round(self.l3_used_gib, 4),
            "l1_pinned_gib": round(self.l1_pinned_gib, 4),
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "l3_hit_blocks": self.l3_hit_blocks,
            "recompute_blocks": self.recompute_blocks,
            "ttft_ms": round(self.ttft_ms, 3),
            "cumulative_l3_read_gib": round(self.cumulative_l3_read_gib, 4),
            "shed_blocks": self.shed_blocks,
            "prefetch_blocks": self.prefetch_blocks,
            "evicted_l1_to_l2": self.evicted_l1_to_l2,
            "evicted_l2_to_l3": self.evicted_l2_to_l3,
            "l2_stall_ms": round(self.l2_stall_ms, 3),
            "l3_stall_ms": round(self.l3_stall_ms, 3),
            "prefill_ms": round(self.prefill_ms, 3),
            "running_p95_ms": round(self.running_p95_ms, 3) if self.running_p95_ms is not None else None,
            "running_l1_hit_rate": round(self.running_l1_hit_rate, 5),
            "cumulative_shed_gib": round(self.cumulative_shed_gib, 4),
            "cumulative_prefetch_gib": round(self.cumulative_prefetch_gib, 4),
            "radix_branches": list(self.radix_branches),
        }


@dataclass
class SimulationResult:
    """Complete deterministic output metrics from simulating a trace under a policy."""

    regime: str
    policy: str
    config: HardwareConfig
    num_events: int
    num_llm_steps: int
    total_prompt_blocks: int
    total_prompt_tokens: int
    total_unique_prompt_kv_bytes: int
    l1_hit_blocks: int
    l2_hit_blocks: int
    l3_hit_blocks: int
    recompute_blocks: int
    l1_hit_rate: float
    l2_hit_rate: float
    l3_hit_rate: float
    total_prefix_hit_rate: float
    recompute_rate: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    ttft_max_ms: float
    l2_read_bytes: int
    l2_write_bytes: int
    l3_read_bytes: int
    l3_write_bytes: int
    prefetch_bytes: int
    wasted_prefetch_bytes: int
    shed_bytes: int
    l3_read_amplification: float
    peak_l1_used_bytes: int
    peak_l2_used_bytes: int
    peak_l3_used_bytes: int
    peak_l1_pinned_bytes: int
    invariants_verified: bool
    l3_clean_relink_bytes: int = 0
    non_pinned_l1_hit_rate: float = 0.0
    non_pinned_prompt_blocks: int = 0
    background_step_count: int = 0
    background_ttft_mean_ms: float = 0.0
    background_ttft_p95_ms: float = 0.0
    live_evictions: int = 0
    demand_stall_attributed_to_prefetch_ms: float = 0.0
    shed_reuse_recompute_bytes: int = 0
    policy_diagnostics: dict[str, float] = field(default_factory=dict)
    steps: list[StepRecord] = field(default_factory=list)
    timeline: list[TimelineFrame] = field(default_factory=list)

    @property
    def l2_read_gib(self) -> float:
        return self.l2_read_bytes / GIB

    @property
    def l2_write_gib(self) -> float:
        return self.l2_write_bytes / GIB

    @property
    def l3_read_gib(self) -> float:
        return self.l3_read_bytes / GIB

    @property
    def l3_write_gib(self) -> float:
        return self.l3_write_bytes / GIB

    @property
    def prefetch_gib(self) -> float:
        return self.prefetch_bytes / GIB

    @property
    def wasted_prefetch_gib(self) -> float:
        return self.wasted_prefetch_bytes / GIB

    @property
    def prefetch_waste_rate(self) -> float:
        return (self.wasted_prefetch_bytes / self.prefetch_bytes) if self.prefetch_bytes > 0 else 0.0

    @property
    def shed_gib(self) -> float:
        return self.shed_bytes / GIB

    @property
    def l3_clean_relink_gib(self) -> float:
        return self.l3_clean_relink_bytes / GIB

    def summary_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "policy": self.policy,
            "l1_gib": round(self.config.l1_hbm_capacity_bytes / GIB, 4),
            "l2_gib": round(self.config.l2_dram_capacity_bytes / GIB, 4),
            "l3_gib": round(self.config.l3_ssd_capacity_bytes / GIB, 4),
            "num_events": self.num_events,
            "num_llm_steps": self.num_llm_steps,
            "total_prompt_blocks": self.total_prompt_blocks,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_unique_prompt_kv_bytes": self.total_unique_prompt_kv_bytes,
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "l3_hit_blocks": self.l3_hit_blocks,
            "recompute_blocks": self.recompute_blocks,
            "l1_hit_rate": round(self.l1_hit_rate, 6),
            "l2_hit_rate": round(self.l2_hit_rate, 6),
            "l3_hit_rate": round(self.l3_hit_rate, 6),
            "total_prefix_hit_rate": round(self.total_prefix_hit_rate, 6),
            "recompute_rate": round(self.recompute_rate, 6),
            "ttft_mean_ms": round(self.ttft_mean_ms, 6),
            "ttft_p50_ms": round(self.ttft_p50_ms, 6),
            "ttft_p95_ms": round(self.ttft_p95_ms, 6),
            "ttft_p99_ms": round(self.ttft_p99_ms, 6),
            "ttft_max_ms": round(self.ttft_max_ms, 6),
            "l2_read_bytes": self.l2_read_bytes,
            "l2_write_bytes": self.l2_write_bytes,
            "l3_read_bytes": self.l3_read_bytes,
            "l3_write_bytes": self.l3_write_bytes,
            "l2_read_gib": round(self.l2_read_gib, 6),
            "l2_write_gib": round(self.l2_write_gib, 6),
            "l3_read_gib": round(self.l3_read_gib, 6),
            "l3_write_gib": round(self.l3_write_gib, 6),
            "l3_clean_relink_bytes": self.l3_clean_relink_bytes,
            "l3_clean_relink_gib": round(self.l3_clean_relink_gib, 6),
            "prefetch_bytes": self.prefetch_bytes,
            "prefetch_gib": round(self.prefetch_gib, 6),
            "wasted_prefetch_bytes": self.wasted_prefetch_bytes,
            "wasted_prefetch_gib": round(self.wasted_prefetch_gib, 6),
            "prefetch_waste_rate": round(self.prefetch_waste_rate, 6),
            "shed_bytes": self.shed_bytes,
            "shed_gib": round(self.shed_gib, 6),
            "l3_read_amplification": round(self.l3_read_amplification, 6),
            "peak_l1_used_bytes": self.peak_l1_used_bytes,
            "peak_l2_used_bytes": self.peak_l2_used_bytes,
            "peak_l3_used_bytes": self.peak_l3_used_bytes,
            "peak_l1_pinned_bytes": self.peak_l1_pinned_bytes,
            "invariants_verified": self.invariants_verified,
            "non_pinned_l1_hit_rate": round(self.non_pinned_l1_hit_rate, 6),
            "non_pinned_prompt_blocks": self.non_pinned_prompt_blocks,
            "background_step_count": self.background_step_count,
            "background_ttft_mean_ms": round(self.background_ttft_mean_ms, 6),
            "background_ttft_p95_ms": round(self.background_ttft_p95_ms, 6),
            "live_evictions": self.live_evictions,
            "demand_stall_attributed_to_prefetch_ms": round(self.demand_stall_attributed_to_prefetch_ms, 6),
            "shed_reuse_recompute_bytes": self.shed_reuse_recompute_bytes,
            "shed_reuse_recompute_gib": round(self.shed_reuse_recompute_bytes / GIB, 6),
            "policy_diagnostics": dict(self.policy_diagnostics),
        }


class _BusChannel:
    """Strict non-overlapping interval scheduler for a physical bus (PCIe H2D, PCIe D2H, or NVMe).

    Tags every reserved interval with its traffic source ('demand', 'prefetch', 'l3_hop2', 'wb')
    so demand stall caused specifically by speculative prefetch contention is attributed exactly.
    """

    def __init__(self) -> None:
        self._intervals: list[tuple[float, float, str]] = []
        self.free_ms: float = 0.0

    def reset_to(self, val: float) -> None:
        self._intervals.clear()
        self.free_ms = float(val)
        if self.free_ms > 0.0:
            self._intervals.append((0.0, self.free_ms, "init"))

    def active_intervals(self, now_ms: float) -> list[tuple[float, float]]:
        return [(round(s, 9), round(e, 9)) for s, e, _ in self._intervals if e > now_ms]

    def backlog_ms(self, now_ms: float) -> float:
        """Total remaining busy time queued on this bus from now_ms onward."""
        total = 0.0
        for s, e, _ in self._intervals:
            if e > now_ms:
                total += e - max(s, now_ms)
        return total

    def _find_slot(
        self,
        earliest: float,
        duration_ms: float,
        *,
        ignore_source: str | None = None,
    ) -> tuple[float, int]:
        cand = earliest
        insert_pos = len(self._intervals)
        for idx, (start, end, src) in enumerate(self._intervals):
            if ignore_source is not None and src == ignore_source:
                continue
            if end <= cand:
                continue
            if cand + duration_ms <= start:
                insert_pos = idx
                break
            cand = end
        return cand, insert_pos

    def schedule(
        self,
        now_ms: float,
        dep_ready_ms: float,
        duration_ms: float,
        *,
        source: str = "demand",
    ) -> float:
        earliest = max(now_ms, dep_ready_ms)
        if self._intervals and self._intervals[0][1] <= now_ms:
            self._intervals = [iv for iv in self._intervals if iv[1] > now_ms]

        cand, insert_pos = self._find_slot(earliest, duration_ms)
        done = cand + duration_ms
        if duration_ms > 0.0:
            self._intervals.insert(insert_pos, (cand, done, source))
        if done > self.free_ms:
            self.free_ms = done
        return done

    def schedule_with_attribution(
        self,
        now_ms: float,
        dep_ready_ms: float,
        duration_ms: float,
        *,
        source: str = "demand",
        blocker_source: str = "prefetch",
    ) -> tuple[float, float]:
        """Schedule transfer and return (done_ms, extra_wait_attributed_to_blocker_source_ms)."""
        earliest = max(now_ms, dep_ready_ms)
        if self._intervals and self._intervals[0][1] <= now_ms:
            self._intervals = [iv for iv in self._intervals if iv[1] > now_ms]
        cand_no_pf, _ = self._find_slot(earliest, duration_ms, ignore_source=blocker_source)
        cand, insert_pos = self._find_slot(earliest, duration_ms)
        done = cand + duration_ms
        if duration_ms > 0.0:
            self._intervals.insert(insert_pos, (cand, done, source))
        if done > self.free_ms:
            self.free_ms = done
        extra_ms = max(0.0, cand - cand_no_pf)
        return done, extra_ms


class KVCacheSimulator:
    """Exclusive 3-tier block-level KV-cache simulator with strict physical invariants."""

    def __init__(
        self,
        config: HardwareConfig | None = None,
        policy: CachePolicy | str = "PhaseGuard-KV",
    ) -> None:
        self.config: HardwareConfig = config if config is not None else HardwareConfig()
        self.policy: CachePolicy = create_policy(policy) if isinstance(policy, str) else policy

        self.blocks: dict[str, BlockRecord] = {}
        self.tiers: dict[str, set[str]] = {t: set() for t in TIERS}
        # children_in_tier_count[tier][parent_key] == exact # of blocks c in `tier` with c.parent_key == parent_key
        self._children_in_tier_count: dict[str, dict[str, int]] = {t: {} for t in TIERS}

        # Inverted ownership indices for O(|branch|) pruning and session completion
        self._branch_blocks: dict[tuple[str, str], set[str]] = {}
        self._session_branches: dict[str, set[str]] = {}
        self._branch_last_prefix: dict[tuple[str, str], list[str]] = {}
        self._branch_last_seen: dict[tuple[str, str], tuple[float, str, str | None]] = {}

        # Per-event eviction delta counters for timeline fluid visualization
        self._step_evicted_l1_to_l2: int = 0
        self._step_evicted_l2_to_l3: int = 0

        # Serialized physical bus schedulers (ms):
        # Full-duplex PCIe Gen5 separates H2D (L2->L1 & L3 Hop-2) and D2H (L1->L2);
        # shared NVMe bus serializes L3 Hop-1 reads & new L2->L3 writebacks.
        self._pcie_h2d_bus = _BusChannel()
        self._pcie_d2h_bus = _BusChannel()
        self._nvme_bus = _BusChannel()
        self._burst_d2h_event_id: int = -1
        self._burst_nvme_wb_event_id: int = -1
        self._current_event_seq: int = 0

        # Bounded physical L3 SSD residency ledger (tracks clean immutable copies on L3, <= l3_capacity_blocks)
        self._l3_persisted: OrderedDict[str, None] = OrderedDict()

        # Exact integer byte counters & honest side-effect telemetry
        self.l2_read_bytes: int = 0
        self.l2_write_bytes: int = 0
        self.l3_read_bytes: int = 0
        self.l3_write_bytes: int = 0
        self.l3_clean_relink_bytes: int = 0
        self.prefetch_bytes: int = 0
        self.wasted_prefetch_bytes: int = 0
        self.shed_bytes: int = 0
        self.live_evictions: int = 0
        self.demand_stall_attributed_to_prefetch_ms: float = 0.0
        self.shed_reuse_recompute_bytes: int = 0
        self._shed_keys: set[str] = set()
        self._tool_sessions: set[str] = set()
        self._non_pinned_l1_hit_blocks: int = 0
        self._non_pinned_prompt_blocks: int = 0
        self._ewma_req_blocks: float = 0.0
        self._ewma_out_blocks: float = 0.0

        # Peak watermarks
        self.peak_l1_used_bytes: int = 0
        self.peak_l2_used_bytes: int = 0
        self.peak_l3_used_bytes: int = 0
        self.peak_l1_pinned_bytes: int = 0

        self.policy.bind(self)  # type: ignore[arg-type]

    def bus_backlog_ms(self, channel: str, now_ms: float) -> float:
        """Read-only observation of queued busy time on a physical bus channel."""
        if channel == "pcie_h2d":
            return self._pcie_h2d_bus.backlog_ms(now_ms)
        if channel == "pcie_d2h":
            return self._pcie_d2h_bus.backlog_ms(now_ms)
        if channel == "nvme":
            return self._nvme_bus.backlog_ms(now_ms)
        raise ValueError(f"Unknown bus channel: {channel!r}")

    def active_live_session_count(self) -> int:
        return len(self._session_branches)

    def ewma_request_blocks(self) -> float:
        return self._ewma_req_blocks

    def ewma_output_blocks(self) -> float:
        return self._ewma_out_blocks

    @property
    def pcie_h2d_free_ms(self) -> float:
        return self._pcie_h2d_bus.free_ms

    @pcie_h2d_free_ms.setter
    def pcie_h2d_free_ms(self, val: float) -> None:
        self._pcie_h2d_bus.reset_to(val)

    @property
    def pcie_d2h_free_ms(self) -> float:
        return self._pcie_d2h_bus.free_ms

    @pcie_d2h_free_ms.setter
    def pcie_d2h_free_ms(self, val: float) -> None:
        self._pcie_d2h_bus.reset_to(val)

    @property
    def nvme_bus_free_ms(self) -> float:
        return self._nvme_bus.free_ms

    @nvme_bus_free_ms.setter
    def nvme_bus_free_ms(self, val: float) -> None:
        self._nvme_bus.reset_to(val)

    @property
    def pcie_bus_free_ms(self) -> float:
        """Alias for PCIe H2D bus clock (L2->L1 reads, async prefetches, and L3 Hop-2 reloads)."""
        return self._pcie_h2d_bus.free_ms

    @pcie_bus_free_ms.setter
    def pcie_bus_free_ms(self, val: float) -> None:
        self._pcie_h2d_bus.reset_to(val)

    def is_tier_leaf(self, tier: str, key: str) -> bool:
        return self._children_in_tier_count[tier].get(key, 0) == 0

    def tier_child_count(self, tier: str, key: str) -> int:
        return self._children_in_tier_count[tier].get(key, 0)

    def tier_used_bytes(self, tier: str) -> int:
        return len(self.tiers[tier]) * self.config.kv_bytes_per_block

    def _has_child_in_any_tier(self, key: str) -> bool:
        for t in TIERS:
            if self._children_in_tier_count[t].get(key, 0) > 0:
                return True
        return False

    def _get_or_create_block(self, key: str, parent_key: str | None, depth: int) -> BlockRecord:
        rec = self.blocks.get(key)
        if rec is None:
            rec = BlockRecord(prefix_key=key, parent_key=parent_key, depth=depth)
            self.blocks[key] = rec
        return rec

    def _insert_into_tier(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        rec = self.blocks[key]
        if rec.tier is not None:
            raise RuntimeError(
                f"Tier exclusivity violation: attempting to insert {key} into {tier} while already in {rec.tier}"
            )
        if len(self.tiers[tier]) >= self.config.tier_capacity_blocks(tier):
            raise RuntimeError(f"Capacity violation: tier {tier} is already full before inserting {key}")

        self.tiers[tier].add(key)
        rec.tier = tier
        p = rec.parent_key
        if p is not None:
            cmap = self._children_in_tier_count[tier]
            cmap[p] = cmap.get(p, 0) + 1

        self.policy.on_insert(tier, key, now_ms, is_promotion=is_promotion, is_prefetch=is_prefetch)

    def _remove_from_tier(self, tier: str, key: str) -> None:
        rec = self.blocks[key]
        if rec.tier != tier or key not in self.tiers[tier]:
            raise RuntimeError(f"Cannot remove {key} from {tier}: current tier is {rec.tier}")
        self.tiers[tier].remove(key)
        rec.tier = None
        self.policy.on_remove(tier, key)

        p = rec.parent_key
        if p is not None:
            cmap = self._children_in_tier_count[tier]
            new_cnt = cmap.get(p, 0) - 1
            if new_cnt <= 0:
                cmap.pop(p, None)
                if p in self.tiers[tier]:
                    self.policy.on_become_leaf(tier, p)
            else:
                cmap[p] = new_cnt

    def _mark_l3_persisted(self, key: str) -> None:
        cap = self.config.l3_capacity_blocks
        if cap <= 0:
            return
        self._l3_persisted[key] = None
        self._l3_persisted.move_to_end(key)
        self.blocks[key].resident_in_l3 = True
        while len(self._l3_persisted) > cap:
            evict_shadow: str | None = None
            for candidate in self._l3_persisted:
                if candidate not in self.tiers["L3"]:
                    evict_shadow = candidate
                    break
            if evict_shadow is None:
                break
            self._clear_l3_persisted(evict_shadow)

    def _clear_l3_persisted(self, key: str) -> None:
        self._l3_persisted.pop(key, None)
        rec = self.blocks.get(key)
        if rec is not None:
            rec.resident_in_l3 = False
            rec.l3_ready_ms = 0.0

    def _demote_to_l3(self, victim: str, now_ms: float, prior_ready_ms: float) -> None:
        cfg = self.config
        bpb = cfg.kv_bytes_per_block
        rec = self.blocks[victim]
        self._ensure_tier_space("L3", now_ms)
        self._insert_into_tier("L3", victim, now_ms, is_promotion=False)
        if rec.resident_in_l3:
            # Immutable content-addressed KV block already persisted in L3:
            # metadata-only relink with zero physical NVMe write bytes and zero NVMe bus queuing.
            self.l3_clean_relink_bytes += bpb
            self._mark_l3_persisted(victim)
            if rec.l3_ready_ms > now_ms:
                rec.ready_ms = rec.l3_ready_ms
                rec.ready_source = "wb_l3"
            else:
                rec.ready_ms = 0.0
                rec.ready_source = ""
        else:
            self.l3_write_bytes += bpb
            self._step_evicted_l2_to_l3 += 1
            # Shared NVMe bus serializes L3 reads and new L2->L3 writebacks with upstream ready_ms
            overhead = 0.0 if self._burst_nvme_wb_event_id == self._current_event_seq else cfg.l3_access_overhead_ms
            self._burst_nvme_wb_event_id = self._current_event_seq
            nvme_ms = overhead + (bpb / cfg.l3_nvme_bw_bytes_per_s) * 1000.0
            nvme_done = self._nvme_bus.schedule(now_ms, prior_ready_ms, nvme_ms, source="wb_nvme")
            rec.ready_ms = nvme_done
            rec.l3_ready_ms = nvme_done
            rec.ready_source = "wb_l3"
            self._mark_l3_persisted(victim)

    def _evict_specific(self, tier: str, victim: str, now_ms: float) -> None:
        rec = self.blocks[victim]
        if rec.ref_count > 0:
            raise RuntimeError(f"Refcount violation: attempted to evict active block {victim} from {tier}")
        if self.policy.leaf_only and not self.is_tier_leaf(tier, victim):
            raise RuntimeError(
                f"Radix leaf violation ({self.policy.name}): evicted non-leaf {victim} from {tier} "
                f"(tier_child_count={self.tier_child_count(tier, victim)})"
            )

        cfg = self.config
        bpb = cfg.kv_bytes_per_block
        prior_ready_ms = rec.ready_ms
        if tier == "L1" and len(rec.owners) > 0:
            self.live_evictions += 1
        self._remove_from_tier(tier, victim)
        if tier == "L1" and rec.prefetched_unconsumed:
            self.wasted_prefetch_bytes += bpb
            rec.prefetched_unconsumed = False
            self.policy.on_prefetch_outcome(consumed=False)

        if tier == "L1":
            if cfg.l2_capacity_blocks > 0:
                self._ensure_tier_space("L2", now_ms)
                self._insert_into_tier("L2", victim, now_ms, is_promotion=False)
                self.l2_write_bytes += bpb
                self._step_evicted_l1_to_l2 += 1
                # Full-duplex PCIe Gen5 D2H writeback clock (strict non-overlapping interval scheduling)
                overhead = 0.0 if self._burst_d2h_event_id == self._current_event_seq else cfg.l2_access_overhead_ms
                self._burst_d2h_event_id = self._current_event_seq
                d2h_ms = overhead + (bpb / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
                d2h_done = self._pcie_d2h_bus.schedule(now_ms, prior_ready_ms, d2h_ms, source="wb_d2h")
                rec.ready_ms = d2h_done
                rec.ready_source = "wb_l2"
            elif cfg.l3_capacity_blocks > 0:
                self._demote_to_l3(victim, now_ms, prior_ready_ms)
        elif tier == "L2":
            if cfg.l3_capacity_blocks > 0:
                self._demote_to_l3(victim, now_ms, prior_ready_ms)
        else:
            # Evicted out of L3 SSD: physical SSD block reclaimed
            self._clear_l3_persisted(victim)
            rec.ready_ms = 0.0
            rec.ready_source = ""

    def _ensure_tier_space(self, tier: str, now_ms: float) -> None:
        cap = self.config.tier_capacity_blocks(tier)
        while len(self.tiers[tier]) >= cap:
            victim = self.policy.select_victim(tier, now_ms)
            self._evict_specific(tier, victim, now_ms)

    def _update_watermarks(self, now_ms: float) -> None:
        l1_b = self.tier_used_bytes("L1")
        l2_b = self.tier_used_bytes("L2")
        l3_b = self.tier_used_bytes("L3")
        pin_b = self.policy.get_pinned_l1_bytes(now_ms)
        if l1_b > self.peak_l1_used_bytes:
            self.peak_l1_used_bytes = l1_b
        if l2_b > self.peak_l2_used_bytes:
            self.peak_l2_used_bytes = l2_b
        if l3_b > self.peak_l3_used_bytes:
            self.peak_l3_used_bytes = l3_b
        if pin_b > self.peak_l1_pinned_bytes:
            self.peak_l1_pinned_bytes = pin_b

    def verify_invariants(self, now_ms: float, *, deep: bool = False) -> None:
        """Strictly verify byte conservation, tier exclusivity, refcount zero-leak, and pin cap."""
        bpb = self.config.kv_bytes_per_block

        # 1. Byte conservation per tier
        for tier in TIERS:
            used = len(self.tiers[tier]) * bpb
            cap = self.config.tier_capacity_bytes(tier)
            if not (0 <= used <= cap):
                raise AssertionError(f"Byte conservation violated in {tier}: used={used}, cap={cap}")

        # 2. Tier exclusivity
        l1, l2, l3 = self.tiers["L1"], self.tiers["L2"], self.tiers["L3"]
        if (l1 & l2) or (l1 & l3) or (l2 & l3):
            raise AssertionError("Tier exclusivity violated: a prefix_key resides in multiple tiers")

        # 3. Dynamic pin budget upper bound (no hardcoded 0.50 ratio; pure read-only check)
        pinned_bytes = self.policy.get_pinned_l1_bytes(now_ms)
        max_pin_bytes = self.policy.get_pin_budget_bytes(now_ms)
        if not (0 <= pinned_bytes <= max_pin_bytes <= self.config.l1_hbm_capacity_bytes):
            raise AssertionError(
                f"Dynamic pin budget violated: pinned={pinned_bytes}, budget={max_pin_bytes}, "
                f"l1_cap={self.config.l1_hbm_capacity_bytes}"
            )

        # 4. Refcount zero-leak & tier metadata alignment
        for tier in TIERS:
            for k in self.tiers[tier]:
                rec = self.blocks[k]
                if rec.tier != tier:
                    raise AssertionError(f"Block {k} in tier set {tier} but rec.tier={rec.tier}")
                if rec.ref_count != 0:
                    raise AssertionError(f"Refcount leak on resident block {k}: ref_count={rec.ref_count}")

        if deep:
            total_refs = 0
            for k, rec in self.blocks.items():
                total_refs += rec.ref_count
                if rec.tier is not None and k not in self.tiers[rec.tier]:
                    raise AssertionError(f"Block {k} claims tier {rec.tier} but absent from tier set")
            if total_refs != 0:
                raise AssertionError(f"Refcount leak across block table: sum(ref_count)={total_refs}")

            # Verify exact children_in_tier_count and Radix tier-rank monotonicity
            tier_rank = {"L1": 1, "L2": 2, "L3": 3, None: 4}
            for tier in TIERS:
                recomputed: dict[str, int] = {}
                for k in self.tiers[tier]:
                    p = self.blocks[k].parent_key
                    if p is not None:
                        recomputed[p] = recomputed.get(p, 0) + 1
                    if self.policy.leaf_only and p is not None:
                        p_rec = self.blocks[p]
                        if tier_rank[p_rec.tier] > tier_rank[tier]:
                            raise AssertionError(
                                f"Radix hierarchy violated ({self.policy.name}): parent {p} in {p_rec.tier} "
                                f"below child {k} in {tier}"
                            )
                if recomputed != self._children_in_tier_count[tier]:
                    raise AssertionError(f"children_in_tier_count mismatch in {tier}")

            # Verify bounded physical L3 SSD residency ledger consistency
            if len(self._l3_persisted) > self.config.l3_capacity_blocks:
                raise AssertionError(
                    f"Physical L3 persisted ledger overflow: {len(self._l3_persisted)} > {self.config.l3_capacity_blocks}"
                )
            for k in self.tiers["L3"]:
                if not self.blocks[k].resident_in_l3 or k not in self._l3_persisted:
                    raise AssertionError(f"L3 resident block {k} missing resident_in_l3 / _l3_persisted tracking")
            for k in self._l3_persisted:
                if not self.blocks[k].resident_in_l3:
                    raise AssertionError(f"Block {k} in _l3_persisted but resident_in_l3=False")

    def _resolve_event_prefix_keys(self, event: TraceEvent) -> list[str]:
        if event.block_ids:
            return compute_prefix_keys(event.block_ids)
        return list(self._branch_last_prefix.get((event.session_id, event.branch_id), []))

    def _handle_llm_step(self, event: TraceEvent) -> StepRecord:
        now_ms = event.timestamp_ms
        cfg = self.config
        bpb = cfg.kv_bytes_per_block

        prompt_keys = compute_prefix_keys(event.block_ids)
        output_keys = (
            compute_prefix_keys(event.output_block_ids, parent_prefix_key=prompt_keys[-1])
            if event.output_block_ids
            else []
        )
        all_seq_keys = prompt_keys + output_keys

        req_bytes = len(all_seq_keys) * bpb
        if req_bytes > cfg.l1_hbm_capacity_bytes:
            raise ValueError(
                f"Request {event.event_id} requires {req_bytes} bytes ({len(all_seq_keys)} blocks) "
                f"which exceeds L1 capacity {cfg.l1_hbm_capacity_bytes} bytes"
            )

        self.policy.on_llm_step_start(event, prompt_keys, now_ms)

        # 1. Longest contiguous prefix match across L1 U L2 U L3
        l1_hit_keys: list[str] = []
        l2_hit_keys: list[str] = []
        l3_hit_keys: list[str] = []
        first_miss = len(prompt_keys)
        for idx, k in enumerate(prompt_keys):
            rec = self.blocks.get(k)
            if rec is None or rec.tier is None:
                first_miss = idx
                break
            if rec.tier == "L1":
                l1_hit_keys.append(k)
            elif rec.tier == "L2":
                l2_hit_keys.append(k)
            elif rec.tier == "L3":
                l3_hit_keys.append(k)
            else:
                first_miss = idx
                break

        hit_keys = prompt_keys[:first_miss]
        recompute_keys = prompt_keys[first_miss:]

        # 2. Unified KV readiness barrier across in-flight L1 blocks (prefetch, demand promotion, prefill/output KV)
        inflight_l2_ready_ms = 0.0
        inflight_l3_ready_ms = 0.0
        inflight_prefill_ready_ms = 0.0
        for k in l1_hit_keys:
            rec = self.blocks[k]
            if rec.prefetched_unconsumed:
                rec.prefetched_unconsumed = False
                self.policy.on_prefetch_outcome(consumed=True)
            if rec.ready_ms > now_ms:
                if rec.ready_source in ("prefetch", "l2_promote"):
                    if rec.ready_ms > inflight_l2_ready_ms:
                        inflight_l2_ready_ms = rec.ready_ms
                elif rec.ready_source == "l3_promote":
                    if rec.ready_ms > inflight_l3_ready_ms:
                        inflight_l3_ready_ms = rec.ready_ms
                else:
                    if rec.ready_ms > inflight_prefill_ready_ms:
                        inflight_prefill_ready_ms = rec.ready_ms

        # 3. Causal serialized PCIe H2D (L2->L1) and 2-hop NVMe -> Host DRAM -> PCIe H2D (L3->L1) transfer latency
        l2_fetch_bytes = len(l2_hit_keys) * bpb
        l2_done_ms = now_ms
        if l2_fetch_bytes > 0:
            max_l2_dep_ms = max((self.blocks[k].ready_ms for k in l2_hit_keys), default=0.0)
            l2_transfer_ms = cfg.l2_access_overhead_ms + (l2_fetch_bytes / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
            l2_done_ms, pf_extra_l2 = self._pcie_h2d_bus.schedule_with_attribution(
                now_ms, max_l2_dep_ms, l2_transfer_ms, source="demand", blocker_source="prefetch"
            )
            self.demand_stall_attributed_to_prefetch_ms += pf_extra_l2
            l2_stall_ms = max(
                l2_done_ms - now_ms,
                max(0.0, inflight_l2_ready_ms - now_ms),
            )
            self.l2_read_bytes += l2_fetch_bytes
        elif inflight_l2_ready_ms > now_ms:
            l2_stall_ms = inflight_l2_ready_ms - now_ms
            l2_done_ms = inflight_l2_ready_ms
        else:
            l2_stall_ms = 0.0

        l3_fetch_bytes = len(l3_hit_keys) * bpb
        l3_done_ms = now_ms
        if l3_fetch_bytes > 0:
            # 2-hop physical L3 read path:
            # Hop 1: Shared NVMe SSD -> Host DRAM
            max_l3_dep_ms = max((self.blocks[k].ready_ms for k in l3_hit_keys), default=0.0)
            nvme_transfer_ms = cfg.l3_access_overhead_ms + (l3_fetch_bytes / cfg.l3_nvme_bw_bytes_per_s) * 1000.0
            nvme_done_ms = self._nvme_bus.schedule(now_ms, max_l3_dep_ms, nvme_transfer_ms, source="l3_hop1")

            # Hop 2: Host DRAM -> Full-Duplex PCIe H2D -> GPU HBM
            h2d_transfer_ms = cfg.l2_access_overhead_ms + (l3_fetch_bytes / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
            l3_done_ms, pf_extra_l3 = self._pcie_h2d_bus.schedule_with_attribution(
                now_ms, nvme_done_ms, h2d_transfer_ms, source="l3_hop2", blocker_source="prefetch"
            )
            self.demand_stall_attributed_to_prefetch_ms += pf_extra_l3

            l3_stall_ms = max(
                l3_done_ms - now_ms,
                max(0.0, inflight_l3_ready_ms - now_ms),
            )
            self.l3_read_bytes += l3_fetch_bytes
            for k in l3_hit_keys:
                self._mark_l3_persisted(k)
        elif inflight_l3_ready_ms > now_ms:
            l3_stall_ms = inflight_l3_ready_ms - now_ms
            l3_done_ms = inflight_l3_ready_ms
        else:
            l3_stall_ms = 0.0

        inflight_prefill_wait_ms = max(0.0, inflight_prefill_ready_ms - now_ms)

        # 4. Prefill latency, optional chunked compute-transfer overlap, and per-block decode readiness
        matched_blocks = len(hit_keys)
        matched_prefix_tokens = min(event.prompt_tokens, matched_blocks * cfg.block_size_tokens)
        uncached_tokens = event.prompt_tokens - matched_prefix_tokens
        prefill_ms = (uncached_tokens / cfg.prefill_tokens_per_s) * 1000.0 * cfg.prefill_recompute_multiplier
        kv_ready_wait_ms = max(l2_stall_ms, l3_stall_ms, inflight_prefill_wait_ms)
        if cfg.chunked_prefill_overlap and kv_ready_wait_ms > 0.0 and prefill_ms > 0.0:
            chunk_blks = min(len(recompute_keys), max(1, 256 // cfg.block_size_tokens))
            first_chunk_prefill = min(prefill_ms, cfg.block_recompute_ms(chunk_blks))
            first_blk_kv = min(
                kv_ready_wait_ms,
                cfg.block_l3_fetch_ms(1) if l3_fetch_bytes > 0 else cfg.block_l2_fetch_ms(1),
            )
            exec_span_ms = max(kv_ready_wait_ms + first_chunk_prefill, first_blk_kv + prefill_ms)
        else:
            exec_span_ms = kv_ready_wait_ms + prefill_ms
        prefill_done_ms = now_ms + exec_span_ms
        ttft_ms = cfg.engine_overhead_ms + cfg.base_decode_step_ms + exec_span_ms
        effective_out_tokens = event.output_tokens if event.output_tokens > 0 else len(output_keys) * cfg.block_size_tokens
        output_ready_by_key: dict[str, float] = {}
        for out_idx, out_k in enumerate(output_keys):
            cum_tokens = min(effective_out_tokens, (out_idx + 1) * cfg.block_size_tokens)
            additional_decode_steps = max(0, cum_tokens - 1)
            output_ready_by_key[out_k] = now_ms + ttft_ms + additional_decode_steps * cfg.base_decode_step_ms

        # 5. Ensure metadata records exist and clear any orphaned L2/L3 copies of recomputed/output keys
        seq_records: list[BlockRecord] = []
        parent_key: str | None = None
        for depth, k in enumerate(all_seq_keys):
            rec = self._get_or_create_block(k, parent_key, depth)
            seq_records.append(rec)
            parent_key = k

        recompute_and_output = recompute_keys + output_keys
        for k in recompute_and_output:
            rec = self.blocks[k]
            if rec.tier in ("L2", "L3"):
                # Orphaned stale copy below a flat-policy prefix miss: drop before GPU overwrite
                self._remove_from_tier(rec.tier, k)

        # Acquire ref_count on entire active sequence (prefix-closed) so active blocks can never be evicted
        for rec in seq_records:
            rec.ref_count += 1

        # Online policy stays strictly causal: only knows sessions that already emitted TOOL_CALL_EMIT.
        # Offline background bystander metrics are stratified strictly post-run by true session class!
        is_tool_sess = event.session_id in self._tool_sessions
        for rk in recompute_keys:
            if rk in self._shed_keys:
                self.shed_reuse_recompute_bytes += bpb

        # Update online request/output EWMA for dynamic L1 decode/prefill reserve
        req_len = float(len(all_seq_keys))
        out_len = float(max(1, len(output_keys)))
        self._ewma_req_blocks = req_len if self._ewma_req_blocks == 0.0 else 0.85 * self._ewma_req_blocks + 0.15 * req_len
        self._ewma_out_blocks = out_len if self._ewma_out_blocks == 0.0 else 0.85 * self._ewma_out_blocks + 0.15 * out_len

        try:
            # Touch L1 hits and promote L2/L3 hits in causal prefix order (updating unified ready_ms)
            reloaded_tier: str | None = None
            for k in hit_keys:
                rec = self.blocks[k]
                if rec.tier == "L1":
                    self.policy.on_hit("L1", k, now_ms)
                elif rec.tier in ("L2", "L3"):
                    old_tier = rec.tier
                    reloaded_tier = "L3" if (old_tier == "L3" or reloaded_tier == "L3") else "L2"
                    self._remove_from_tier(old_tier, k)
                    self._ensure_tier_space("L1", now_ms)
                    self._insert_into_tier("L1", k, now_ms, is_promotion=True)
                    if old_tier == "L2":
                        rec.ready_ms = l2_done_ms
                        rec.ready_source = "l2_promote"
                    else:
                        rec.ready_ms = l3_done_ms
                        rec.ready_source = "l3_promote"
            if reloaded_tier is not None:
                self.policy.on_step_reloaded(reloaded_tier, now_ms, is_tool_session=is_tool_sess)

            # Materialize recomputed prompt suffix + generated output KV blocks into L1 with exact ready_ms
            output_key_set = set(output_keys)
            for k in recompute_and_output:
                rec = self.blocks[k]
                if rec.tier == "L1":
                    if rec.prefetched_unconsumed:
                        self.wasted_prefetch_bytes += bpb
                        rec.prefetched_unconsumed = False
                        self.policy.on_prefetch_outcome(consumed=False)
                    self.policy.on_hit("L1", k, now_ms)
                else:
                    self._ensure_tier_space("L1", now_ms)
                    self._insert_into_tier("L1", k, now_ms, is_promotion=False)
                if k in output_key_set:
                    rec.ready_ms = output_ready_by_key[k]
                    rec.ready_source = "decode"
                else:
                    rec.ready_ms = prefill_done_ms
                    rec.ready_source = "prefill"

            # Update causal ownership & private-suffix classification
            owner_key = (event.session_id, event.branch_id)
            bset = self._branch_blocks.setdefault(owner_key, set())
            self._session_branches.setdefault(event.session_id, set()).add(event.branch_id)
            in_session_suffix = False
            is_child_or_branch = (event.parent_session_id is not None) or (event.branch_id != "main")
            for rec in seq_records:
                newly_seen = len(rec.seen_sessions) == 0
                rec.owners.add(owner_key)
                rec.seen_sessions.add(event.session_id)
                bset.add(rec.prefix_key)
                if len(rec.seen_sessions) > 1:
                    rec.is_private_suffix = False
                elif rec.prefix_key in output_key_set:
                    rec.is_private_suffix = True
                    in_session_suffix = True
                elif in_session_suffix:
                    rec.is_private_suffix = True
                elif rec.is_private_suffix:
                    in_session_suffix = True
                elif is_child_or_branch and newly_seen:
                    rec.is_private_suffix = True
            self._branch_last_prefix[owner_key] = all_seq_keys
        finally:
            for rec in seq_records:
                rec.ref_count -= 1

        self.policy.on_step_end(now_ms)

        return StepRecord(
            event_id=event.event_id,
            timestamp_ms=now_ms,
            session_id=event.session_id,
            branch_id=event.branch_id,
            phase=event.phase,
            prompt_tokens=event.prompt_tokens,
            output_tokens=event.output_tokens,
            prompt_blocks=len(prompt_keys),
            l1_hit_blocks=len(l1_hit_keys),
            l2_hit_blocks=len(l2_hit_keys),
            l3_hit_blocks=len(l3_hit_keys),
            recompute_blocks=len(recompute_keys),
            uncached_tokens=uncached_tokens,
            l2_stall_ms=l2_stall_ms,
            l3_stall_ms=l3_stall_ms,
            prefill_ms=prefill_ms,
            ttft_ms=ttft_ms,
        )

    def _handle_prefetch_hint(self, event: TraceEvent) -> int:
        now_ms = event.timestamp_ms
        cfg = self.config
        bpb = cfg.kv_bytes_per_block

        prefix_keys = self._resolve_event_prefix_keys(event)
        target_l2_keys = self.policy.on_prefetch_hint(event, prefix_keys, now_ms)
        if not target_l2_keys:
            return 0

        # Pin active contiguous prefix during promotion so later prefetched blocks never evict earlier ones
        target_set = set(target_l2_keys)
        last_idx = -1
        for idx, k in enumerate(prefix_keys):
            if k in target_set:
                last_idx = idx
        guard_keys = [k for k in prefix_keys[: last_idx + 1] if k in self.blocks]
        for k in guard_keys:
            self.blocks[k].ref_count += 1

        promoted: list[str] = []
        max_pf_dep_ms = 0.0
        try:
            for k in target_l2_keys:
                rec = self.blocks.get(k)
                if rec is None or rec.tier != "L2":
                    continue
                if rec.ready_ms > max_pf_dep_ms:
                    max_pf_dep_ms = rec.ready_ms
                if len(self.tiers["L1"]) >= cfg.l1_capacity_blocks:
                    victim = self.policy.select_prefetch_eviction_victim(now_ms)
                    if victim is None:
                        break
                    # P0-01 FIX: Pop target k out of L2 FIRST so its L2 slot is freed before demoting L1 victim!
                    self._remove_from_tier("L2", k)
                    self._evict_specific("L1", victim, now_ms)
                    self._insert_into_tier("L1", k, now_ms, is_promotion=True, is_prefetch=True)
                else:
                    self._remove_from_tier("L2", k)
                    self._insert_into_tier("L1", k, now_ms, is_promotion=True, is_prefetch=True)
                promoted.append(k)
        finally:
            for k in guard_keys:
                self.blocks[k].ref_count -= 1

        if promoted:
            pf_bytes = len(promoted) * bpb
            dma_ms = cfg.l2_access_overhead_ms + (pf_bytes / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
            pf_done_ms = self._pcie_h2d_bus.schedule(now_ms, max_pf_dep_ms, dma_ms, source="prefetch")
            self.l2_read_bytes += pf_bytes
            self.prefetch_bytes += pf_bytes
            for k in promoted:
                rec = self.blocks[k]
                rec.prefetched_unconsumed = True
                rec.ready_ms = pf_done_ms
                rec.ready_source = "prefetch"
        self.policy.on_step_end(now_ms)
        return len(promoted)

    def _handle_branch_pruned(self, event: TraceEvent) -> int:
        now_ms = event.timestamp_ms
        bpb = self.config.kv_bytes_per_block
        owner_key = (event.session_id, event.branch_id)
        owned = self._branch_blocks.pop(owner_key, set())
        self._branch_last_prefix.pop(owner_key, None)
        if event.session_id in self._session_branches:
            self._session_branches[event.session_id].discard(event.branch_id)

        unshared: list[str] = []
        for k in owned:
            rec = self.blocks.get(k)
            if rec is None:
                continue
            rec.owners.discard(owner_key)
            if not rec.owners and rec.ref_count == 0 and rec.tier is not None:
                unshared.append(k)

        shed_candidates = self.policy.on_branch_pruned(event, unshared, now_ms)
        shed_count = 0
        for k in shed_candidates:
            rec = self.blocks.get(k)
            if rec is None or rec.tier is None or rec.ref_count != 0 or rec.owners:
                continue
            # Strictly shed leaves only so shared or non-leaf trunks are never orphaned
            if self._has_child_in_any_tier(k):
                continue
            old_tier = rec.tier
            self._remove_from_tier(old_tier, k)
            self._clear_l3_persisted(k)
            self._shed_keys.add(k)
            if old_tier == "L1" and rec.prefetched_unconsumed:
                self.wasted_prefetch_bytes += bpb
                rec.prefetched_unconsumed = False
                self.policy.on_prefetch_outcome(consumed=False)
            self.shed_bytes += bpb
            shed_count += 1
        return shed_count

    def _handle_session_complete(self, event: TraceEvent) -> None:
        now_ms = event.timestamp_ms
        branches = self._session_branches.pop(event.session_id, set())
        session_all: set[str] = set()
        for bid in branches:
            owner_key = (event.session_id, bid)
            owned = self._branch_blocks.pop(owner_key, set())
            self._branch_last_prefix.pop(owner_key, None)
            for k in owned:
                rec = self.blocks.get(k)
                if rec is not None:
                    rec.owners.discard(owner_key)
                    session_all.add(k)

        private_suffix_keys: list[str] = []
        unshared_prompt_keys: list[str] = []
        for k in session_all:
            rec = self.blocks.get(k)
            if rec is None or rec.owners or len(rec.seen_sessions) > 1:
                continue
            if rec.is_private_suffix:
                private_suffix_keys.append(k)
            else:
                unshared_prompt_keys.append(k)
        self.policy.on_session_complete(
            event, private_suffix_keys, unshared_prompt_keys, list(session_all), now_ms
        )

    def _snapshot_radix_branches(
        self,
        evt: TraceEvent,
        now_ms: float,
        *,
        max_branches: int = 10,
    ) -> tuple[dict[str, Any], ...]:
        """Extract compact ground-truth active Radix-Tree branch telemetry for 60fps UI replay."""
        active_pins = self.policy.pinned_l1_keys(now_ms)
        candidates: list[tuple[float, tuple[str, str]]] = []
        for owner_key, prefix_keys in self._branch_last_prefix.items():
            if not prefix_keys:
                continue
            seen_ts = self._branch_last_seen.get(owner_key, (0.0, "REASONING_STEP", None))[0]
            boost = 1e9 if owner_key == (evt.session_id, evt.branch_id) else 0.0
            candidates.append((seen_ts + boost, owner_key))
        candidates.sort(key=lambda item: item[0], reverse=True)

        result: list[dict[str, Any]] = []
        for _, owner_key in candidates[:max_branches]:
            sid, bid = owner_key
            prefix_keys = self._branch_last_prefix.get(owner_key, [])
            l1_n = 0
            l2_n = 0
            l3_n = 0
            shared_n = 0
            pinned_n = 0
            for k in prefix_keys:
                rec = self.blocks.get(k)
                if rec is None:
                    continue
                if len(rec.seen_sessions) > 1:
                    shared_n += 1
                if rec.tier == "L1":
                    l1_n += 1
                    if k in active_pins:
                        pinned_n += 1
                elif rec.tier == "L2":
                    l2_n += 1
                elif rec.tier == "L3":
                    l3_n += 1
            _, phase, parent_sid = self._branch_last_seen.get(owner_key, (now_ms, "REASONING_STEP", None))
            label = sid if bid == "main" else f"{sid}:{bid}"
            result.append(
                {
                    "id": label,
                    "parent": parent_sid or "ROOT",
                    "phase": phase,
                    "total": len(prefix_keys),
                    "shared": shared_n,
                    "l1": l1_n,
                    "l2": l2_n,
                    "l3": l3_n,
                    "pinned": pinned_n,
                    "active": owner_key == (evt.session_id, evt.branch_id),
                }
            )
        return tuple(result)

    def run(
        self,
        events: Sequence[TraceEvent],
        *,
        verify_invariants: bool = False,
        deep_invariants: bool = False,
        record_timeline: bool = False,
        signal_noise: SignalNoiseConfig | None = None,
        hooks_enabled: bool = True,
        pristine_events: Sequence[TraceEvent] | None = None,
        ground_truth_agentic_sessions: AbstractSet[str] | None = None,
        step_observer: Callable[[int, TraceEvent, "KVCacheSimulator", StepRecord | None], None] | None = None,
    ) -> SimulationResult:
        """Execute the full causal trace through the 3-tier simulator."""
        raw_validated = validate_trace_events(events)

        # RP-P1-02 FIX: Compute ground-truth session workload classification from pristine trace
        # metadata BEFORE hooks-off stripping or signal perturbation drops/corrupts lifecycle hooks.
        # Online policies strictly observe `validated` only (zero future or pristine leakage).
        if ground_truth_agentic_sessions is not None:
            agentic_lifecycle_sessions = frozenset(ground_truth_agentic_sessions)
        elif pristine_events is not None:
            agentic_lifecycle_sessions = classify_agentic_lifecycle_sessions(
                validate_trace_events(pristine_events)
            )
        else:
            agentic_lifecycle_sessions = classify_agentic_lifecycle_sessions(raw_validated)

        if not hooks_enabled:
            validated = [e for e in raw_validated if e.event_type == "LLM_STEP"]
        elif signal_noise is not None and not signal_noise.is_ideal:
            validated, _ = apply_signal_imperfections(raw_validated, signal_noise)
        else:
            validated = raw_validated
        regime = validated[0].regime if validated else (raw_validated[0].regime if raw_validated else "empty")

        steps: list[StepRecord] = []
        timeline: list[TimelineFrame] = []
        unique_prompt_keys: set[str] = set()

        total_prompt_blocks = 0
        total_prompt_tokens = 0
        l1_hit_blocks = 0
        l2_hit_blocks = 0
        l3_hit_blocks = 0
        recompute_blocks = 0
        running_ttfts: list[float] = []
        last_ts = 0.0

        for idx, evt in enumerate(validated):
            last_ts = evt.timestamp_ms
            self._current_event_seq = idx
            self.policy.on_tick(evt.timestamp_ms)
            self._step_evicted_l1_to_l2 = 0
            self._step_evicted_l2_to_l3 = 0
            step_l1_hit = 0
            step_l2_hit = 0
            step_l3_hit = 0
            step_recomp = 0
            step_ttft = 0.0
            step_l2_stall = 0.0
            step_l3_stall = 0.0
            step_prefill = 0.0
            step_shed = 0
            step_prefetch = 0

            self._branch_last_seen[(evt.session_id, evt.branch_id)] = (
                evt.timestamp_ms,
                evt.phase,
                evt.parent_session_id,
            )

            step_record: StepRecord | None = None
            if evt.event_type == "LLM_STEP":
                step = self._handle_llm_step(evt)
                step_record = step
                steps.append(step)
                running_ttfts.append(step.ttft_ms)
                unique_prompt_keys.update(compute_prefix_keys(evt.block_ids))
                total_prompt_blocks += step.prompt_blocks
                total_prompt_tokens += step.prompt_tokens
                l1_hit_blocks += step.l1_hit_blocks
                l2_hit_blocks += step.l2_hit_blocks
                l3_hit_blocks += step.l3_hit_blocks
                recompute_blocks += step.recompute_blocks
                step_l1_hit = step.l1_hit_blocks
                step_l2_hit = step.l2_hit_blocks
                step_l3_hit = step.l3_hit_blocks
                step_recomp = step.recompute_blocks
                step_ttft = step.ttft_ms
                step_l2_stall = step.l2_stall_ms
                step_l3_stall = step.l3_stall_ms
                step_prefill = step.prefill_ms
            elif evt.event_type == "TOOL_CALL_EMIT":
                self._tool_sessions.add(evt.session_id)
                prefix_keys = self._resolve_event_prefix_keys(evt)
                self.policy.on_tool_call_emit(evt, prefix_keys, evt.timestamp_ms)
            elif evt.event_type == "PREFETCH_HINT":
                step_prefetch = self._handle_prefetch_hint(evt)
            elif evt.event_type == "SUBAGENT_FANOUT":
                prefix_keys = self._resolve_event_prefix_keys(evt)
                self.policy.on_subagent_fanout(evt, prefix_keys, evt.timestamp_ms)
            elif evt.event_type == "BRANCH_PRUNED":
                step_shed = self._handle_branch_pruned(evt)
            elif evt.event_type == "SESSION_COMPLETE":
                self._handle_session_complete(evt)

            self._update_watermarks(evt.timestamp_ms)
            if verify_invariants:
                self.verify_invariants(evt.timestamp_ms, deep=deep_invariants)
            if step_observer is not None:
                step_observer(idx, evt, self, step_record)

            if record_timeline:
                timeline.append(
                    TimelineFrame(
                        event_index=idx,
                        timestamp_ms=evt.timestamp_ms,
                        event_type=evt.event_type,
                        session_id=evt.session_id,
                        branch_id=evt.branch_id,
                        phase=evt.phase,
                        l1_used_gib=self.tier_used_bytes("L1") / GIB,
                        l2_used_gib=self.tier_used_bytes("L2") / GIB,
                        l3_used_gib=self.tier_used_bytes("L3") / GIB,
                        l1_pinned_gib=self.policy.get_pinned_l1_bytes(evt.timestamp_ms) / GIB,
                        l1_hit_blocks=step_l1_hit,
                        l2_hit_blocks=step_l2_hit,
                        l3_hit_blocks=step_l3_hit,
                        recompute_blocks=step_recomp,
                        ttft_ms=step_ttft,
                        cumulative_l3_read_gib=self.l3_read_bytes / GIB,
                        shed_blocks=step_shed,
                        prefetch_blocks=step_prefetch,
                        evicted_l1_to_l2=self._step_evicted_l1_to_l2,
                        evicted_l2_to_l3=self._step_evicted_l2_to_l3,
                        l2_stall_ms=step_l2_stall,
                        l3_stall_ms=step_l3_stall,
                        prefill_ms=step_prefill,
                        running_p95_ms=percentile(running_ttfts, 95.0) if running_ttfts else None,
                        running_l1_hit_rate=(l1_hit_blocks / total_prompt_blocks) if total_prompt_blocks > 0 else 0.0,
                        cumulative_shed_gib=self.shed_bytes / GIB,
                        cumulative_prefetch_gib=self.prefetch_bytes / GIB,
                        radix_branches=self._snapshot_radix_branches(evt, evt.timestamp_ms),
                    )
                )

        # Account for any prefetched blocks that remained unused at end of run
        bpb = self.config.kv_bytes_per_block
        for k in self.tiers["L1"]:
            rec = self.blocks[k]
            if rec.prefetched_unconsumed:
                self.wasted_prefetch_bytes += bpb
                rec.prefetched_unconsumed = False
                self.policy.on_prefetch_outcome(consumed=False)

        # Always run final tick & deep invariant verification at end of simulation
        self.policy.on_tick(last_ts)
        self.verify_invariants(last_ts, deep=True)

        ttfts = [s.ttft_ms for s in steps]
        denom_blocks = total_prompt_blocks if total_prompt_blocks > 0 else 1
        total_unique_prompt_kv_bytes = len(unique_prompt_keys) * bpb
        l3_read_amp = (
            self.l3_read_bytes / total_unique_prompt_kv_bytes
            if total_unique_prompt_kv_bytes > 0
            else 0.0
        )

        # RP-P1-02 FIX: Strictly stratify offline background/bystander metrics using pristine
        # ground-truth session classes computed BEFORE hook stripping / perturbation.
        # (Zero future or pristine info leaks into online causal policy execution.)
        bg_steps = [s for s in steps if s.session_id not in agentic_lifecycle_sessions]
        bg_l1_hit_blocks = sum(s.l1_hit_blocks for s in bg_steps)
        bg_prompt_blocks = sum(s.prompt_blocks for s in bg_steps)
        bg_ttfts = [s.ttft_ms for s in bg_steps]
        self._non_pinned_l1_hit_blocks = bg_l1_hit_blocks
        self._non_pinned_prompt_blocks = bg_prompt_blocks

        return SimulationResult(
            regime=regime,
            policy=self.policy.name,
            config=self.config,
            num_events=len(validated),
            num_llm_steps=len(steps),
            total_prompt_blocks=total_prompt_blocks,
            total_prompt_tokens=total_prompt_tokens,
            total_unique_prompt_kv_bytes=total_unique_prompt_kv_bytes,
            l1_hit_blocks=l1_hit_blocks,
            l2_hit_blocks=l2_hit_blocks,
            l3_hit_blocks=l3_hit_blocks,
            recompute_blocks=recompute_blocks,
            l1_hit_rate=(l1_hit_blocks / denom_blocks) if total_prompt_blocks > 0 else 0.0,
            l2_hit_rate=(l2_hit_blocks / denom_blocks) if total_prompt_blocks > 0 else 0.0,
            l3_hit_rate=(l3_hit_blocks / denom_blocks) if total_prompt_blocks > 0 else 0.0,
            total_prefix_hit_rate=(
                (l1_hit_blocks + l2_hit_blocks + l3_hit_blocks) / denom_blocks
                if total_prompt_blocks > 0
                else 0.0
            ),
            recompute_rate=(recompute_blocks / denom_blocks) if total_prompt_blocks > 0 else 0.0,
            ttft_mean_ms=(sum(ttfts) / len(ttfts)) if ttfts else 0.0,
            ttft_p50_ms=percentile(ttfts, 50.0),
            ttft_p95_ms=percentile(ttfts, 95.0),
            ttft_p99_ms=percentile(ttfts, 99.0),
            ttft_max_ms=max(ttfts) if ttfts else 0.0,
            l2_read_bytes=self.l2_read_bytes,
            l2_write_bytes=self.l2_write_bytes,
            l3_read_bytes=self.l3_read_bytes,
            l3_write_bytes=self.l3_write_bytes,
            l3_clean_relink_bytes=self.l3_clean_relink_bytes,
            prefetch_bytes=self.prefetch_bytes,
            wasted_prefetch_bytes=self.wasted_prefetch_bytes,
            shed_bytes=self.shed_bytes,
            l3_read_amplification=l3_read_amp,
            peak_l1_used_bytes=self.peak_l1_used_bytes,
            peak_l2_used_bytes=self.peak_l2_used_bytes,
            peak_l3_used_bytes=self.peak_l3_used_bytes,
            peak_l1_pinned_bytes=self.peak_l1_pinned_bytes,
            invariants_verified=bool(verify_invariants),
            non_pinned_l1_hit_rate=(bg_l1_hit_blocks / bg_prompt_blocks) if bg_prompt_blocks > 0 else 0.0,
            non_pinned_prompt_blocks=bg_prompt_blocks,
            background_step_count=len(bg_steps),
            background_ttft_mean_ms=(sum(bg_ttfts) / len(bg_ttfts)) if bg_ttfts else 0.0,
            background_ttft_p95_ms=percentile(bg_ttfts, 95.0),
            live_evictions=self.live_evictions,
            demand_stall_attributed_to_prefetch_ms=self.demand_stall_attributed_to_prefetch_ms,
            shed_reuse_recompute_bytes=self.shed_reuse_recompute_bytes,
            policy_diagnostics=self.policy.policy_diagnostics(last_ts),
            steps=steps,
            timeline=timeline,
        )


def simulate_trace(
    events: Sequence[TraceEvent],
    *,
    policy: CachePolicy | str = "PhaseGuard-KV",
    config: HardwareConfig | None = None,
    verify_invariants: bool = False,
    deep_invariants: bool = False,
    record_timeline: bool = False,
    signal_noise: SignalNoiseConfig | None = None,
    hooks_enabled: bool = True,
    pristine_events: Sequence[TraceEvent] | None = None,
    ground_truth_agentic_sessions: AbstractSet[str] | None = None,
) -> SimulationResult:
    """Convenience function to run a single trace simulation."""
    sim = KVCacheSimulator(config=config, policy=policy)
    return sim.run(
        events,
        verify_invariants=verify_invariants,
        deep_invariants=deep_invariants,
        record_timeline=record_timeline,
        signal_noise=signal_noise,
        hooks_enabled=hooks_enabled,
        pristine_events=pristine_events,
        ground_truth_agentic_sessions=ground_truth_agentic_sessions,
    )
