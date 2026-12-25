"""Six KV-cache eviction & orchestration policies sharing the common CachePolicy interface."""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from .schema import HardwareConfig, TraceEvent


TIERS: tuple[str, str, str] = ("L1", "L2", "L3")

POLICY_NAMES: tuple[str, ...] = (
    "FIFO",
    "LRU",
    "LFU",
    "RadixLRU",
    "S3FIFO-Prefix",
    "PhaseGuard-KV",
)


class BlockStateView(Protocol):
    """Read-only view of block metadata exposed by the simulator to policies."""

    prefix_key: str
    parent_key: str | None
    depth: int
    tier: str | None
    ref_count: int
    owners: set[tuple[str, str]]
    seen_sessions: set[str]


class PolicyContext(Protocol):
    """Simulator interface bound to every CachePolicy instance."""

    config: HardwareConfig
    blocks: dict[str, BlockStateView]
    tiers: dict[str, set[str]]

    def is_tier_leaf(self, tier: str, key: str) -> bool: ...

    def tier_child_count(self, tier: str, key: str) -> int: ...


class CachePolicy(ABC):
    """Common interface for all flat, Radix-aware, and session-FSM KV-cache policies."""

    name: str
    leaf_only: bool = False

    def __init__(self) -> None:
        self._ctx: PolicyContext | None = None

    @property
    def ctx(self) -> PolicyContext:
        if self._ctx is None:
            raise RuntimeError(f"Policy {self.name!r} is not bound to a simulator context")
        return self._ctx

    def bind(self, ctx: PolicyContext) -> None:
        self._ctx = ctx
        self._reset_state()

    @abstractmethod
    def _reset_state(self) -> None: ...

    @abstractmethod
    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None: ...

    @abstractmethod
    def on_hit(self, tier: str, key: str, now_ms: float) -> None: ...

    @abstractmethod
    def on_remove(self, tier: str, key: str) -> None: ...

    def on_become_leaf(self, tier: str, key: str) -> None:
        """Called when a resident block's child count in `tier` drops to 0."""

    @abstractmethod
    def select_victim(self, tier: str, now_ms: float) -> str: ...

    def select_prefetch_eviction_victim(self, now_ms: float) -> str | None:
        """Optional victim selector for async prefetch (returns None to decline thrashing)."""
        return self.select_victim("L1", now_ms)

    # --- Causal Session-FSM Hooks (no-ops for baseline policies) ---

    def on_llm_step_start(
        self,
        event: TraceEvent,
        prompt_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        return None

    def on_tool_call_emit(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        return None

    def on_prefetch_hint(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> list[str]:
        return []

    def on_subagent_fanout(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        return None

    def on_branch_pruned(
        self,
        event: TraceEvent,
        unshared_keys: Sequence[str],
        now_ms: float,
    ) -> list[str]:
        return []

    def on_session_complete(
        self,
        event: TraceEvent,
        private_suffix_keys: Sequence[str],
        unshared_prompt_keys: Sequence[str],
        session_all_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        return None

    def get_pinned_l1_bytes(self, now_ms: float) -> int:
        return 0

    def pinned_l1_keys(self, now_ms: float) -> frozenset[str]:
        """Return currently active pinned L1 prefix keys (empty for non-pinning policies)."""
        return frozenset()


class FIFOPolicy(CachePolicy):
    """Flat per-tier First-In-First-Out eviction."""

    name = "FIFO"
    leaf_only = False

    def _reset_state(self) -> None:
        self._order: dict[str, OrderedDict[str, None]] = {t: OrderedDict() for t in TIERS}

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        self._order[tier][key] = None

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        return None

    def on_remove(self, tier: str, key: str) -> None:
        self._order[tier].pop(key, None)

    def select_victim(self, tier: str, now_ms: float) -> str:
        blocks = self.ctx.blocks
        fallback: str | None = None
        for key in self._order[tier]:
            rec = blocks[key]
            if rec.ref_count == 0:
                if rec.ready_ms <= now_ms:
                    return key
                if fallback is None:
                    fallback = key
        if fallback is not None:
            return fallback
        raise RuntimeError(f"FIFO: no evictable block in {tier}")


class LRUPolicy(CachePolicy):
    """Flat per-tier Least-Recently-Used eviction."""

    name = "LRU"
    leaf_only = False

    def _reset_state(self) -> None:
        self._order: dict[str, OrderedDict[str, None]] = {t: OrderedDict() for t in TIERS}

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        q = self._order[tier]
        q[key] = None
        q.move_to_end(key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        q = self._order[tier]
        if key in q:
            q.move_to_end(key)

    def on_remove(self, tier: str, key: str) -> None:
        self._order[tier].pop(key, None)

    def select_victim(self, tier: str, now_ms: float) -> str:
        blocks = self.ctx.blocks
        fallback: str | None = None
        for key in self._order[tier]:
            rec = blocks[key]
            if rec.ref_count == 0:
                if rec.ready_ms <= now_ms:
                    return key
                if fallback is None:
                    fallback = key
        if fallback is not None:
            return fallback
        raise RuntimeError(f"LRU: no evictable block in {tier}")


class LFUPolicy(CachePolicy):
    """Flat per-tier Least-Frequently-Used eviction with LRU tie-breaking and periodic aging."""

    name = "LFU"
    leaf_only = False

    def _reset_state(self) -> None:
        self._freq: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._buckets: dict[str, dict[int, OrderedDict[str, None]]] = {t: {} for t in TIERS}
        self._ops: dict[str, int] = {t: 0 for t in TIERS}
        self._aging_interval: dict[str, int] = {
            t: max(256, self.ctx.config.tier_capacity_blocks(t)) for t in TIERS
        }

    def _maybe_age(self, tier: str) -> None:
        self._ops[tier] += 1
        if self._ops[tier] < self._aging_interval[tier]:
            return
        self._ops[tier] = 0
        old_buckets = self._buckets[tier]
        new_buckets: dict[int, OrderedDict[str, None]] = {}
        new_freq: dict[str, int] = {}
        for f in sorted(old_buckets.keys()):
            aged_f = max(1, f // 2)
            dst = new_buckets.setdefault(aged_f, OrderedDict())
            for k in old_buckets[f]:
                dst[k] = None
                new_freq[k] = aged_f
        self._buckets[tier] = new_buckets
        self._freq[tier] = new_freq

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        self._maybe_age(tier)
        if key in self._freq[tier]:
            self.on_remove(tier, key)
        self._freq[tier][key] = 1
        self._buckets[tier].setdefault(1, OrderedDict())[key] = None

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        self._maybe_age(tier)
        fmap = self._freq[tier]
        if key not in fmap:
            return
        old_f = fmap[key]
        old_bucket = self._buckets[tier][old_f]
        old_bucket.pop(key, None)
        if not old_bucket:
            del self._buckets[tier][old_f]
        new_f = old_f + 1
        fmap[key] = new_f
        self._buckets[tier].setdefault(new_f, OrderedDict())[key] = None

    def on_remove(self, tier: str, key: str) -> None:
        f = self._freq[tier].pop(key, None)
        if f is not None:
            bucket = self._buckets[tier].get(f)
            if bucket is not None:
                bucket.pop(key, None)
                if not bucket:
                    del self._buckets[tier][f]

    def select_victim(self, tier: str, now_ms: float) -> str:
        blocks = self.ctx.blocks
        buckets = self._buckets[tier]
        fallback: str | None = None
        for f in sorted(buckets.keys()):
            for key in buckets[f]:
                rec = blocks[key]
                if rec.ref_count == 0:
                    if rec.ready_ms <= now_ms:
                        return key
                    if fallback is None:
                        fallback = key
        if fallback is not None:
            return fallback
        raise RuntimeError(f"LFU: no evictable block in {tier}")


class RadixLRUPolicy(CachePolicy):
    """Leaf-first Radix Prefix Tree LRU eviction per tier (Leaf-Priority Radix Attention approx.)."""

    name = "RadixLRU"
    leaf_only = True

    def _reset_state(self) -> None:
        self._clock: int = 0
        self._recency: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._leaf_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        ts = self._tick()
        self._recency[tier][key] = ts
        if self.ctx.is_tier_leaf(tier, key):
            heapq.heappush(self._leaf_heap[tier], (ts, key))

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        if key not in self._recency[tier]:
            return
        ts = self._tick()
        self._recency[tier][key] = ts
        if self.ctx.is_tier_leaf(tier, key):
            heapq.heappush(self._leaf_heap[tier], (ts, key))

    def on_remove(self, tier: str, key: str) -> None:
        self._recency[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        ts = self._recency[tier].get(key)
        if ts is not None:
            heapq.heappush(self._leaf_heap[tier], (ts, key))

    def select_victim(self, tier: str, now_ms: float) -> str:
        heap = self._leaf_heap[tier]
        recency = self._recency[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            ts, key = heapq.heappop(heap)
            cur_ts = recency.get(key)
            if cur_ts is None or cur_ts != ts or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((ts, key))
                continue
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)

        if victim is not None:
            return victim

        # Guaranteed fallback scan over tier leaves (ready first, then oldest in-flight)
        best_rank: tuple[int, int] | None = None
        best_key: str | None = None
        for key in ctx.tiers[tier]:
            if ctx.is_tier_leaf(tier, key) and blocks[key].ref_count == 0:
                inflight = 1 if blocks[key].ready_ms > now_ms else 0
                rank = (inflight, recency.get(key, 0))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_key = key
        if best_key is not None:
            return best_key
        raise RuntimeError(f"RadixLRU: no evictable leaf in {tier}")


class S3FIFOPrefixPolicy(CachePolicy):
    """Leaf-first S3-FIFO (Small 10% / Main 90% / Ghost metadata FIFO) adapted to Radix Prefix Trees."""

    name = "S3FIFO-Prefix"
    leaf_only = True

    def _reset_state(self) -> None:
        self._pos_clock: int = 0
        self._small_cap: dict[str, int] = {}
        self._ghost_cap: dict[str, int] = {}
        for t in TIERS:
            cap = self.ctx.config.tier_capacity_blocks(t)
            self._small_cap[t] = max(1, int(round(0.10 * cap))) if cap > 0 else 0
            self._ghost_cap[t] = max(1, int(round(0.90 * cap))) if cap > 0 else 0

        self._s_set: dict[str, set[str]] = {t: set() for t in TIERS}
        self._m_set: dict[str, set[str]] = {t: set() for t in TIERS}
        self._ghost: dict[str, OrderedDict[str, None]] = {t: OrderedDict() for t in TIERS}
        self._pos: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._freq: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._s_leaf_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}
        self._m_leaf_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}

    def _next_pos(self) -> int:
        self._pos_clock += 1
        return self._pos_clock

    def _push_leaf_queue(self, tier: str, key: str) -> None:
        pos = self._pos[tier].get(key)
        if pos is None:
            return
        if key in self._s_set[tier]:
            heapq.heappush(self._s_leaf_heap[tier], (pos, key))
        elif key in self._m_set[tier]:
            heapq.heappush(self._m_leaf_heap[tier], (pos, key))

    def _record_ghost(self, tier: str, key: str) -> None:
        gcap = self._ghost_cap[tier]
        if gcap <= 0:
            return
        g = self._ghost[tier]
        g[key] = None
        g.move_to_end(key)
        while len(g) > gcap:
            g.popitem(last=False)

    def _promote_chain_s_to_m(self, tier: str, leaf_key: str) -> None:
        """Promote a warm leaf and its S-resident prefix ancestors together from S -> M."""
        blocks = self.ctx.blocks
        s_set = self._s_set[tier]
        m_set = self._m_set[tier]
        chain: list[str] = []
        cur: str | None = leaf_key
        while cur is not None and cur in s_set:
            chain.append(cur)
            cur = blocks[cur].parent_key
        # Assign monotonic positions from shallowest ancestor to leaf
        for k in reversed(chain):
            s_set.discard(k)
            m_set.add(k)
            pos = self._next_pos()
            self._pos[tier][k] = pos
            self._freq[tier][k] = 0
            if self.ctx.is_tier_leaf(tier, k):
                heapq.heappush(self._m_leaf_heap[tier], (pos, k))

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        pos = self._next_pos()
        self._pos[tier][key] = pos
        self._freq[tier][key] = 0
        if is_promotion or key in self._ghost[tier]:
            self._ghost[tier].pop(key, None)
            self._m_set[tier].add(key)
        else:
            self._s_set[tier].add(key)
        if self.ctx.is_tier_leaf(tier, key):
            self._push_leaf_queue(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        fmap = self._freq[tier]
        if key in fmap:
            cur = fmap[key]
            if cur < 3:
                fmap[key] = cur + 1

    def on_remove(self, tier: str, key: str) -> None:
        self._s_set[tier].discard(key)
        self._m_set[tier].discard(key)
        self._pos[tier].pop(key, None)
        self._freq[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._push_leaf_queue(tier, key)

    def _evict_from_s(self, tier: str, now_ms: float) -> str | None:
        heap = self._s_leaf_heap[tier]
        s_set = self._s_set[tier]
        pos_map = self._pos[tier]
        freq_map = self._freq[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if key not in s_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((pos, key))
                continue
            if freq_map.get(key, 0) > 0:
                self._promote_chain_s_to_m(tier, key)
                continue
            self._record_ghost(tier, key)
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def _evict_from_m(self, tier: str, now_ms: float) -> str | None:
        heap = self._m_leaf_heap[tier]
        m_set = self._m_set[tier]
        pos_map = self._pos[tier]
        freq_map = self._freq[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if key not in m_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((pos, key))
                continue
            f = freq_map.get(key, 0)
            if f > 0:
                freq_map[key] = f - 1
                new_pos = self._next_pos()
                pos_map[key] = new_pos
                heapq.heappush(heap, (new_pos, key))
                continue
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def select_victim(self, tier: str, now_ms: float) -> str:
        prefer_s = len(self._s_set[tier]) >= self._small_cap[tier] or not self._m_set[tier]
        if prefer_s:
            v = self._evict_from_s(tier, now_ms)
            if v is not None:
                return v
            v = self._evict_from_m(tier, now_ms)
            if v is not None:
                return v
        else:
            v = self._evict_from_m(tier, now_ms)
            if v is not None:
                return v
            v = self._evict_from_s(tier, now_ms)
            if v is not None:
                return v

        # Guaranteed fallback scan over leaves (ready first, then oldest in-flight)
        blocks = self.ctx.blocks
        ctx = self.ctx
        pos_map = self._pos[tier]
        best_rank: tuple[int, int] | None = None
        best_key: str | None = None
        for key in ctx.tiers[tier]:
            if ctx.is_tier_leaf(tier, key) and blocks[key].ref_count == 0:
                inflight = 1 if blocks[key].ready_ms > now_ms else 0
                rank = (inflight, pos_map.get(key, 0))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_key = key
        if best_key is not None:
            return best_key
        raise RuntimeError(f"S3FIFO-Prefix: no evictable leaf in {tier}")


class PhaseGuardKVPolicy(S3FIFOPrefixPolicy):
    """Strictly causal Session-FSM KV-Cache Orchestrator on top of Leaf-first Radix S3-FIFO.

    Four causal mechanisms (zero oracle peeking):
      1. Bounded TOOL_WAIT pinning in L1 (<= 50% L1 cap, causal expiration, preemptible anti-deadlock).
      2. Instant unshared dead-branch shedding on BRANCH_PRUNED + cold-priority marking on SESSION_COMPLETE.
      3. Fanout trunk retention boost on SUBAGENT_FANOUT.
      4. Causal async L2->L1 PCIe DMA prefetch on PREFETCH_HINT.
    """

    name = "PhaseGuard-KV"
    leaf_only = True

    MAX_PIN_RATIO: float = 0.50
    MAX_PIN_DURATION_MS: float = 6000.0
    PIN_PRIOR_MULTIPLIER: float = 1.5
    MAX_PREFETCH_L1_RATIO: float = 0.25

    def _reset_state(self) -> None:
        super()._reset_state()
        cfg = self.ctx.config
        self._max_pinned_blocks: int = int(
            (self.MAX_PIN_RATIO * cfg.l1_hbm_capacity_bytes) // cfg.kv_bytes_per_block
        )
        self._max_prefetch_blocks: int = int(self.MAX_PREFETCH_L1_RATIO * cfg.l1_capacity_blocks)

        # Band 0a: guaranteed-private suffix blocks of completed sessions (evict first)
        self._cold_suffix: set[str] = set()
        self._cold_suffix_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}

        # Band 0b: completed 1st-turn unshared prompts (evict before live sessions, record in Ghost G)
        self._cold_prompt: set[str] = set()
        self._cold_prompt_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}

        # Band 2: fanout-boosted parent trunk blocks
        self._trunk_heat: dict[str, int] = {}
        self._trunk_leaf_heap: dict[str, list[tuple[int, int, str]]] = {t: [] for t in TIERS}
        self._parent_trunk_keys: dict[str, set[str]] = {}

        # Band 3: bounded TOOL_WAIT L1 pins (oldest pin at head of OrderedDict)
        self._pinned_l1: OrderedDict[str, float] = OrderedDict()
        self._pin_sessions: dict[str, dict[str, float]] = {}
        self._session_pinned_keys: dict[str, set[str]] = {}

    def _enqueue_leaf(self, tier: str, key: str) -> None:
        if key not in self.ctx.tiers[tier] or not self.ctx.is_tier_leaf(tier, key):
            return
        pos = self._pos[tier].get(key)
        if pos is None:
            return
        if key in self._cold_suffix:
            heapq.heappush(self._cold_suffix_heap[tier], (pos, key))
        elif key in self._cold_prompt:
            heapq.heappush(self._cold_prompt_heap[tier], (pos, key))
        heat = self._trunk_heat.get(key, 0)
        if heat > 0:
            heapq.heappush(self._trunk_leaf_heap[tier], (heat, pos, key))
        self._push_leaf_queue(tier, key)

    def _purge_expired_pins(self, now_ms: float) -> None:
        if not self._pinned_l1:
            return
        expired_keys = [k for k, exp in self._pinned_l1.items() if exp <= now_ms]
        for k in expired_keys:
            self._unpin_key_completely(k)
            if k in self.ctx.tiers["L1"] and self.ctx.is_tier_leaf("L1", k):
                self._enqueue_leaf("L1", k)

    def _unpin_key_completely(self, key: str) -> None:
        self._pinned_l1.pop(key, None)
        smap = self._pin_sessions.pop(key, None)
        if smap:
            for sid in smap:
                skeys = self._session_pinned_keys.get(sid)
                if skeys is not None:
                    skeys.discard(key)
                    if not skeys:
                        self._session_pinned_keys.pop(sid, None)

    def _release_session_pins(self, session_id: str) -> None:
        keys = self._session_pinned_keys.pop(session_id, None)
        if not keys:
            return
        for key in list(keys):
            smap = self._pin_sessions.get(key)
            if smap is None:
                continue
            smap.pop(session_id, None)
            if not smap:
                self._pin_sessions.pop(key, None)
                self._pinned_l1.pop(key, None)
                if key in self.ctx.tiers["L1"] and self.ctx.is_tier_leaf("L1", key):
                    self._enqueue_leaf("L1", key)
            else:
                self._pinned_l1[key] = max(smap.values())

    def _is_pinned_l1(self, tier: str, key: str, now_ms: float) -> bool:
        if tier != "L1":
            return False
        exp = self._pinned_l1.get(key)
        return exp is not None and exp > now_ms

    def _is_inflight_dma(self, tier: str, key: str, now_ms: float) -> bool:
        rec = self.ctx.blocks[key]
        return bool(getattr(rec, "ready_ms", 0.0) > now_ms)

    def get_pinned_l1_bytes(self, now_ms: float) -> int:
        self._purge_expired_pins(now_ms)
        return len(self._pinned_l1) * self.ctx.config.kv_bytes_per_block

    def pinned_l1_keys(self, now_ms: float) -> frozenset[str]:
        self._purge_expired_pins(now_ms)
        return frozenset(self._pinned_l1.keys())

    def on_insert(
        self,
        tier: str,
        key: str,
        now_ms: float,
        *,
        is_promotion: bool = False,
        is_prefetch: bool = False,
    ) -> None:
        pos = self._next_pos()
        self._pos[tier][key] = pos
        if is_prefetch or is_promotion or key in self._ghost[tier]:
            self._ghost[tier].pop(key, None)
            self._m_set[tier].add(key)
            # Prefetched or promoted warm blocks start in M with 1 second-chance credit
            self._freq[tier][key] = 1 if is_prefetch else 0
        else:
            self._s_set[tier].add(key)
            self._freq[tier][key] = 0
        if self.ctx.is_tier_leaf(tier, key):
            self._enqueue_leaf(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        self._cold_suffix.discard(key)
        self._cold_prompt.discard(key)
        super().on_hit(tier, key, now_ms)

    def on_remove(self, tier: str, key: str) -> None:
        super().on_remove(tier, key)
        if tier == "L1" and key in self._pinned_l1:
            self._unpin_key_completely(key)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._enqueue_leaf(tier, key)

    # --- Causal Session-FSM Hooks ---

    def on_llm_step_start(
        self,
        event: TraceEvent,
        prompt_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        self._purge_expired_pins(now_ms)
        # Session resumed execution: release its TOOL_WAIT pin budget for other waiting sessions
        self._release_session_pins(event.session_id)
        for k in prompt_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)

    def on_tool_call_emit(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        self._purge_expired_pins(now_ms)
        if self._max_pinned_blocks <= 0:
            return
        pin_duration = min(self.PIN_PRIOR_MULTIPLIER * event.expected_tool_wait_ms, self.MAX_PIN_DURATION_MS)
        if pin_duration <= 0.0:
            return
        pin_until = now_ms + pin_duration
        l1_set = self.ctx.tiers["L1"]

        # Pin session's resident L1 prefix from shallowest trunk to deepest leaf, capped at budget
        resident_keys = [k for k in prefix_keys if k in l1_set]
        if len(resident_keys) > self._max_pinned_blocks:
            resident_keys = resident_keys[: self._max_pinned_blocks]

        sess_set = self._session_pinned_keys.setdefault(event.session_id, set())
        for k in resident_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)
            # Graduate pinned waiting prefix blocks from probationary S -> M
            if k in self._s_set["L1"]:
                self._s_set["L1"].discard(k)
                self._m_set["L1"].add(k)
                self._pos["L1"][k] = self._next_pos()
                self._freq["L1"][k] = max(1, self._freq["L1"].get(k, 0))

            if k not in self._pinned_l1:
                while len(self._pinned_l1) >= self._max_pinned_blocks:
                    oldest_key, _ = self._pinned_l1.popitem(last=False)
                    smap = self._pin_sessions.pop(oldest_key, None)
                    if smap:
                        for sid in smap:
                            sk = self._session_pinned_keys.get(sid)
                            if sk is not None:
                                sk.discard(oldest_key)
                                if not sk:
                                    self._session_pinned_keys.pop(sid, None)
                    if oldest_key in l1_set and self.ctx.is_tier_leaf("L1", oldest_key):
                        self._enqueue_leaf("L1", oldest_key)
                self._pinned_l1[k] = pin_until
            else:
                if pin_until > self._pinned_l1[k]:
                    self._pinned_l1[k] = pin_until
                self._pinned_l1.move_to_end(k)

            smap = self._pin_sessions.setdefault(k, {})
            smap[event.session_id] = max(smap.get(event.session_id, 0.0), pin_until)
            sess_set.add(k)

    def on_prefetch_hint(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> list[str]:
        self._purge_expired_pins(now_ms)
        if self._max_prefetch_blocks <= 0:
            return []
        blocks = self.ctx.blocks
        l2_keys: list[str] = []
        # Walk contiguous resident prefix only: stop at first total cache miss
        for k in prefix_keys:
            rec = blocks.get(k)
            if rec is None or rec.tier is None:
                break
            if rec.tier == "L2":
                l2_keys.append(k)
                if len(l2_keys) >= self._max_prefetch_blocks:
                    break
        return l2_keys

    def on_subagent_fanout(
        self,
        event: TraceEvent,
        prefix_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        boost = max(1, event.fanout_width)
        parent_set = self._parent_trunk_keys.setdefault(event.session_id, set())
        l1_set = self.ctx.tiers["L1"]
        for k in prefix_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)
            new_heat = min(24, self._trunk_heat.get(k, 0) + boost)
            self._trunk_heat[k] = new_heat
            parent_set.add(k)
            # Ensure trunk blocks in L1 graduate into protected M with max hit credit
            if k in l1_set:
                if k in self._s_set["L1"]:
                    self._s_set["L1"].discard(k)
                    self._m_set["L1"].add(k)
                    self._pos["L1"][k] = self._next_pos()
                self._freq["L1"][k] = 3
                if self.ctx.is_tier_leaf("L1", k):
                    self._enqueue_leaf("L1", k)

    def on_branch_pruned(
        self,
        event: TraceEvent,
        unshared_keys: Sequence[str],
        now_ms: float,
    ) -> list[str]:
        blocks = self.ctx.blocks
        # Sort deepest-first (leaves first) so parent blocks become leaves after children shed
        ordered = sorted(
            (k for k in unshared_keys if k in blocks and blocks[k].tier is not None and blocks[k].ref_count == 0),
            key=lambda k: blocks[k].depth,
            reverse=True,
        )
        return ordered

    def on_session_complete(
        self,
        event: TraceEvent,
        private_suffix_keys: Sequence[str],
        unshared_prompt_keys: Sequence[str],
        session_all_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        self._release_session_pins(event.session_id)

        # If a parent session finishes, release its fanout trunk protection
        trunk_keys = self._parent_trunk_keys.pop(event.session_id, None)
        if trunk_keys:
            blocks = self.ctx.blocks
            for k in trunk_keys:
                self._trunk_heat.pop(k, None)
                rec = blocks.get(k)
                if rec is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                    self._enqueue_leaf(rec.tier, k)

        # If a child subagent finishes, gently decay parent trunk heat by 1 (down to 1 until parent synthesis)
        if event.parent_session_id and event.parent_session_id in self._parent_trunk_keys:
            blocks = self.ctx.blocks
            for k in self._parent_trunk_keys[event.parent_session_id]:
                h = self._trunk_heat.get(k, 0)
                if h > 1:
                    self._trunk_heat[k] = h - 1
                    rec = blocks.get(k)
                    if rec is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                        self._enqueue_leaf(rec.tier, k)

        # Band 0a: guaranteed private suffix blocks of completed session
        blocks = self.ctx.blocks
        for k in private_suffix_keys:
            if self._trunk_heat.get(k, 0) > 0:
                continue
            self._cold_suffix.add(k)
            self._cold_prompt.discard(k)
            rec = blocks.get(k)
            if rec is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                self._enqueue_leaf(rec.tier, k)

        # Band 0b: completed 1st-turn unshared prompt blocks (evicted before live sessions, recorded in Ghost G)
        for k in unshared_prompt_keys:
            if self._trunk_heat.get(k, 0) > 0 or k in self._cold_suffix:
                continue
            self._cold_prompt.add(k)
            rec = blocks.get(k)
            if rec is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                self._enqueue_leaf(rec.tier, k)

    # --- Banded Leaf-First Victim Selection ---

    def _evict_cold_set(
        self,
        tier: str,
        now_ms: float,
        heap: list[tuple[int, str]],
        cold_set: set[str],
        *,
        record_ghost: bool,
    ) -> str | None:
        pos_map = self._pos[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if (
                key not in cold_set
                or key not in ctx.tiers[tier]
                or pos_map.get(key) != pos
                or not ctx.is_tier_leaf(tier, key)
                or self._is_pinned_l1(tier, key, now_ms)
            ):
                continue
            if self._is_inflight_dma(tier, key, now_ms) or blocks[key].ref_count > 0:
                skipped.append((pos, key))
                continue
            if record_ghost:
                self._record_ghost(tier, key)
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def _evict_cold(self, tier: str, now_ms: float) -> str | None:
        v = self._evict_cold_set(
            tier, now_ms, self._cold_suffix_heap[tier], self._cold_suffix, record_ghost=False
        )
        if v is not None:
            return v
        return self._evict_cold_set(
            tier, now_ms, self._cold_prompt_heap[tier], self._cold_prompt, record_ghost=True
        )

    def _evict_from_s_guarded(self, tier: str, now_ms: float) -> str | None:
        heap = self._s_leaf_heap[tier]
        s_set = self._s_set[tier]
        pos_map = self._pos[tier]
        freq_map = self._freq[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if key not in s_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            if self._is_pinned_l1(tier, key, now_ms) or self._trunk_heat.get(key, 0) > 0:
                continue
            if self._is_inflight_dma(tier, key, now_ms) or blocks[key].ref_count > 0:
                skipped.append((pos, key))
                continue
            if freq_map.get(key, 0) > 0:
                self._promote_chain_s_to_m(tier, key)
                continue
            self._record_ghost(tier, key)
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def _evict_from_m_guarded(self, tier: str, now_ms: float) -> str | None:
        heap = self._m_leaf_heap[tier]
        m_set = self._m_set[tier]
        pos_map = self._pos[tier]
        freq_map = self._freq[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if key not in m_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            if self._is_pinned_l1(tier, key, now_ms) or self._trunk_heat.get(key, 0) > 0:
                continue
            if self._is_inflight_dma(tier, key, now_ms) or blocks[key].ref_count > 0:
                skipped.append((pos, key))
                continue
            f = freq_map.get(key, 0)
            if f > 0:
                freq_map[key] = f - 1
                new_pos = self._next_pos()
                pos_map[key] = new_pos
                heapq.heappush(heap, (new_pos, key))
                continue
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def _evict_trunk(self, tier: str, now_ms: float) -> str | None:
        heap = self._trunk_leaf_heap[tier]
        pos_map = self._pos[tier]
        blocks = self.ctx.blocks
        ctx = self.ctx
        skipped: list[tuple[int, int, str]] = []
        victim: str | None = None

        while heap:
            heat, pos, key = heapq.heappop(heap)
            cur_heat = self._trunk_heat.get(key, 0)
            if (
                cur_heat <= 0
                or cur_heat != heat
                or key not in ctx.tiers[tier]
                or pos_map.get(key) != pos
                or not ctx.is_tier_leaf(tier, key)
                or self._is_pinned_l1(tier, key, now_ms)
            ):
                continue
            if self._is_inflight_dma(tier, key, now_ms) or blocks[key].ref_count > 0:
                skipped.append((heat, pos, key))
                continue
            victim = key
            break

        for entry in skipped:
            heapq.heappush(heap, entry)
        return victim

    def _select_band01(self, tier: str, now_ms: float) -> str | None:
        # Band 0: Completed private suffixes
        v = self._evict_cold(tier, now_ms)
        if v is not None:
            return v

        # Band 1: S3-FIFO unpinned, non-trunk leaves
        prefer_s = len(self._s_set[tier]) >= self._small_cap[tier] or not self._m_set[tier]
        if prefer_s:
            v = self._evict_from_s_guarded(tier, now_ms)
            if v is not None:
                return v
            v = self._evict_from_m_guarded(tier, now_ms)
            if v is not None:
                return v
        else:
            v = self._evict_from_m_guarded(tier, now_ms)
            if v is not None:
                return v
            v = self._evict_from_s_guarded(tier, now_ms)
            if v is not None:
                return v
        return None

    def select_prefetch_eviction_victim(self, now_ms: float) -> str | None:
        """Async prefetch only evicts Band 0/1 leaves so it never thrashes pinned or trunk blocks."""
        self._purge_expired_pins(now_ms)
        return self._select_band01("L1", now_ms)

    def select_victim(self, tier: str, now_ms: float) -> str:
        if tier == "L1":
            self._purge_expired_pins(now_ms)

        # Bands 0 & 1
        v = self._select_band01(tier, now_ms)
        if v is not None:
            return v

        # Band 2: Fanout-heated trunks (only if no normal/cold unpinned leaves exist)
        v = self._evict_trunk(tier, now_ms)
        if v is not None:
            return v

        # Band 3: Emergency anti-deadlock preemption of oldest ready L1 TOOL_WAIT pin
        blocks = self.ctx.blocks
        ctx = self.ctx
        if tier == "L1" and self._pinned_l1:
            for allow_inflight in (False, True):
                for key in list(self._pinned_l1.keys()):
                    if key in ctx.tiers["L1"] and ctx.is_tier_leaf("L1", key) and blocks[key].ref_count == 0:
                        if not allow_inflight and self._is_inflight_dma(tier, key, now_ms):
                            continue
                        self._unpin_key_completely(key)
                        return key

        # Guaranteed complete leaf scan fallback (always preferring ready blocks over in-flight blocks, then Band 0..4)
        best_rank: tuple[int, int, int] | None = None
        best_key: str | None = None
        pos_map = self._pos[tier]
        for key in ctx.tiers[tier]:
            if ctx.is_tier_leaf(tier, key) and blocks[key].ref_count == 0:
                inflight_rank = 1 if self._is_inflight_dma(tier, key, now_ms) else 0
                if self._is_pinned_l1(tier, key, now_ms):
                    band = 4
                elif self._trunk_heat.get(key, 0) > 0:
                    band = 3
                elif key in self._cold_suffix:
                    band = 0
                elif key in self._cold_prompt:
                    band = 1
                else:
                    band = 2
                rank = (inflight_rank, band, pos_map.get(key, 0))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_key = key

        if best_key is not None:
            if tier == "L1" and best_key in self._pinned_l1:
                self._unpin_key_completely(best_key)
            return best_key

        raise RuntimeError(f"PhaseGuard-KV: no evictable leaf in {tier}")


def create_policy(name: str) -> CachePolicy:
    """Instantiate one of the 6 supported policies by canonical name."""
    mapping: dict[str, type[CachePolicy]] = {
        "FIFO": FIFOPolicy,
        "LRU": LRUPolicy,
        "LFU": LFUPolicy,
        "RadixLRU": RadixLRUPolicy,
        "S3FIFO-Prefix": S3FIFOPrefixPolicy,
        "PhaseGuard-KV": PhaseGuardKVPolicy,
    }
    if name not in mapping:
        raise ValueError(f"Unknown policy {name!r}; expected one of {list(mapping.keys())}")
    return mapping[name]()
