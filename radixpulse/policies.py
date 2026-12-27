"""KV-cache eviction & causal orchestration policies (PhaseGuard-KV v3 analytical adaptive framework)."""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

if TYPE_CHECKING:
    from .schema import HardwareConfig, TraceEvent

TIERS: tuple[str, str, str] = ("L1", "L2", "L3")
POLICY_NAMES: tuple[str, ...] = ("FIFO", "LRU", "LFU", "RadixLRU", "S3FIFO-Prefix", "PhaseGuard-KV")
SGLANG_T32_POLICIES: tuple[str, ...] = ("lru", "slru", "tlru", "priority")
ALL_SUPPORTED_POLICY_NAMES: tuple[str, ...] = POLICY_NAMES + ("SLRU", "TLRU", "Priority") + SGLANG_T32_POLICIES


class BlockStateView(Protocol):
    """Read-only view of block metadata exposed by the simulator to policies."""

    prefix_key: str
    parent_key: str | None
    depth: int
    tier: str | None
    ref_count: int
    ready_ms: float
    owners: set[tuple[str, str]]
    seen_sessions: set[str]


class PolicyContext(Protocol):
    """Read-only simulator interface bound to every CachePolicy instance."""

    config: HardwareConfig
    blocks: dict[str, BlockStateView]
    tiers: dict[str, set[str]]

    def is_tier_leaf(self, tier: str, key: str) -> bool: ...
    def tier_child_count(self, tier: str, key: str) -> int: ...
    def bus_backlog_ms(self, channel: str, now_ms: float) -> float: ...
    def active_live_session_count(self) -> int: ...
    def ewma_request_blocks(self) -> float: ...
    def ewma_output_blocks(self) -> float: ...


class CachePolicy(ABC):
    """Common interface for flat, Radix-aware, and causal session-FSM KV-cache policies."""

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
    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None: ...

    @abstractmethod
    def on_hit(self, tier: str, key: str, now_ms: float) -> None: ...

    @abstractmethod
    def on_remove(self, tier: str, key: str) -> None: ...

    @abstractmethod
    def select_victim(self, tier: str, now_ms: float) -> str: ...

    def on_become_leaf(self, tier: str, key: str) -> None: ...
    def on_tick(self, now_ms: float) -> None: ...
    def on_step_end(self, now_ms: float) -> None: ...
    def on_step_reloaded(self, tier_from: str, now_ms: float, *, is_tool_session: bool) -> None: ...
    def on_prefetch_outcome(self, consumed: bool) -> None: ...
    def select_prefetch_eviction_victim(self, now_ms: float) -> str | None:
        return self.select_victim("L1", now_ms)

    # --- Causal Session-FSM Hooks (no-ops for baseline policies) ---
    def on_llm_step_start(self, event: TraceEvent, prompt_keys: Sequence[str], now_ms: float) -> None: ...
    def on_tool_call_emit(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None: ...
    def on_prefetch_hint(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> list[str]:
        return []
    def on_subagent_fanout(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None: ...
    def on_branch_pruned(self, event: TraceEvent, unshared_keys: Sequence[str], now_ms: float) -> list[str]:
        return []
    def on_session_complete(
        self,
        event: TraceEvent,
        private_suffix_keys: Sequence[str],
        unshared_prompt_keys: Sequence[str],
        session_all_keys: Sequence[str],
        now_ms: float,
    ) -> None: ...

    # --- Pure Read-Only Queries (Zero Side Effects) ---
    def get_pinned_l1_bytes(self, now_ms: float) -> int:
        return 0
    def get_pin_budget_bytes(self, now_ms: float) -> int:
        return 0
    def pinned_l1_keys(self, now_ms: float) -> frozenset[str]:
        return frozenset()
    def policy_diagnostics(self, now_ms: float) -> dict[str, float]:
        return {}


class _FlatQueuePolicy(CachePolicy):
    """Unified flat per-tier queue policy (FIFO when _promote_on_hit=False, LRU when True)."""

    leaf_only = False
    _promote_on_hit: bool = False

    def _reset_state(self) -> None:
        self._order: dict[str, OrderedDict[str, None]] = {t: OrderedDict() for t in TIERS}

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        q = self._order[tier]
        q[key] = None
        if self._promote_on_hit:
            q.move_to_end(key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        if self._promote_on_hit and key in self._order[tier]:
            self._order[tier].move_to_end(key)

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
        raise RuntimeError(f"{self.name}: no evictable block in {tier}")


class FIFOPolicy(_FlatQueuePolicy):
    name = "FIFO"
    _promote_on_hit = False


class LRUPolicy(_FlatQueuePolicy):
    name = "LRU"
    _promote_on_hit = True


class LFUPolicy(CachePolicy):
    """Flat per-tier LFU eviction with LRU tie-breaking and capacity-scaled halving."""

    name = "LFU"
    leaf_only = False

    def _reset_state(self) -> None:
        self._freq: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._buckets: dict[str, dict[int, OrderedDict[str, None]]] = {t: {} for t in TIERS}
        self._ops: dict[str, int] = {t: 0 for t in TIERS}
        self._aging_interval: dict[str, int] = {
            t: max(1, self.ctx.config.tier_capacity_blocks(t)) for t in TIERS
        }

    def _maybe_age(self, tier: str) -> None:
        self._ops[tier] += 1
        if self._ops[tier] < self._aging_interval[tier]:
            return
        self._ops[tier] = 0
        new_b: dict[int, OrderedDict[str, None]] = {}
        new_f: dict[str, int] = {}
        for f in sorted(self._buckets[tier]):
            af = max(1, f // 2)
            dst = new_b.setdefault(af, OrderedDict())
            for k in self._buckets[tier][f]:
                dst[k] = None
                new_f[k] = af
        self._buckets[tier], self._freq[tier] = new_b, new_f

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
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
        bucket = self._buckets[tier][old_f]
        bucket.pop(key, None)
        if not bucket:
            del self._buckets[tier][old_f]
        new_f = old_f + 1
        fmap[key] = new_f
        self._buckets[tier].setdefault(new_f, OrderedDict())[key] = None

    def on_remove(self, tier: str, key: str) -> None:
        f = self._freq[tier].pop(key, None)
        if f is not None and (b := self._buckets[tier].get(f)) is not None:
            b.pop(key, None)
            if not b:
                del self._buckets[tier][f]

    def select_victim(self, tier: str, now_ms: float) -> str:
        blocks = self.ctx.blocks
        fallback: str | None = None
        for f in sorted(self._buckets[tier]):
            for key in self._buckets[tier][f]:
                rec = blocks[key]
                if rec.ref_count == 0:
                    if rec.ready_ms <= now_ms:
                        return key
                    if fallback is None:
                        fallback = key
        if fallback is not None:
            return fallback
        raise RuntimeError(f"LFU: no evictable block in {tier}")


class _RadixPolicyBase(CachePolicy):
    """Shared leaf-only Radix fallback scanner across all Radix policies."""

    leaf_only = True

    def _fallback_leaf_scan(
        self,
        tier: str,
        now_ms: float,
        rank_fn: Callable[[str], tuple[Any, ...]],
    ) -> str:
        ctx, blocks = self.ctx, self.ctx.blocks
        best_rank: tuple[Any, ...] | None = None
        best_key: str | None = None
        for key in ctx.tiers[tier]:
            if ctx.is_tier_leaf(tier, key) and blocks[key].ref_count == 0:
                rank = (1 if blocks[key].ready_ms > now_ms else 0, *rank_fn(key))
                if best_rank is None or rank < best_rank:
                    best_rank, best_key = rank, key
        if best_key is not None:
            return best_key
        raise RuntimeError(f"{self.name}: no evictable leaf in {tier}")


class S3FIFOPrefixPolicy(_RadixPolicyBase):
    """Unified leaf-first Radix prefix policy: S3-FIFO (default) or RadixLRU (_lru_mode=True)."""

    name = "S3FIFO-Prefix"
    _lru_mode: bool = False

    def _reset_state(self) -> None:
        self._pos_clock: int = 0
        self._small_cap: dict[str, int] = {}
        self._ghost_cap: dict[str, int] = {}
        for t in TIERS:
            cap = self.ctx.config.tier_capacity_blocks(t)
            self._small_cap[t] = cap if self._lru_mode else (max(1, int(round(0.10 * cap))) if cap > 0 else 0)
            self._ghost_cap[t] = 0 if self._lru_mode else (max(1, int(round(0.90 * cap))) if cap > 0 else 0)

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
        blocks = self.ctx.blocks
        s_set, m_set = self._s_set[tier], self._m_set[tier]
        chain: list[str] = []
        cur: str | None = leaf_key
        while cur is not None and cur in s_set:
            chain.append(cur)
            cur = blocks[cur].parent_key
        for k in reversed(chain):
            s_set.discard(k)
            m_set.add(k)
            pos = self._next_pos()
            self._pos[tier][k] = pos
            self._freq[tier][k] = 0
            if self.ctx.is_tier_leaf(tier, k):
                heapq.heappush(self._m_leaf_heap[tier], (pos, k))

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        pos = self._next_pos()
        self._pos[tier][key] = pos
        self._freq[tier][key] = 0
        if not self._lru_mode and (is_promotion or key in self._ghost[tier]):
            self._ghost[tier].pop(key, None)
            self._m_set[tier].add(key)
        else:
            self._s_set[tier].add(key)
        if self.ctx.is_tier_leaf(tier, key):
            self._push_leaf_queue(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        if self._lru_mode:
            if key in self._pos[tier]:
                ts = self._next_pos()
                self._pos[tier][key] = ts
                if self.ctx.is_tier_leaf(tier, key):
                    heapq.heappush(self._s_leaf_heap[tier], (ts, key))
            return
        fmap = self._freq[tier]
        if key in fmap and fmap[key] < 3:
            fmap[key] += 1

    def on_remove(self, tier: str, key: str) -> None:
        self._s_set[tier].discard(key)
        self._m_set[tier].discard(key)
        self._pos[tier].pop(key, None)
        self._freq[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._push_leaf_queue(tier, key)

    def _is_protected(self, tier: str, key: str, now_ms: float) -> bool:
        return False

    def _evict_from_queue(self, tier: str, now_ms: float, *, from_small: bool) -> str | None:
        heap = self._s_leaf_heap[tier] if from_small else self._m_leaf_heap[tier]
        mset = self._s_set[tier] if from_small else self._m_set[tier]
        pos_map, freq_map = self._pos[tier], self._freq[tier]
        ctx, blocks = self.ctx, self.ctx.blocks
        lru_mode = self._lru_mode
        skipped: list[tuple[int, str]] = []
        victim: str | None = None

        while heap:
            pos, key = heapq.heappop(heap)
            if key not in mset or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            if self._is_protected(tier, key, now_ms):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((pos, key))
                continue
            if not lru_mode:
                f = freq_map.get(key, 0)
                if f > 0:
                    if from_small:
                        self._promote_chain_s_to_m(tier, key)
                    else:
                        freq_map[key] = f - 1
                        new_pos = self._next_pos()
                        pos_map[key] = new_pos
                        heapq.heappush(heap, (new_pos, key))
                    continue
                if from_small:
                    self._record_ghost(tier, key)
            victim = key
            break

        for item in skipped:
            heapq.heappush(heap, item)
        return victim

    def _evict_s3fifo_order(self, tier: str, now_ms: float) -> str | None:
        if self._lru_mode:
            return self._evict_from_queue(tier, now_ms, from_small=True)
        prefer_s = len(self._s_set[tier]) >= self._small_cap[tier] or not self._m_set[tier]
        first, second = (True, False) if prefer_s else (False, True)
        v = self._evict_from_queue(tier, now_ms, from_small=first)
        return v if v is not None else self._evict_from_queue(tier, now_ms, from_small=second)

    def select_victim(self, tier: str, now_ms: float) -> str:
        v = self._evict_s3fifo_order(tier, now_ms)
        return v if v is not None else self._fallback_leaf_scan(tier, now_ms, lambda k: (self._pos[tier].get(k, 0),))


class RadixLRUPolicy(S3FIFOPrefixPolicy):
    """Leaf-first Radix Prefix Tree LRU eviction (aligned with SGLang ``lru`` eviction)."""

    name = "RadixLRU"
    _lru_mode = True

    def __init__(self, *, name: str = "RadixLRU") -> None:
        super().__init__()
        self.name = name


class SLRUPolicy(_RadixPolicyBase):
    """Leaf-first Segmented LRU (SGLang Topic 3.2 ``slru``: probationary + protected segments).

    New insertions enter the probationary segment; on a cache hit a probationary block
    promotes to the protected segment (capped at ``protected_ratio`` of tier capacity,
    demoting the protected LRU leaf back to probationary MRU on overflow). Eviction
    always targets the oldest evictable probationary leaf first, falling back to the
    protected segment only when probationary has no evictable leaves.
    """

    name = "SLRU"

    def __init__(self, *, protected_ratio: float = 0.80, name: str = "SLRU") -> None:
        super().__init__()
        if not (0.0 < protected_ratio < 1.0):
            raise ValueError(f"protected_ratio must be in (0, 1), got {protected_ratio}")
        self._protected_ratio = float(protected_ratio)
        self.name = name

    def _reset_state(self) -> None:
        self._clock: int = 0
        self._prot_cap: dict[str, int] = {
            t: max(1, int(round(self.ctx.config.tier_capacity_blocks(t) * self._protected_ratio)))
            if self.ctx.config.tier_capacity_blocks(t) > 1
            else 0
            for t in TIERS
        }
        self._prob: dict[str, OrderedDict[str, int]] = {t: OrderedDict() for t in TIERS}
        self._prot: dict[str, OrderedDict[str, int]] = {t: OrderedDict() for t in TIERS}
        self._prob_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}
        self._prot_heap: dict[str, list[tuple[int, str]]] = {t: [] for t in TIERS}

    def _next_pos(self) -> int:
        self._clock += 1
        return self._clock

    def _push_leaf(self, tier: str, key: str) -> None:
        if not self.ctx.is_tier_leaf(tier, key):
            return
        if key in self._prob[tier]:
            heapq.heappush(self._prob_heap[tier], (self._prob[tier][key], key))
        elif key in self._prot[tier]:
            heapq.heappush(self._prot_heap[tier], (self._prot[tier][key], key))

    def _demote_protected_overflow(self, tier: str) -> None:
        cap = self._prot_cap[tier]
        prot = self._prot[tier]
        prob = self._prob[tier]
        while len(prot) > cap:
            demoted_key, _ = prot.popitem(last=False)
            pos = self._next_pos()
            prob[demoted_key] = pos
            prob.move_to_end(demoted_key)
            self._push_leaf(tier, demoted_key)

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        del now_ms
        pos = self._next_pos()
        self._prob[tier].pop(key, None)
        self._prot[tier].pop(key, None)
        if (is_promotion or is_prefetch) and self._prot_cap[tier] > 0:
            self._prot[tier][key] = pos
            self._prot[tier].move_to_end(key)
            self._demote_protected_overflow(tier)
        else:
            self._prob[tier][key] = pos
            self._prob[tier].move_to_end(key)
        self._push_leaf(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        del now_ms
        pos = self._next_pos()
        if key in self._prob[tier]:
            self._prob[tier].pop(key, None)
            if self._prot_cap[tier] > 0:
                self._prot[tier][key] = pos
                self._prot[tier].move_to_end(key)
                self._demote_protected_overflow(tier)
            else:
                self._prob[tier][key] = pos
                self._prob[tier].move_to_end(key)
            self._push_leaf(tier, key)
        elif key in self._prot[tier]:
            self._prot[tier][key] = pos
            self._prot[tier].move_to_end(key)
            self._push_leaf(tier, key)

    def on_remove(self, tier: str, key: str) -> None:
        self._prob[tier].pop(key, None)
        self._prot[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._push_leaf(tier, key)

    def _pop_from(self, tier: str, now_ms: float, *, from_prob: bool) -> str | None:
        heap = self._prob_heap[tier] if from_prob else self._prot_heap[tier]
        seg = self._prob[tier] if from_prob else self._prot[tier]
        ctx, blocks = self.ctx, self.ctx.blocks
        skipped: list[tuple[int, str]] = []
        victim: str | None = None
        while heap:
            pos, key = heapq.heappop(heap)
            if seg.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((pos, key))
                continue
            victim = key
            break
        for item in skipped:
            heapq.heappush(heap, item)
        return victim

    def select_victim(self, tier: str, now_ms: float) -> str:
        for from_prob in (True, False):
            v = self._pop_from(tier, now_ms, from_prob=from_prob)
            if v is not None:
                return v
        return self._fallback_leaf_scan(
            tier,
            now_ms,
            lambda k: (0 if k in self._prob[tier] else 1, self._prob[tier].get(k, self._prot[tier].get(k, 0))),
        )


class TLRUPolicy(_RadixPolicyBase):
    """Leaf-first Time-aware / TTL-weighted LRU (SGLang Topic 3.2 ``tlru``).

    Tracks exact per-block access timestamps and TTL deadlines (default ``default_ttl_ms``
    or event-provided ``ttl_ms``). Eviction prioritizes TTL-expired leaves (oldest expiry
    first), followed by active leaves with the earliest ``last_access_ms`` weighted by
    remaining TTL headroom (preserving hot/longer-TTL prefixes over stale scans).
    """

    name = "TLRU"

    def __init__(self, *, default_ttl_ms: float = 15_000.0, name: str = "TLRU") -> None:
        super().__init__()
        if default_ttl_ms <= 0.0:
            raise ValueError(f"default_ttl_ms must be > 0, got {default_ttl_ms}")
        self._default_ttl_ms = float(default_ttl_ms)
        self.name = name

    def _reset_state(self) -> None:
        self._clock: int = 0
        self._last_access_ms: dict[str, dict[str, float]] = {t: {} for t in TIERS}
        self._expiry_ms: dict[str, dict[str, float]] = {t: {} for t in TIERS}
        self._pos: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._key_ttl_ms: dict[str, float] = {}
        self._exp_heap: dict[str, list[tuple[float, int, str]]] = {t: [] for t in TIERS}
        self._lru_heap: dict[str, list[tuple[float, int, str]]] = {t: [] for t in TIERS}

    def _next_pos(self) -> int:
        self._clock += 1
        return self._clock

    def _push_leaf(self, tier: str, key: str) -> None:
        if not self.ctx.is_tier_leaf(tier, key):
            return
        pos = self._pos[tier].get(key)
        if pos is None:
            return
        exp = self._expiry_ms[tier][key]
        acc = self._last_access_ms[tier][key]
        heapq.heappush(self._exp_heap[tier], (exp, pos, key))
        heapq.heappush(self._lru_heap[tier], (acc, pos, key))

    def on_llm_step_start(self, event: TraceEvent, prompt_keys: Sequence[str], now_ms: float) -> None:
        del now_ms
        if event.ttl_ms is not None:
            for k in prompt_keys:
                self._key_ttl_ms[k] = event.ttl_ms

    def on_tool_call_emit(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None:
        ttl = event.ttl_ms if event.ttl_ms is not None else max(self._default_ttl_ms, event.expected_tool_wait_ms * 1.5)
        for k in prefix_keys:
            self._key_ttl_ms[k] = max(self._key_ttl_ms.get(k, 0.0), ttl)
            rec = self.ctx.blocks.get(k)
            if rec is not None and rec.tier is not None and k in self._expiry_ms[rec.tier]:
                self._expiry_ms[rec.tier][k] = max(self._expiry_ms[rec.tier][k], now_ms + ttl)

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        del is_promotion, is_prefetch
        pos = self._next_pos()
        ttl = self._key_ttl_ms.get(key, self._default_ttl_ms)
        self._pos[tier][key] = pos
        self._last_access_ms[tier][key] = now_ms
        self._expiry_ms[tier][key] = now_ms + ttl
        self._push_leaf(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        if key not in self._pos[tier]:
            return
        pos = self._next_pos()
        ttl = self._key_ttl_ms.get(key, self._default_ttl_ms)
        self._pos[tier][key] = pos
        self._last_access_ms[tier][key] = now_ms
        self._expiry_ms[tier][key] = now_ms + ttl
        self._push_leaf(tier, key)

    def on_remove(self, tier: str, key: str) -> None:
        self._pos[tier].pop(key, None)
        self._last_access_ms[tier].pop(key, None)
        self._expiry_ms[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._push_leaf(tier, key)

    def select_victim(self, tier: str, now_ms: float) -> str:
        ctx, blocks = self.ctx, self.ctx.blocks
        pos_map = self._pos[tier]
        exp_map = self._expiry_ms[tier]

        # 1. Evict any TTL-expired leaf first (earliest expiry first)
        skipped_exp: list[tuple[float, int, str]] = []
        exp_heap = self._exp_heap[tier]
        while exp_heap:
            exp, pos, key = exp_heap[0]
            if pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                heapq.heappop(exp_heap)
                continue
            cur_exp = exp_map.get(key, exp)
            if cur_exp > exp + 1e-12:
                heapq.heappop(exp_heap)
                heapq.heappush(exp_heap, (cur_exp, pos, key))
                continue
            if cur_exp > now_ms:
                break
            heapq.heappop(exp_heap)
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped_exp.append((cur_exp, pos, key))
                continue
            for item in skipped_exp:
                heapq.heappush(exp_heap, item)
            return key
        for item in skipped_exp:
            heapq.heappush(exp_heap, item)

        # 2. Otherwise evict oldest accessed leaf (LRU tie-broken by earliest expiry)
        skipped_lru: list[tuple[float, int, str]] = []
        lru_heap = self._lru_heap[tier]
        victim: str | None = None
        while lru_heap:
            acc, pos, key = heapq.heappop(lru_heap)
            if pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped_lru.append((acc, pos, key))
                continue
            victim = key
            break
        for item in skipped_lru:
            heapq.heappush(lru_heap, item)
        if victim is not None:
            return victim
        return self._fallback_leaf_scan(
            tier,
            now_ms,
            lambda k: (0 if exp_map.get(k, math.inf) <= now_ms else 1, self._last_access_ms[tier].get(k, 0.0), pos_map.get(k, 0)),
        )


class PriorityRadixPolicy(_RadixPolicyBase):
    """Leaf-first Priority-aware Radix LRU (SGLang Topic 3.2 ``priority``).

    Assigns integer priority classes to prefix blocks (honoring explicit ``TraceEvent.priority``
    when non-zero, or deriving causal phase priority: shared/tool/fanout > reasoning >
    speculative > single-turn init). Evicts the lowest-priority evictable leaf first,
    breaking ties by oldest LRU access order.
    """

    name = "Priority"
    _PHASE_DEFAULT_PRIORITY: dict[str, int] = {
        "INIT_SYSTEM": 1,
        "SPECULATIVE_BRANCH": 1,
        "REASONING_STEP": 2,
        "SYNTHESIS": 2,
        "TOOL_WAIT_RESUME": 3,
        "SUBAGENT_TASK": 3,
    }

    def __init__(self, *, name: str = "Priority") -> None:
        super().__init__()
        self.name = name

    def _reset_state(self) -> None:
        self._clock: int = 0
        self._priority: dict[str, int] = {}
        self._pos: dict[str, dict[str, int]] = {t: {} for t in TIERS}
        self._heap: dict[str, list[tuple[int, int, str]]] = {t: [] for t in TIERS}

    def _next_pos(self) -> int:
        self._clock += 1
        return self._clock

    def _push_leaf(self, tier: str, key: str) -> None:
        if not self.ctx.is_tier_leaf(tier, key):
            return
        pos = self._pos[tier].get(key)
        if pos is None:
            return
        prio = self._priority.get(key, 1)
        heapq.heappush(self._heap[tier], (prio, pos, key))

    def on_llm_step_start(self, event: TraceEvent, prompt_keys: Sequence[str], now_ms: float) -> None:
        del now_ms
        step_prio = event.priority if event.priority != 0 else self._PHASE_DEFAULT_PRIORITY.get(event.phase, 1)
        for k in prompt_keys:
            prev = self._priority.get(k)
            if prev is None or step_prio > prev:
                self._priority[k] = step_prio

    def on_tool_call_emit(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None:
        del now_ms
        boost = event.priority if event.priority != 0 else 3
        for k in prefix_keys:
            if boost > self._priority.get(k, 0):
                self._priority[k] = boost
                rec = self.ctx.blocks.get(k)
                if rec is not None and rec.tier is not None:
                    self._push_leaf(rec.tier, k)

    def on_subagent_fanout(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None:
        del now_ms
        boost = event.priority if event.priority != 0 else 4
        for k in prefix_keys:
            if boost > self._priority.get(k, 0):
                self._priority[k] = boost
                rec = self.ctx.blocks.get(k)
                if rec is not None and rec.tier is not None:
                    self._push_leaf(rec.tier, k)

    def on_session_complete(
        self,
        event: TraceEvent,
        private_suffix_keys: Sequence[str],
        unshared_prompt_keys: Sequence[str],
        session_all_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        del event, session_all_keys, now_ms
        for k in private_suffix_keys:
            self._priority[k] = 0
            rec = self.ctx.blocks.get(k)
            if rec is not None and rec.tier is not None:
                self._push_leaf(rec.tier, k)
        for k in unshared_prompt_keys:
            self._priority[k] = min(self._priority.get(k, 1), 0)
            rec = self.ctx.blocks.get(k)
            if rec is not None and rec.tier is not None:
                self._push_leaf(rec.tier, k)

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        del now_ms, is_promotion, is_prefetch
        pos = self._next_pos()
        self._pos[tier][key] = pos
        self._priority.setdefault(key, 1)
        self._push_leaf(tier, key)

    def on_hit(self, tier: str, key: str, now_ms: float) -> None:
        del now_ms
        if key not in self._pos[tier]:
            return
        self._pos[tier][key] = self._next_pos()
        self._push_leaf(tier, key)

    def on_remove(self, tier: str, key: str) -> None:
        self._pos[tier].pop(key, None)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._push_leaf(tier, key)

    def select_victim(self, tier: str, now_ms: float) -> str:
        ctx, blocks = self.ctx, self.ctx.blocks
        pos_map = self._pos[tier]
        heap = self._heap[tier]
        skipped: list[tuple[int, int, str]] = []
        victim: str | None = None
        while heap:
            prio, pos, key = heapq.heappop(heap)
            if pos_map.get(key) != pos or self._priority.get(key, 1) != prio or not ctx.is_tier_leaf(tier, key):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((prio, pos, key))
                continue
            victim = key
            break
        for item in skipped:
            heapq.heappush(heap, item)
        if victim is not None:
            return victim
        return self._fallback_leaf_scan(tier, now_ms, lambda k: (self._priority.get(k, 1), pos_map.get(k, 0)))


class PhaseGuardKVPolicy(S3FIFOPrefixPolicy):
    """PhaseGuard-KV v3: Analytical Value-Density & Online Dual-Controller Session-FSM Policy.

    Zero hardcoded magic thresholds:
      1. Marginal Value Density: saved(b) = min(fetch_cost, recompute_cost);
         density(b) = P(resume) * saved(b) / (block_MiB * tau_s).
      2. Online L1 Shadow Price (lambda_L1) step-level multiplicative controller + dynamic pin budget
         (L1_cap - decode_reserve - prefetch_reserve), preempting lowest-density pins first.
      3. Per-tool-class online wait residual quantile Q_rho(actual/prior) replacing 1.5x & 6000 ms.
      4. Three-gate prefetch controller (Value/Admission, H2D Backpressure, Physical Deadline).
      5. Live-reader fanout trunk density = live_readers * saved(b) / block_MiB (decays naturally to 0).
    """

    name = "PhaseGuard-KV"

    def __init__(
        self,
        *,
        static_pin_ratio: float | None = None,
        static_prefetch_ratio: float | None = None,
        static_pin_multiplier: float | None = None,
    ) -> None:
        super().__init__()
        self._static_pin_ratio = static_pin_ratio
        self._static_prefetch_ratio = static_prefetch_ratio
        self._static_pin_multiplier = static_pin_multiplier

    def _reset_state(self) -> None:
        super()._reset_state()
        cfg = self.ctx.config
        self._block_mib = max(1e-6, cfg.kv_bytes_per_block / (1024.0 * 1024.0))
        self._saved_l2_ms = cfg.block_saved_ms("L2", include_overhead=False)
        self._saved_l3_ms = cfg.block_saved_ms("L3", include_overhead=False)

        # Online L1 turnover & shadow price lambda_L1 [ms saved / (MiB * s)]
        self._l1_insert_ts: dict[str, float] = {}
        self._ewma_l1_turnover_s = 1.8
        self._lambda_ref = max(1e-6, self._saved_l2_ms / (self._block_mib * self._ewma_l1_turnover_s))
        self._lambda_l1 = self._lambda_ref

        # Online per-tool-class wait residual quantile Q_rho(actual / prior)
        self._wait_ratios: dict[tuple[str, int], deque[float]] = {}
        self._active_tool_emit: dict[str, tuple[float, float, tuple[str, int]]] = {}
        self._pin_quantile_rho = 0.85
        self._ewma_pin_miss = 0.0
        self._ewma_pin_waste = 0.0
        self._ewma_resume_prob = 0.95

        # Unbiased Laplace-smoothed prefetch waste & H2D lead controller
        self._pf_consumed_blocks = 0
        self._pf_wasted_blocks = 0
        self._ewma_lead_ms = 0.0
        self._ewma_prefetch_blocks = 0.0
        self._lead_shortfall_hist: deque[float] = deque(maxlen=32)
        self._pending_pf_hint: dict[str, tuple[float, float]] = {}

        # Band 0 (cold completed), Band 2 (fanout trunk density), Band 3 (value-density pins)
        self._cold_suffix: set[str] = set()
        self._cold_prompt: set[str] = set()
        self._cold_heap: dict[str, list[tuple[int, int, str]]] = {t: [] for t in TIERS}
        self._parent_trunk_keys: dict[str, set[str]] = {}
        self._parent_live_readers: dict[str, int] = {}
        self._key_trunk_parents: dict[str, set[str]] = {}
        self._trunk_density: dict[str, float] = {}
        self._trunk_leaf_heap: dict[str, list[tuple[float, int, str]]] = {t: [] for t in TIERS}
        self._pinned_l1: dict[str, tuple[float, float]] = {}
        self._pin_sessions: dict[str, dict[str, tuple[float, float]]] = {}
        self._session_pinned_keys: dict[str, set[str]] = {}
        self._pin_evict_heap: list[tuple[float, float, str]] = []

    def _pf_waste_rate(self) -> float:
        return self._pf_wasted_blocks / (self._pf_consumed_blocks + self._pf_wasted_blocks + 64.0)

    def _tool_class_key(self, phase: str, prior_ms: float) -> tuple[str, int]:
        return (phase, int(math.floor(math.log2(max(16.0, prior_ms)))) // 2)

    def _quantile_multiplier(self, cls_key: tuple[str, int]) -> float:
        if self._static_pin_multiplier is not None:
            return self._static_pin_multiplier
        hist = self._wait_ratios.get(cls_key)
        if not hist or len(hist) < 4:
            return 1.35
        ordered = sorted(hist)
        pos = self._pin_quantile_rho * (len(ordered) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        q = ordered[lo] if lo == hi else ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
        return max(0.5, min(3.5, q))

    def _block_wait_density(self, wait_ms: float) -> float:
        if self._saved_l3_ms <= 0.0 or wait_ms <= 0.0:
            return 0.0
        return (self._ewma_resume_prob * self._saved_l3_ms) / (self._block_mib * max(0.05, wait_ms / 1000.0))

    def _pin_budget_blocks(self, now_ms: float) -> int:
        del now_ms
        l1_cap = self.ctx.config.l1_capacity_blocks
        if l1_cap <= 0:
            return 0
        if self._static_pin_ratio is not None:
            return max(0, min(l1_cap, int(self._static_pin_ratio * l1_cap)))
        decode_reserve = max(
            int(math.ceil(self.ctx.ewma_request_blocks())),
            int(math.ceil(self.ctx.active_live_session_count() * max(1.0, self.ctx.ewma_output_blocks()))),
        )
        prefetch_reserve = int(math.ceil(self._ewma_prefetch_blocks))
        return max(0, l1_cap - min(l1_cap, decode_reserve + prefetch_reserve))

    def _enqueue_leaf(self, tier: str, key: str) -> None:
        if key not in self.ctx.tiers[tier] or not self.ctx.is_tier_leaf(tier, key):
            return
        pos = self._pos[tier].get(key)
        if pos is None:
            return
        if key in self._cold_suffix:
            heapq.heappush(self._cold_heap[tier], (0, pos, key))
        elif key in self._cold_prompt:
            heapq.heappush(self._cold_heap[tier], (1, pos, key))
        if (td := self._trunk_density.get(key, 0.0)) > 0.0:
            heapq.heappush(self._trunk_leaf_heap[tier], (td, pos, key))
        self._push_leaf_queue(tier, key)

    def _unpin_key(self, key: str) -> None:
        self._pinned_l1.pop(key, None)
        if smap := self._pin_sessions.pop(key, None):
            for sid in smap:
                if (sk := self._session_pinned_keys.get(sid)) is not None:
                    sk.discard(key)
                    if not sk:
                        self._session_pinned_keys.pop(sid, None)

    def _peek_weakest_pin(self) -> tuple[float, float, str] | None:
        while self._pin_evict_heap:
            dens, exp, k = self._pin_evict_heap[0]
            cur = self._pinned_l1.get(k)
            if cur is None or abs(cur[1] - dens) > 1e-12 or abs(cur[0] - exp) > 1e-12:
                heapq.heappop(self._pin_evict_heap)
                continue
            return (dens, exp, k)
        return None

    def _pop_weakest_pin(self) -> str | None:
        if top := self._peek_weakest_pin():
            heapq.heappop(self._pin_evict_heap)
            self._unpin_key(top[2])
            return top[2]
        if self._pinned_l1:
            k = min(self._pinned_l1, key=lambda key: (self._pinned_l1[key][1], self._pinned_l1[key][0]))
            self._unpin_key(k)
            return k
        return None

    def _enforce_pin_budget(self, now_ms: float) -> None:
        budget = self._pin_budget_blocks(now_ms)
        l1_set = self.ctx.tiers["L1"]
        while len(self._pinned_l1) > budget and (evicted := self._pop_weakest_pin()) is not None:
            if evicted in l1_set and self.ctx.is_tier_leaf("L1", evicted):
                self._enqueue_leaf("L1", evicted)

    def _purge_expired_pins(self, now_ms: float) -> None:
        expired = [k for k, (exp, _) in self._pinned_l1.items() if exp <= now_ms]
        if not expired:
            return
        l1_set = self.ctx.tiers["L1"]
        expired_sessions: set[str] = set()
        for k in expired:
            if smap := self._pin_sessions.get(k):
                expired_sessions.update(smap.keys())
            self._unpin_key(k)
            if k in l1_set and self.ctx.is_tier_leaf("L1", k):
                self._enqueue_leaf("L1", k)
        if expired_sessions:
            self._ewma_pin_waste = 0.85 * self._ewma_pin_waste + 0.15
            self._lambda_l1 = min(self._lambda_ref * 6.0, self._lambda_l1 * 1.04)
            if self._ewma_pin_waste > 0.25 and self._ewma_pin_miss < 0.02:
                self._pin_quantile_rho = max(0.72, self._pin_quantile_rho - 0.01)

    def _release_session_pins(self, session_id: str) -> bool:
        keys = self._session_pinned_keys.pop(session_id, None)
        if not keys:
            return False
        l1_set = self.ctx.tiers["L1"]
        for key in list(keys):
            smap = self._pin_sessions.get(key)
            if smap is None:
                continue
            smap.pop(session_id, None)
            if not smap:
                self._pin_sessions.pop(key, None)
                self._pinned_l1.pop(key, None)
                if key in l1_set and self.ctx.is_tier_leaf("L1", key):
                    self._enqueue_leaf("L1", key)
            else:
                best = (max(v[0] for v in smap.values()), max(v[1] for v in smap.values()))
                self._pinned_l1[key] = best
                heapq.heappush(self._pin_evict_heap, (best[1], best[0], key))
        return True

    def _recompute_trunk_density(self, key: str) -> None:
        parents = self._key_trunk_parents.get(key)
        live_readers = sum(self._parent_live_readers.get(p, 0) for p in parents) if parents else 0
        if live_readers <= 0:
            self._trunk_density.pop(key, None)
            self._key_trunk_parents.pop(key, None)
        else:
            self._trunk_density[key] = (live_readers * self._saved_l3_ms) / self._block_mib
        rec = self.ctx.blocks.get(key)
        if rec is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, key):
            self._enqueue_leaf(rec.tier, key)

    def _is_pinned_l1(self, tier: str, key: str, now_ms: float) -> bool:
        return tier == "L1" and (e := self._pinned_l1.get(key)) is not None and e[0] > now_ms

    def _is_protected(self, tier: str, key: str, now_ms: float) -> bool:
        return self._is_pinned_l1(tier, key, now_ms) or self._trunk_density.get(key, 0.0) > 0.0

    # --- Pure Read-Only Queries & Event-Loop Hooks ---

    def get_pinned_l1_bytes(self, now_ms: float) -> int:
        return sum(1 for exp, _ in self._pinned_l1.values() if exp > now_ms) * self.ctx.config.kv_bytes_per_block

    def get_pin_budget_bytes(self, now_ms: float) -> int:
        return self._pin_budget_blocks(now_ms) * self.ctx.config.kv_bytes_per_block

    def pinned_l1_keys(self, now_ms: float) -> frozenset[str]:
        return frozenset(k for k, (exp, _) in self._pinned_l1.items() if exp > now_ms)

    def policy_diagnostics(self, now_ms: float) -> dict[str, float]:
        l1_cap = max(1, self.ctx.config.l1_capacity_blocks)
        return {
            "lambda_l1_ms_per_mib_s": round(self._lambda_l1, 6),
            "lambda_ref_ms_per_mib_s": round(self._lambda_ref, 6),
            "pin_quantile_rho": round(self._pin_quantile_rho, 4),
            "ewma_l1_turnover_s": round(self._ewma_l1_turnover_s, 4),
            "online_pf_waste_rate": round(self._pf_waste_rate(), 4),
            "dynamic_pin_budget_ratio": round(self._pin_budget_blocks(now_ms) / l1_cap, 4),
            "saved_l2_ms_per_block": round(self._saved_l2_ms, 6),
            "saved_l3_ms_per_block": round(self._saved_l3_ms, 6),
        }

    def on_tick(self, now_ms: float) -> None:
        self._purge_expired_pins(now_ms)
        self._enforce_pin_budget(now_ms)

    def on_step_end(self, now_ms: float) -> None:
        self._enforce_pin_budget(now_ms)

    def on_step_reloaded(self, tier_from: str, now_ms: float, *, is_tool_session: bool) -> None:
        del tier_from, now_ms
        if is_tool_session:
            self._lambda_l1 = max(self._lambda_ref * 0.15, self._lambda_l1 * 0.94)
        elif self._pinned_l1:
            self._lambda_l1 = min(self._lambda_ref * 6.0, self._lambda_l1 * 1.04)

    def on_prefetch_outcome(self, consumed: bool) -> None:
        if consumed:
            self._pf_consumed_blocks += 1
        else:
            self._pf_wasted_blocks += 1

    def on_insert(self, tier: str, key: str, now_ms: float, *, is_promotion: bool = False, is_prefetch: bool = False) -> None:
        if tier == "L1":
            self._l1_insert_ts[key] = now_ms
        pos = self._next_pos()
        self._pos[tier][key] = pos
        if is_prefetch or is_promotion or key in self._ghost[tier]:
            self._ghost[tier].pop(key, None)
            self._m_set[tier].add(key)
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
        if tier == "L1":
            self._l1_insert_ts.pop(key, None)
            if key in self._pinned_l1:
                self._unpin_key(key)

    def on_become_leaf(self, tier: str, key: str) -> None:
        self._enqueue_leaf(tier, key)

    # --- Causal Session-FSM Hooks ---

    def on_llm_step_start(self, event: TraceEvent, prompt_keys: Sequence[str], now_ms: float) -> None:
        emit_rec = self._active_tool_emit.pop(event.session_id, None)
        had_pin = self._release_session_pins(event.session_id)
        if emit_rec is not None:
            t_emit, prior_ms, cls_key = emit_rec
            self._wait_ratios.setdefault(cls_key, deque(maxlen=32)).append(max(1.0, now_ms - t_emit) / max(1.0, prior_ms))
            self._ewma_resume_prob = 0.92 * self._ewma_resume_prob + 0.08
            if had_pin:
                self._ewma_pin_miss *= 0.85
                self._ewma_pin_waste *= 0.85
            else:
                self._ewma_pin_miss = 0.85 * self._ewma_pin_miss + 0.15
                if self._ewma_pin_miss > 0.05:
                    self._pin_quantile_rho = min(0.96, self._pin_quantile_rho + 0.02)
        if (pf_hint := self._pending_pf_hint.pop(event.session_id, None)) is not None:
            self._lead_shortfall_hist.append(max(0.0, pf_hint[1] - max(0.0, now_ms - pf_hint[0])))
        for k in prompt_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)

    def on_tool_call_emit(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None:
        budget = self._pin_budget_blocks(now_ms)
        if budget <= 0 or event.expected_tool_wait_ms <= 0.0 or self._saved_l3_ms <= 0.0:
            return
        cls_key = self._tool_class_key(event.phase, event.expected_tool_wait_ms)
        self._active_tool_emit[event.session_id] = (now_ms, event.expected_tool_wait_ms, cls_key)
        pin_duration = event.expected_tool_wait_ms * self._quantile_multiplier(cls_key)
        density = self._block_wait_density(pin_duration)
        if self._static_pin_ratio is None and density < self._lambda_l1:
            return

        pin_until = now_ms + pin_duration
        l1_set = self.ctx.tiers["L1"]
        resident_keys = [k for k in prefix_keys if k in l1_set][:budget]
        if not resident_keys:
            return
        sess_set = self._session_pinned_keys.setdefault(event.session_id, set())
        for k in resident_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)
            if k in self._s_set["L1"]:
                self._s_set["L1"].discard(k)
                self._m_set["L1"].add(k)
                self._pos["L1"][k] = self._next_pos()
                self._freq["L1"][k] = max(1, self._freq["L1"].get(k, 0))
            if k not in self._pinned_l1:
                if len(self._pinned_l1) >= budget:
                    weakest = self._peek_weakest_pin()
                    if weakest is not None and weakest[0] > density and self._static_pin_ratio is None:
                        break
                    if (evicted := self._pop_weakest_pin()) is not None and evicted in l1_set and self.ctx.is_tier_leaf("L1", evicted):
                        self._enqueue_leaf("L1", evicted)
                self._pinned_l1[k] = (pin_until, density)
                heapq.heappush(self._pin_evict_heap, (density, pin_until, k))
            else:
                old_exp, old_dens = self._pinned_l1[k]
                best = (max(old_exp, pin_until), max(old_dens, density))
                self._pinned_l1[k] = best
                heapq.heappush(self._pin_evict_heap, (best[1], best[0], k))
            smap = self._pin_sessions.setdefault(k, {})
            prev = smap.get(event.session_id, (0.0, 0.0))
            smap[event.session_id] = (max(prev[0], pin_until), max(prev[1], density))
            sess_set.add(k)

    def on_prefetch_hint(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> list[str]:
        cfg = self.ctx.config
        if self._static_prefetch_ratio is not None:
            cap_pf = int(self._static_prefetch_ratio * cfg.l1_capacity_blocks)
            out: list[str] = []
            for k in prefix_keys:
                rec = self.ctx.blocks.get(k)
                if rec is None or rec.tier is None or len(out) >= cap_pf:
                    break
                if rec.tier == "L2":
                    out.append(k)
            return out

        self._pending_pf_hint[event.session_id] = (now_ms, event.lead_time_ms)
        if event.lead_time_ms > 0.0:
            self._ewma_lead_ms = event.lead_time_ms if self._ewma_lead_ms <= 0.0 else 0.85 * self._ewma_lead_ms + 0.15 * event.lead_time_ms

        # Gate 1 — Admission / Value Gate (using unbiased Laplace-smoothed waste rate)
        waste = self._pf_waste_rate()
        dma_per_blk_ms = (cfg.kv_bytes_per_block / cfg.l2_pcie_bw_bytes_per_s) * 1000.0
        if self._saved_l2_ms <= 0.0 or cfg.block_recompute_ms(1) <= dma_per_blk_ms:
            return []
        if (1.0 - waste) * self._saved_l2_ms <= waste * dma_per_blk_ms * 1.5:
            return []

        # Gate 2 — H2D Backpressure Gate
        backlog_ms = self.ctx.bus_backlog_ms("pcie_h2d", now_ms)
        theta = max(0.25, min(1.25, 1.0 / (1.0 + 4.0 * waste)))
        ref_lead = max(1.0, self._ewma_lead_ms if self._ewma_lead_ms > 0.0 else event.lead_time_ms)
        if backlog_ms > 0.0 and backlog_ms >= theta * ref_lead:
            return []

        # Gate 3 — Physical Deadline & Non-Protected Headroom Gate
        p10_shortfall = sorted(self._lead_shortfall_hist)[int(0.10 * (len(self._lead_shortfall_hist) - 1))] if len(self._lead_shortfall_hist) >= 4 else 0.0
        eff_lead_ms = max(0.0, event.lead_time_ms - p10_shortfall)
        avail_slack_ms = eff_lead_ms - backlog_ms
        if eff_lead_ms > 0.0 and avail_slack_ms <= cfg.l2_access_overhead_ms:
            return []

        max_blocks = max(1, cfg.l1_capacity_blocks - len(self._pinned_l1) - len(self._trunk_density))
        if (backlog_ms > 0.0 or waste > 0.08) and eff_lead_ms > cfg.l2_access_overhead_ms:
            n_deadline = int(((avail_slack_ms - cfg.l2_access_overhead_ms) * cfg.l2_pcie_bw_bytes_per_s / 1000.0) / cfg.kv_bytes_per_block)
            if n_deadline <= 0:
                return []
            max_blocks = min(max_blocks, n_deadline)

        l2_keys: list[str] = []
        for k in prefix_keys:
            rec = self.ctx.blocks.get(k)
            if rec is None or rec.tier is None:
                break
            if rec.tier == "L2":
                l2_keys.append(k)
                if len(l2_keys) >= max_blocks:
                    break
        if l2_keys:
            self._ewma_prefetch_blocks = 0.85 * self._ewma_prefetch_blocks + 0.15 * len(l2_keys)
        return l2_keys

    def on_subagent_fanout(self, event: TraceEvent, prefix_keys: Sequence[str], now_ms: float) -> None:
        del now_ms
        self._parent_live_readers[event.session_id] = max(1, event.fanout_width) + 1
        parent_set = self._parent_trunk_keys.setdefault(event.session_id, set())
        l1_set = self.ctx.tiers["L1"]
        for k in prefix_keys:
            self._cold_suffix.discard(k)
            self._cold_prompt.discard(k)
            parent_set.add(k)
            self._key_trunk_parents.setdefault(k, set()).add(event.session_id)
            if k in l1_set:
                if k in self._s_set["L1"]:
                    self._s_set["L1"].discard(k)
                    self._m_set["L1"].add(k)
                    self._pos["L1"][k] = self._next_pos()
                self._freq["L1"][k] = 3
            self._recompute_trunk_density(k)

    def on_branch_pruned(self, event: TraceEvent, unshared_keys: Sequence[str], now_ms: float) -> list[str]:
        del event, now_ms
        blocks = self.ctx.blocks
        return sorted(
            (k for k in unshared_keys if k in blocks and blocks[k].tier is not None and blocks[k].ref_count == 0),
            key=lambda k: blocks[k].depth,
            reverse=True,
        )

    def on_session_complete(
        self,
        event: TraceEvent,
        private_suffix_keys: Sequence[str],
        unshared_prompt_keys: Sequence[str],
        session_all_keys: Sequence[str],
        now_ms: float,
    ) -> None:
        del session_all_keys, now_ms
        if self._active_tool_emit.pop(event.session_id, None) is not None:
            self._ewma_resume_prob *= 0.92
        self._pending_pf_hint.pop(event.session_id, None)
        self._release_session_pins(event.session_id)

        if trunk_keys := self._parent_trunk_keys.pop(event.session_id, None):
            self._parent_live_readers.pop(event.session_id, None)
            for k in trunk_keys:
                if (pset := self._key_trunk_parents.get(k)) is not None:
                    pset.discard(event.session_id)
                self._recompute_trunk_density(k)

        if event.parent_session_id and event.parent_session_id in self._parent_live_readers:
            self._parent_live_readers[event.parent_session_id] = max(1, self._parent_live_readers[event.parent_session_id] - 1)
            for k in self._parent_trunk_keys.get(event.parent_session_id, ()):
                self._recompute_trunk_density(k)

        blocks = self.ctx.blocks
        for k in private_suffix_keys:
            if self._trunk_density.get(k, 0.0) <= 0.0:
                self._cold_suffix.add(k)
                self._cold_prompt.discard(k)
                if (rec := blocks.get(k)) is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                    self._enqueue_leaf(rec.tier, k)
        for k in unshared_prompt_keys:
            if self._trunk_density.get(k, 0.0) <= 0.0 and k not in self._cold_suffix:
                self._cold_prompt.add(k)
                if (rec := blocks.get(k)) is not None and rec.tier is not None and self.ctx.is_tier_leaf(rec.tier, k):
                    self._enqueue_leaf(rec.tier, k)

    # --- Compact Unified Banded Leaf-First Victim Selection ---

    def _evict_cold(self, tier: str, now_ms: float) -> str | None:
        heap, pos_map = self._cold_heap[tier], self._pos[tier]
        ctx, blocks, tier_set = self.ctx, self.ctx.blocks, self.ctx.tiers[tier]
        skipped: list[tuple[int, int, str]] = []
        victim: str | None = None
        while heap:
            sub, pos, key = heapq.heappop(heap)
            in_set = (key in self._cold_suffix) if sub == 0 else (key in self._cold_prompt)
            if not in_set or key not in tier_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key) or self._is_pinned_l1(tier, key, now_ms):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((sub, pos, key))
                continue
            if sub == 1:
                self._record_ghost(tier, key)
            victim = key
            break
        for item in skipped:
            heapq.heappush(heap, item)
        return victim

    def _evict_trunk(self, tier: str, now_ms: float) -> str | None:
        heap, pos_map = self._trunk_leaf_heap[tier], self._pos[tier]
        ctx, blocks, tier_set = self.ctx, self.ctx.blocks, self.ctx.tiers[tier]
        skipped: list[tuple[float, int, str]] = []
        victim: str | None = None
        while heap:
            td, pos, key = heapq.heappop(heap)
            cur = self._trunk_density.get(key, 0.0)
            if cur <= 0.0 or abs(cur - td) > 1e-12 or key not in tier_set or pos_map.get(key) != pos or not ctx.is_tier_leaf(tier, key) or self._is_pinned_l1(tier, key, now_ms):
                continue
            rec = blocks[key]
            if rec.ref_count > 0 or rec.ready_ms > now_ms:
                skipped.append((td, pos, key))
                continue
            victim = key
            break
        for item in skipped:
            heapq.heappush(heap, item)
        return victim

    def _record_l1_turnover(self, key: str, now_ms: float) -> None:
        if (ins_t := self._l1_insert_ts.get(key)) is not None and now_ms > ins_t:
            self._ewma_l1_turnover_s = 0.92 * self._ewma_l1_turnover_s + 0.08 * max(0.05, (now_ms - ins_t) / 1000.0)
            self._lambda_ref = max(1e-6, self._saved_l2_ms / (self._block_mib * self._ewma_l1_turnover_s))

    def _select_band01(self, tier: str, now_ms: float) -> str | None:
        v = self._evict_cold(tier, now_ms)
        return v if v is not None else self._evict_s3fifo_order(tier, now_ms)

    def select_prefetch_eviction_victim(self, now_ms: float) -> str | None:
        return self._select_band01("L1", now_ms)

    def select_victim(self, tier: str, now_ms: float) -> str:
        for cand in (self._select_band01(tier, now_ms), self._evict_trunk(tier, now_ms)):
            if cand is not None:
                if tier == "L1":
                    self._record_l1_turnover(cand, now_ms)
                return cand

        # Band 3: Emergency anti-deadlock preemption of lowest-density ready L1 pin
        blocks, ctx = self.ctx.blocks, self.ctx
        if tier == "L1" and self._pinned_l1:
            ordered_pins = sorted(self._pinned_l1.items(), key=lambda it: (it[1][1], it[1][0]))
            for allow_inflight in (False, True):
                for key, _ in ordered_pins:
                    if key in ctx.tiers["L1"] and ctx.is_tier_leaf("L1", key) and blocks[key].ref_count == 0:
                        if allow_inflight or blocks[key].ready_ms <= now_ms:
                            self._unpin_key(key)
                            self._record_l1_turnover(key, now_ms)
                            return key

        pos_map = self._pos[tier]

        def _rank(k: str) -> tuple[Any, ...]:
            if self._is_pinned_l1(tier, k, now_ms):
                return (4, self._pinned_l1[k][1], pos_map.get(k, 0))
            if (td := self._trunk_density.get(k, 0.0)) > 0.0:
                return (3, td, pos_map.get(k, 0))
            return (0 if k in self._cold_suffix else (1 if k in self._cold_prompt else 2), 0.0, pos_map.get(k, 0))

        victim = self._fallback_leaf_scan(tier, now_ms, _rank)
        if tier == "L1":
            if victim in self._pinned_l1:
                self._unpin_key(victim)
            self._record_l1_turnover(victim, now_ms)
        return victim


def create_policy(name: str) -> CachePolicy:
    """Instantiate one of the supported policies by canonical or SGLang Topic 3.2 name."""
    mapping: dict[str, Callable[[], CachePolicy]] = {
        "FIFO": FIFOPolicy,
        "LRU": LRUPolicy,
        "LFU": LFUPolicy,
        "RadixLRU": RadixLRUPolicy,
        "S3FIFO-Prefix": S3FIFOPrefixPolicy,
        "PhaseGuard-KV": PhaseGuardKVPolicy,
        "SLRU": SLRUPolicy,
        "TLRU": TLRUPolicy,
        "Priority": PriorityRadixPolicy,
        # SGLang Topic 3.2 lowercase canonical eviction policy names (all leaf-first Radix)
        "lru": lambda: RadixLRUPolicy(name="lru"),
        "slru": lambda: SLRUPolicy(name="slru"),
        "tlru": lambda: TLRUPolicy(name="tlru"),
        "priority": lambda: PriorityRadixPolicy(name="priority"),
    }
    if name not in mapping:
        raise ValueError(f"Unknown policy {name!r}; expected one of {list(mapping.keys())}")
    return mapping[name]()
