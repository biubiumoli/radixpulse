"""Minimal vLLM 0.6.3.post1-compatible PhaseGuardEvictor for real-GPU KV-cache protection.

Pure-Python implementation with zero hard ``vllm`` import requirement so unit tests and
local victim-sequence replays run anywhere; when ``vllm`` (0.6.3.post1) is installed,
subclasses ``vllm.core.evictor_v2.Evictor`` and hooks ``make_evictor`` before
``AsyncLLMEngine.from_engine_args`` so zero split-brain occurs from engine boot.
"""

from __future__ import annotations

import heapq
import inspect
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

try:  # pragma: no cover - exercised on live vLLM 0.6.3.post1 GPU nodes
    from vllm.core.evictor_v2 import Evictor as _VllmEvictorBase

    VLLM_EVICTOR_V2_AVAILABLE = True
except Exception:
    VLLM_EVICTOR_V2_AVAILABLE = False

    class _VllmEvictorBase:  # type: ignore[no-redef]
        pass


@dataclass
class _Entry:
    block_id: int
    content_hash: int
    num_hashed_tokens: int
    last_accessed: float
    seq: int
    tier: int  # 0 = released/one-shot, 1 = unprotected LRU, 2 = protected TOOL_WAIT
    pin_deadline: float = 0.0


class PhaseGuardEvictor(_VllmEvictorBase):
    """Lifecycle-aware KV block evictor implementing vLLM 0.6.3.post1 ``evictor_v2.Evictor``.

    Maintains two disjoint block tables (``_unprotected`` and ``_protected``) backed by
    lazy-deletion min-heaps for O(log N) eviction and timestamp updates without relying on
    OrderedDict mutation order.

    Eviction priority order (strictly anti-deadlock):
      Tier 0: Explicitly released / pruned / one-shot blocks (oldest, deepest leaf first).
      Tier 1: Unprotected or TTL-expired cached blocks (LRU, deepest leaf first).
      Tier 2: Active protected ``TOOL_WAIT`` blocks — only preempted when Tiers 0 & 1 are
              empty (earliest-expiring, oldest first), guaranteeing zero allocation deadlock.
    """

    def __init__(
        self,
        *,
        max_protected_blocks: int = 1280,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_protected_blocks < 0:
            raise ValueError(f"max_protected_blocks must be >= 0, got {max_protected_blocks}")
        self.max_protected_blocks = int(max_protected_blocks)
        self._clock = clock_fn
        self._seq = 0

        # Two disjoint resident tables: block_id -> _Entry
        self._unprotected: dict[int, _Entry] = {}
        self._protected: dict[int, _Entry] = {}

        # Lazy-deletion min-heaps:
        #   _unprotected_heap entries: (tier, last_accessed, -num_hashed_tokens, seq, block_id)
        #   _protected_heap entries:   (pin_deadline, last_accessed, -num_hashed_tokens, seq, block_id)
        self._unprotected_heap: list[tuple[int, float, int, int, int]] = []
        self._protected_heap: list[tuple[float, float, int, int, int]] = []

        # Lifecycle policy intent maps (keyed by content_hash)
        self._protected_hashes: dict[int, float] = {}
        self._released_hashes: set[int] = set()

        # Telemetry counters
        self.evictions_total: int = 0
        self.evictions_released: int = 0
        self.evictions_unpinned: int = 0
        self.evictions_protected_preempted: int = 0
        self.protected_saves_total: int = 0
        self.protected_add_hits: int = 0
        self.cap_demotions_total: int = 0

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._unprotected or block_id in self._protected

    @property
    def num_blocks(self) -> int:
        return len(self._unprotected) + len(self._protected)

    @property
    def num_protected_blocks(self) -> int:
        return len(self._protected)

    @property
    def num_unprotected_blocks(self) -> int:
        return len(self._unprotected)

    def _push_unprotected(self, entry: _Entry) -> None:
        self._unprotected[entry.block_id] = entry
        heapq.heappush(
            self._unprotected_heap,
            (entry.tier, entry.last_accessed, -entry.num_hashed_tokens, entry.seq, entry.block_id),
        )

    def _push_protected(self, entry: _Entry) -> None:
        self._protected[entry.block_id] = entry
        heapq.heappush(
            self._protected_heap,
            (entry.pin_deadline, entry.last_accessed, -entry.num_hashed_tokens, entry.seq, entry.block_id),
        )

    def _pop_oldest_protected_entry(self) -> _Entry | None:
        while self._protected_heap:
            pin_dl, last_acc, neg_tok, seq, bid = heapq.heappop(self._protected_heap)
            cur = self._protected.get(bid)
            if (
                cur is not None
                and cur.seq == seq
                and cur.pin_deadline == pin_dl
                and cur.last_accessed == last_acc
                and -cur.num_hashed_tokens == neg_tok
            ):
                del self._protected[bid]
                return cur
        return None

    def _demote_expired_and_overflow_protected(self, now: float) -> None:
        # 1. Demote any expired protected blocks back to Tier 1 unprotected LRU
        while self._protected_heap:
            pin_dl, last_acc, neg_tok, seq, bid = self._protected_heap[0]
            cur = self._protected.get(bid)
            if (
                cur is None
                or cur.seq != seq
                or cur.pin_deadline != pin_dl
                or cur.last_accessed != last_acc
                or -cur.num_hashed_tokens != neg_tok
            ):
                heapq.heappop(self._protected_heap)
                continue
            if pin_dl > now:
                break
            heapq.heappop(self._protected_heap)
            del self._protected[bid]
            self._protected_hashes.pop(cur.content_hash, None)
            cur.tier = 0 if cur.content_hash in self._released_hashes else 1
            cur.pin_deadline = 0.0
            cur.seq = self._next_seq()
            self._push_unprotected(cur)

        # 2. Enforce max_protected_blocks cap so active allocations never starve
        while len(self._protected) > self.max_protected_blocks:
            victim = self._pop_oldest_protected_entry()
            if victim is None:
                break
            victim.tier = 0 if victim.content_hash in self._released_hashes else 1
            victim.pin_deadline = 0.0
            victim.seq = self._next_seq()
            self._push_unprotected(victim)
            self.cap_demotions_total += 1

    def _prune_expired_intent_hashes(self, now: float) -> None:
        expired = [h for h, dl in self._protected_hashes.items() if dl <= now]
        for h in expired:
            self._protected_hashes.pop(h, None)

    def protect(self, content_hashes: Iterable[int], ttl_s: float = 30.0) -> int:
        """Protect paused agent prefix hashes until ``now + ttl_s`` within bounded cap."""
        if ttl_s <= 0.0:
            return 0
        now = self._clock()
        self._prune_expired_intent_hashes(now)
        self._demote_expired_and_overflow_protected(now)

        deadline = now + float(ttl_s)
        hash_set: set[int] = set()
        for h in content_hashes:
            ih = int(h)
            hash_set.add(ih)
            self._released_hashes.discard(ih)
            prev = self._protected_hashes.get(ih, 0.0)
            if deadline > prev:
                self._protected_hashes[ih] = deadline

        # Promote any already-free blocks matching these hashes into _protected
        if hash_set and self._unprotected:
            to_promote = [bid for bid, e in self._unprotected.items() if e.content_hash in hash_set]
            for bid in to_promote:
                e = self._unprotected.pop(bid)
                e.tier = 2
                e.pin_deadline = self._protected_hashes[e.content_hash]
                e.seq = self._next_seq()
                self._push_protected(e)
                self.protected_add_hits += 1

        # Refresh deadline on blocks already inside _protected
        if hash_set and self._protected:
            to_refresh = [bid for bid, e in self._protected.items() if e.content_hash in hash_set]
            for bid in to_refresh:
                e = self._protected[bid]
                new_dl = self._protected_hashes[e.content_hash]
                if new_dl > e.pin_deadline:
                    e.pin_deadline = new_dl
                    e.seq = self._next_seq()
                    self._push_protected(e)

        self._demote_expired_and_overflow_protected(now)
        return len(hash_set)

    # Alias matching simulator/lifecycle naming
    mark_tool_wait = protect

    def unprotect(self, content_hashes: Iterable[int]) -> int:
        """Clear soft-pin protection on ``content_hashes`` (returns to standard Tier 1 LRU)."""
        hash_set = {int(h) for h in content_hashes}
        for h in hash_set:
            self._protected_hashes.pop(h, None)
        if hash_set and self._protected:
            to_demote = [bid for bid, e in self._protected.items() if e.content_hash in hash_set]
            for bid in to_demote:
                e = self._protected.pop(bid)
                e.tier = 0 if e.content_hash in self._released_hashes else 1
                e.pin_deadline = 0.0
                e.seq = self._next_seq()
                self._push_unprotected(e)
        return len(hash_set)

    def release_session(self, content_hashes: Iterable[int]) -> int:
        """Mark completed/pruned/one-shot block hashes for Tier 0 immediate eviction."""
        hash_set = {int(h) for h in content_hashes}
        for h in hash_set:
            self._protected_hashes.pop(h, None)
            self._released_hashes.add(h)
        if hash_set and self._protected:
            to_release = [bid for bid, e in self._protected.items() if e.content_hash in hash_set]
            for bid in to_release:
                e = self._protected.pop(bid)
                e.tier = 0
                e.pin_deadline = 0.0
                e.seq = self._next_seq()
                self._push_unprotected(e)
        if hash_set and self._unprotected:
            to_bump = [bid for bid, e in self._unprotected.items() if e.content_hash in hash_set and e.tier != 0]
            for bid in to_bump:
                e = self._unprotected[bid]
                e.tier = 0
                e.seq = self._next_seq()
                self._push_unprotected(e)
        return len(hash_set)

    def add(
        self,
        block_id: int,
        content_hash: int,
        num_hashed_tokens: int,
        last_accessed: float,
    ) -> None:
        # Overwrite safely if block_id already present (ensures disjointness invariant)
        self._unprotected.pop(block_id, None)
        self._protected.pop(block_id, None)

        now = self._clock()
        ih = int(content_hash)
        pin_dl = self._protected_hashes.get(ih)
        seq = self._next_seq()

        if pin_dl is not None and pin_dl > now and self.max_protected_blocks > 0:
            entry = _Entry(
                block_id=block_id,
                content_hash=ih,
                num_hashed_tokens=int(num_hashed_tokens),
                last_accessed=float(last_accessed),
                seq=seq,
                tier=2,
                pin_deadline=pin_dl,
            )
            self._push_protected(entry)
            self.protected_add_hits += 1
            self._demote_expired_and_overflow_protected(now)
        else:
            if pin_dl is not None and pin_dl <= now:
                self._protected_hashes.pop(ih, None)
            tier = 0 if ih in self._released_hashes else 1
            entry = _Entry(
                block_id=block_id,
                content_hash=ih,
                num_hashed_tokens=int(num_hashed_tokens),
                last_accessed=float(last_accessed),
                seq=seq,
                tier=tier,
                pin_deadline=0.0,
            )
            self._push_unprotected(entry)

    def update(self, block_id: int, last_accessed: float) -> None:
        if block_id in self._unprotected:
            e = self._unprotected[block_id]
            e.last_accessed = float(last_accessed)
            e.seq = self._next_seq()
            self._push_unprotected(e)
        elif block_id in self._protected:
            e = self._protected[block_id]
            e.last_accessed = float(last_accessed)
            e.seq = self._next_seq()
            self._push_protected(e)

    def remove(self, block_id: int) -> None:
        if block_id in self._unprotected:
            del self._unprotected[block_id]
            return
        if block_id in self._protected:
            del self._protected[block_id]
            return
        raise ValueError(f"Attempting to remove block {block_id} that is not in evictor")

    def evict(self) -> tuple[int, int]:
        if self.num_blocks == 0:
            raise ValueError("No usable cache memory left")

        now = self._clock()
        self._demote_expired_and_overflow_protected(now)

        # Prefer Tier 0 (released) and Tier 1 (unprotected LRU) before Tier 2 (active pins)
        while self._unprotected_heap:
            tier, last_acc, neg_tok, seq, bid = heapq.heappop(self._unprotected_heap)
            cur = self._unprotected.get(bid)
            if (
                cur is not None
                and cur.seq == seq
                and cur.tier == tier
                and cur.last_accessed == last_acc
                and -cur.num_hashed_tokens == neg_tok
            ):
                del self._unprotected[bid]
                self.evictions_total += 1
                if tier == 0:
                    self.evictions_released += 1
                    self._released_hashes.discard(cur.content_hash)
                else:
                    self.evictions_unpinned += 1
                if self._protected:
                    self.protected_saves_total += 1
                return bid, cur.content_hash

        # Anti-deadlock escape valve: all remaining cached blocks are active pins
        victim = self._pop_oldest_protected_entry()
        if victim is None:
            raise ValueError("No usable cache memory left")
        self.evictions_total += 1
        self.evictions_protected_preempted += 1
        self._protected_hashes.pop(victim.content_hash, None)
        return victim.block_id, victim.content_hash

    def telemetry(self) -> dict[str, int]:
        return {
            "evictions_total": self.evictions_total,
            "evictions_released": self.evictions_released,
            "evictions_unpinned": self.evictions_unpinned,
            "evictions_protected_preempted": self.evictions_protected_preempted,
            "protected_saves_total": self.protected_saves_total,
            "protected_add_hits": self.protected_add_hits,
            "cap_demotions_total": self.cap_demotions_total,
            "num_protected_blocks": len(self._protected),
            "num_unprotected_blocks": len(self._unprotected),
            "free_table_blocks": self.num_blocks,
        }


class InstrumentedEvictorWrapper(_VllmEvictorBase):
    """Symmetric zero-behavior-change observer wrapping Stock LRUEvictor OR PhaseGuardEvictor.

    Passive ``agent_prefix_hashes`` registry NEVER alters eviction decisions; it enables
    symmetric ground-truth accounting of ``agent_prefix_evictions`` vs ``filler_evictions``
    and ``zero_free_blocks_events`` across both Stock LRU and PhaseGuardEvictor.
    """

    def __init__(self, inner: Any, *, mode_label: str = "stock_lru") -> None:
        self.inner = inner
        self.mode_label = mode_label
        self.agent_prefix_hashes: set[int] = set()
        self.evictions_total: int = 0
        self.agent_prefix_evictions: int = 0
        self.filler_evictions: int = 0
        self.agent_prefix_adds: int = 0
        self.filler_adds: int = 0
        self.zero_free_blocks_events: int = 0

    def register_agent_hashes(self, hashes: Iterable[int]) -> int:
        added = 0
        for h in hashes:
            ih = int(h)
            if ih not in self.agent_prefix_hashes:
                self.agent_prefix_hashes.add(ih)
                added += 1
        return added

    def protect(self, content_hashes: Iterable[int], ttl_s: float = 30.0) -> int:
        if hasattr(self.inner, "protect"):
            return int(self.inner.protect(content_hashes, ttl_s=ttl_s))
        return 0

    def unprotect(self, content_hashes: Iterable[int]) -> int:
        if hasattr(self.inner, "unprotect"):
            return int(self.inner.unprotect(content_hashes))
        return 0

    def release_session(self, content_hashes: Iterable[int]) -> int:
        if hasattr(self.inner, "release_session"):
            return int(self.inner.release_session(content_hashes))
        return 0

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.inner

    @property
    def num_blocks(self) -> int:
        return int(self.inner.num_blocks)

    @property
    def free_table(self) -> Any:
        return getattr(self.inner, "free_table", {})

    def add(
        self,
        block_id: int,
        content_hash: int,
        num_hashed_tokens: int,
        last_accessed: float,
    ) -> None:
        ih = int(content_hash)
        if ih in self.agent_prefix_hashes:
            self.agent_prefix_adds += 1
        else:
            self.filler_adds += 1
        self.inner.add(block_id, content_hash, num_hashed_tokens, last_accessed)

    def update(self, block_id: int, last_accessed: float) -> None:
        self.inner.update(block_id, last_accessed)

    def remove(self, block_id: int) -> None:
        self.inner.remove(block_id)

    def evict(self) -> tuple[int, int]:
        bid, chash = self.inner.evict()
        self.evictions_total += 1
        if int(chash) in self.agent_prefix_hashes:
            self.agent_prefix_evictions += 1
        else:
            self.filler_evictions += 1
        if self.inner.num_blocks == 0:
            self.zero_free_blocks_events += 1
        return bid, chash

    def telemetry(self) -> dict[str, Any]:
        base = {
            "mode_label": self.mode_label,
            "inner_class": type(self.inner).__name__,
            "evictions_total": self.evictions_total,
            "agent_prefix_evictions": self.agent_prefix_evictions,
            "filler_evictions": self.filler_evictions,
            "agent_prefix_adds": self.agent_prefix_adds,
            "filler_adds": self.filler_adds,
            "zero_free_blocks_events": self.zero_free_blocks_events,
            "free_table_blocks": self.num_blocks,
        }
        if hasattr(self.inner, "telemetry"):
            inner_t = self.inner.telemetry()
            base["protected_saves"] = int(inner_t.get("protected_saves_total", 0))
            base["protected_add_hits"] = int(inner_t.get("protected_add_hits", 0))
            base["evictions_protected_preempted"] = int(inner_t.get("evictions_protected_preempted", 0))
            base["cap_demotions_total"] = int(inner_t.get("cap_demotions_total", 0))
            base["num_protected_blocks"] = int(inner_t.get("num_protected_blocks", 0))
        else:
            base["protected_saves"] = 0
            base["protected_add_hits"] = 0
            base["evictions_protected_preempted"] = 0
            base["cap_demotions_total"] = 0
            base["num_protected_blocks"] = 0
        return base


def compute_vllm_block_hashes(
    token_ids: Sequence[int],
    block_size: int = 16,
    *,
    extra_keys: Any = None,
    use_vllm_native: bool = False,
) -> list[int]:
    """Compute exact vLLM 0.6.3.post1 prefix-chained block content hashes.

    Matches ``vllm.core.block.prefix_caching_block.PrefixCachingBlock.hash_block_tokens``:
      ``h0 = hash((True, None, *tok[:block_size]))``
      ``hi = hash((False, h_prev, *tok[i*block_size:(i+1)*block_size]))``
    (or includes ``extra_keys`` when non-None).
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    n_full = len(token_ids) // block_size
    if n_full == 0:
        return []

    if use_vllm_native:  # pragma: no cover - live vLLM verification path
        from vllm.core.block import prefix_caching_block as pcb  # type: ignore[import-not-found]

        fn = getattr(pcb.PrefixCachingBlock, "hash_block_tokens", None) or getattr(pcb, "hash_block_tokens", None)
        if fn is None:
            raise RuntimeError("Could not locate hash_block_tokens in vllm.core.block.prefix_caching_block")
        params = list(inspect.signature(fn).parameters.keys())
        hashes: list[int] = []
        prev: int | None = None
        for i in range(n_full):
            chunk = tuple(int(t) for t in token_ids[i * block_size : (i + 1) * block_size])
            is_first = i == 0
            if len(params) >= 4:
                h = fn(is_first, prev, chunk, extra_keys)
            elif len(params) == 3:
                h = fn(is_first, prev, chunk)
            else:
                h = fn(prev, chunk)
            hashes.append(int(h))
            prev = int(h)
        return hashes

    hashes = []
    prev_hash: int | None = None
    for i in range(n_full):
        chunk = tuple(int(t) for t in token_ids[i * block_size : (i + 1) * block_size])
        is_first = i == 0
        if extra_keys is None:
            h = hash((is_first, prev_hash, *chunk))
        else:
            h = hash((is_first, prev_hash, *chunk, extra_keys))
        hashes.append(int(h))
        prev_hash = int(h)
    return hashes


def locate_gpu_prefix_allocator(engine: Any) -> tuple[Any, str]:
    """Locate the live GPU PrefixCachingBlockAllocator inside a vLLM 0.6.3.post1 engine."""
    inner = getattr(engine, "engine", engine)
    sched = inner.scheduler[0] if isinstance(inner.scheduler, list) else inner.scheduler
    bm = sched.block_manager
    ba = getattr(bm, "block_allocator", None)
    if ba is None:
        raise RuntimeError(f"Unsupported block_manager layout: {type(bm).__name__}")

    allocs = getattr(ba, "_allocators", None)
    if isinstance(allocs, dict):
        try:
            from vllm.utils import Device  # type: ignore[import-not-found]

            if Device.GPU in allocs and hasattr(allocs[Device.GPU], "evictor"):
                alloc = allocs[Device.GPU]
                return alloc, f"{type(bm).__name__}.{type(ba).__name__}._allocators[Device.GPU]({type(alloc).__name__})"
        except Exception:
            pass
        for dev, alloc in allocs.items():
            if "GPU" in str(dev).upper() and hasattr(alloc, "evictor"):
                return alloc, f"{type(bm).__name__}.{type(ba).__name__}._allocators[{dev}]({type(alloc).__name__})"
    if hasattr(ba, "evictor"):
        return ba, f"{type(bm).__name__}.{type(ba).__name__}"
    raise RuntimeError(f"Could not locate GPU PrefixCachingBlockAllocator on {type(ba).__name__}")


def patch_vllm_make_evictor(
    *,
    mode: str,
    max_protected_blocks: int = 1280,
) -> tuple[list[InstrumentedEvictorWrapper], Callable[[], None]]:  # pragma: no cover - live vLLM hook
    """Monkeypatch ``vllm.core.block.prefix_caching_block.make_evictor`` BEFORE engine boot.

    Ensures every block allocated from engine start lives in the instrumented evictor
    (``stock_lru`` wrapping stock ``LRUEvictor``, or ``phaseguard`` wrapping ``PhaseGuardEvictor``),
    eliminating any post-boot swap or split-brain risk.
    """
    from vllm.core import evictor_v2  # type: ignore[import-not-found]
    from vllm.core.block import prefix_caching_block as pcb  # type: ignore[import-not-found]

    orig_pcb_make = pcb.make_evictor
    orig_ev2_make = getattr(evictor_v2, "make_evictor", None)
    created: list[InstrumentedEvictorWrapper] = []

    def _patched_make_evictor(eviction_policy: Any) -> InstrumentedEvictorWrapper:
        if mode == "phaseguard":
            inner = PhaseGuardEvictor(max_protected_blocks=max_protected_blocks)
        elif mode == "stock_lru":
            inner = orig_pcb_make(eviction_policy)
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")
        wrapped = InstrumentedEvictorWrapper(inner, mode_label=mode)
        created.append(wrapped)
        return wrapped

    pcb.make_evictor = _patched_make_evictor
    if orig_ev2_make is not None:
        evictor_v2.make_evictor = _patched_make_evictor

    def _restore() -> None:
        pcb.make_evictor = orig_pcb_make
        if orig_ev2_make is not None:
            evictor_v2.make_evictor = orig_ev2_make

    return created, _restore
