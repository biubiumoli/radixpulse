"""SGLang Topic 3.2 `agentic-trace` Adapter (Native JSON + JSONL + AgentX Weka) & Closed-Loop Replayer.

Aligned directly with upstream SGLang `bench_serving`
(`sgl-project/sglang/python/sglang/benchmark/datasets/agentic_trace.py`),
SGLang `srt/mem_cache/` (`cached_tokens` / `sglang:cache_hit_rate`), and HiSim pure-CPU parity:
  1. Native upstream SGLang `AgenticTraceDataset` `.json` export & import:
     `{"metadata": {...}, "conversations": [[{"messages": [...], "prompt_tokens": N, ...}, ...]]}`
     where each turn's `messages` contains ONLY the new non-assistant message deltas for that turn,
     alongside backwards-compatible session-per-line `.jsonl` and raw AgentX Weka ingestion with
     deterministic synthesis of missing `session_id`, `arrival_ts`, and `tool_wait_ms`.
  2. Honest Phase 1 deterministic token-content scaling & message-to-block chunking:
     exported payloads carry word/token-scaled text (`tokenize_text_deterministic` /
     `messages_to_page_block_ids`) aligned to 16-token page boundaries when explicit `block_ids`
     are absent. Phase 1 pure-CPU replay validates deterministic block-prefix traces and
     schema-exact SGLang `agentic-trace` JSON payloads; real model `tokenizer.encode()` and live
     SGLang server `sglang:cache_hit_rate` calibration execute in Phase 2 against live servers.
  3. Strict chronological cross-session `ClosedLoopReplayer`:
     uses a min-heap discrete-event scheduler (`TURN_START`, `LLM_STEP_END`, `TOOL_CALL_EMIT`,
     `TOOL_RETURN`, `SESSION_END`) across ALL concurrent sessions in strictly non-decreasing
     `(event_ts_ms, event_priority, tie_seq)` order so future completion hooks NEVER leak into
     earlier concurrent requests. Separates `simulated_ts_ms` from optional real-time pacing
     (`pace_tool_waits=True`, `time_scale`).
  4. Built-in pure-CPU `OfflineSimulatorBackend` (`lru`/`slru`/`tlru`/`priority`/`PhaseGuard-KV`
     with per-step invariant verification), streaming SSE `OpenAICompatibleSGLangBackend` (genuine
     first-token-chunk TTFT and fail-closed `cached_tokens` validation), and exact `Decimal`
     official Topic 3.2 `reconcile_hit_rates()` grading (`EXCELLENT <= 1.0 pp`, `PASS <= 2.0 pp`
     & `max <= 5.0 pp`, requiring complete unique 4-policy x >=2-capacity matrix coverage).
"""

from __future__ import annotations

from decimal import Decimal
import hashlib
import heapq
import json
import math
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .policies import SGLANG_T32_POLICIES
from .schema import (
    HardwareConfig,
    TraceEvent,
    validate_float,
    validate_int,
    validate_trace_events,
)
from .simulator import KVCacheSimulator, percentile

DEFAULT_PAGE_SIZE = 16
OFFICIAL_T32_POLICIES: frozenset[str] = frozenset({"lru", "slru", "tlru", "priority"})
_TOKEN_SPLIT_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class AgenticTurn:
    """Single turn inside a SGLang `agentic-trace` / AgentX Weka session."""

    turn_id: int
    prompt_tokens: int
    output_tokens: int
    tool_wait_ms: float = 0.0
    user_message: str = ""
    recorded_assistant_reply: str = ""
    block_ids: tuple[str, ...] = ()
    output_block_ids: tuple[str, ...] = ()
    phase: str = "REASONING_STEP"
    priority: int = 0
    turn_messages: tuple[dict[str, str], ...] = ()

    def non_assistant_messages(self, *, system_prompt: str = "") -> list[dict[str, str]]:
        """Return ONLY non-assistant message deltas for this turn (upstream AgenticTraceDataset schema)."""
        if self.turn_messages:
            msgs = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in self.turn_messages
                if str(m.get("role", "user")).lower() != "assistant"
            ]
            if msgs:
                return msgs
        out: list[dict[str, str]] = []
        if self.turn_id == 0 and system_prompt:
            out.append({"role": "system", "content": system_prompt})
        content = self.user_message if self.user_message else f"turn_{self.turn_id}"
        out.append({"role": "user", "content": content})
        return out

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "turn_id": self.turn_id,
            "input_length": self.prompt_tokens,
            "output_length": self.output_tokens,
            "tool_wait_ms": round(self.tool_wait_ms, 3),
            "user_message": self.user_message,
            "assistant_reply": self.recorded_assistant_reply,
            "phase": self.phase,
        }
        if self.block_ids:
            payload["block_ids"] = list(self.block_ids)
        if self.output_block_ids:
            payload["output_block_ids"] = list(self.output_block_ids)
        if self.priority != 0:
            payload["priority"] = self.priority
        return payload

    def to_native_turn_dict(
        self,
        *,
        session: "AgenticSessionTrace",
        is_first_turn: bool,
        include_block_ids: bool = True,
    ) -> dict[str, Any]:
        """Serialize as an upstream SGLang `AgenticTraceDataset` turn object."""
        payload: dict[str, Any] = {
            "messages": self.non_assistant_messages(system_prompt=session.system_prompt if is_first_turn else ""),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "tool_wait_ms": round(self.tool_wait_ms, 3),
            "recorded_assistant": self.recorded_assistant_reply,
            "phase": self.phase,
            "priority": self.priority,
        }
        if is_first_turn:
            payload["session_id"] = session.session_id
            payload["arrival_ts"] = round(session.arrival_ts_s, 6)
            payload["arrival_ts_ms"] = round(session.arrival_ts_ms, 3)
            payload["regime"] = session.regime
            payload["source_dataset"] = session.source_dataset
        if include_block_ids and self.block_ids:
            payload["block_ids"] = list(self.block_ids)
        if include_block_ids and self.output_block_ids:
            payload["output_block_ids"] = list(self.output_block_ids)
        return payload


@dataclass(frozen=True)
class AgenticSessionTrace:
    """SGLang `bench_serving` `agentic-trace` compatible multi-turn session record."""

    session_id: str
    arrival_ts_ms: float
    turns: tuple[AgenticTurn, ...]
    system_prompt: str = ""
    regime: str = "sglang_agentic_trace"
    priority: int = 0
    source_dataset: str = "radixpulse"

    @property
    def arrival_ts_s(self) -> float:
        return self.arrival_ts_ms / 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sglang_agentic_trace_v1",
            "session_id": self.session_id,
            "arrival_ts": round(self.arrival_ts_s, 6),
            "arrival_ts_ms": round(self.arrival_ts_ms, 3),
            "system_prompt": self.system_prompt,
            "regime": self.regime,
            "priority": self.priority,
            "source_dataset": self.source_dataset,
            "turns": [t.to_dict() for t in self.turns],
        }

    def to_native_conversation(self, *, include_block_ids: bool = True) -> list[dict[str, Any]]:
        """Serialize this session as a native upstream SGLang `AgenticTraceDataset` conversation list."""
        return [
            t.to_native_turn_dict(session=self, is_first_turn=(idx == 0), include_block_ids=include_block_ids)
            for idx, t in enumerate(self.turns)
        ]


@dataclass(frozen=True)
class SGLangTraceMetadata:
    """Explicit ingestion statistics for SGLang `agentic-trace` (JSON / JSONL) & AgentX Weka."""

    num_sessions: int
    num_turns: int
    total_prompt_tokens: int
    total_output_tokens: int
    synthesized_arrival_sessions: int
    synthesized_tool_intervals: int
    synthesized_session_ids: int
    input_format: str = "sglang_agentic_trace_jsonl"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_format": self.input_format,
            "num_sessions": self.num_sessions,
            "num_turns": self.num_turns,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "synthesized_arrival_sessions": self.synthesized_arrival_sessions,
            "synthesized_tool_intervals": self.synthesized_tool_intervals,
            "synthesized_session_ids": self.synthesized_session_ids,
        }


def tokenize_text_deterministic(text: str) -> list[str]:
    """Deterministic whitespace tokenizer for Phase 1 CPU message-to-page chunking.

    Note: Phase 1 uses this deterministic whitespace/word tokenizer when explicit `block_ids`
    are omitted; Phase 2 live-server calibration aligns with the model's exact `tokenizer.encode()`.
    """
    if not text:
        return []
    return _TOKEN_SPLIT_RE.findall(text)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(tokenize_text_deterministic(text)))


def _render_blocks_to_token_words(
    block_ids: Sequence[str],
    target_tokens: int,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    word_cache: dict[tuple[str, int], str] | None = None,
) -> str:
    """Render block IDs into deterministic word/token-scaled text preserving shared-prefix identity.

    Every identical `block_id` emits the exact same `page_size` deterministic 4-char tokens so
    shared system prefixes and multi-turn histories yield identical token strings and identical
    page hashes under `messages_to_page_block_ids()`.
    """
    if target_tokens <= 0:
        return ""
    cache = word_cache if word_cache is not None else {}
    parts: list[str] = []
    remaining = target_tokens
    for bid in block_ids:
        if remaining <= 0:
            break
        take = min(page_size, remaining)
        ckey = (bid, take)
        chunk_txt = cache.get(ckey)
        if chunk_txt is None:
            # Generate 4-char deterministic hex/alnum words from sha256(bid)
            digest_bytes = hashlib.sha256(f"rp_blk|{bid}".encode("utf-8")).digest()
            # Expand deterministically if page_size > 16
            if take * 2 > len(digest_bytes):
                extra = hashlib.sha256(f"rp_blk2|{bid}".encode("utf-8")).digest()
                digest_bytes = (digest_bytes + extra) * ((take * 2 // 64) + 1)
            words = [
                f"k{digest_bytes[i * 2]:02x}{digest_bytes[i * 2 + 1] & 0x0F:x}"
                for i in range(take)
            ]
            chunk_txt = " ".join(words)
            cache[ckey] = chunk_txt
        parts.append(chunk_txt)
        remaining -= take

    if remaining > 0:
        salt = block_ids[-1] if block_ids else "pad"
        ckey = (f"__pad__{salt}", remaining)
        pad_txt = cache.get(ckey)
        if pad_txt is None:
            h = hashlib.sha256(f"rp_pad|{salt}".encode("utf-8")).hexdigest()[:3]
            pad_txt = " ".join(f"p{h}{i & 0xF:x}" for i in range(remaining))
            cache[ckey] = pad_txt
        parts.append(pad_txt)

    return " ".join(parts)


def messages_to_page_block_ids(
    messages: Sequence[Mapping[str, str]],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    target_tokens: int | None = None,
    session_salt: str = "sess",
) -> list[str]:
    """Deterministically tokenize cumulative chat messages and chunk into page-aligned block IDs.

    Chunks each message into `page_size`-token pages (aligning message/role boundaries so even
    short shared system prompts map to identical leading `tokp_*` page block IDs across sessions).
    """
    validate_int("page_size", page_size, min_value=1)
    blocks: list[str] = []
    total_tokens = 0
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower() or "user"
        content = str(msg.get("content", ""))
        toks = tokenize_text_deterministic(content)
        total_tokens += len(toks)
        if not toks:
            continue
        for start in range(0, len(toks), page_size):
            chunk = toks[start : start + page_size]
            payload = f"{role}|{' '.join(chunk)}"
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
            blocks.append(f"tokp_{digest}")

    if not blocks:
        blocks.append(f"tokp_empty_{hashlib.sha256(session_salt.encode('utf-8')).hexdigest()[:12]}")

    if target_tokens is not None:
        validate_int("target_tokens", target_tokens, min_value=1)
        target_blocks = max(1, math.ceil(target_tokens / page_size))
        if len(blocks) > target_blocks:
            return blocks[:target_blocks]
        if len(blocks) < target_blocks:
            last_digest = blocks[-1]
            for k in range(target_blocks - len(blocks)):
                pad_h = hashlib.sha256(f"{last_digest}|{session_salt}|{k}".encode("utf-8")).hexdigest()[:16]
                blocks.append(f"tokp_pad_{pad_h}")
    return blocks


def _trace_events_to_agentic_sessions(
    events: Sequence[TraceEvent],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    source_dataset: str = "radixpulse_v4.2",
) -> list[AgenticSessionTrace]:
    """Convert RadixPulse `TraceEvent`s into token-scaled `AgenticSessionTrace` records."""
    validated = validate_trace_events(events)
    validate_int("page_size", page_size, min_value=1)

    sessions_steps: dict[str, list[TraceEvent]] = {}
    tool_emits: dict[str, list[TraceEvent]] = {}
    for evt in validated:
        if evt.event_type == "LLM_STEP":
            sessions_steps.setdefault(evt.session_id, []).append(evt)
        elif evt.event_type == "TOOL_CALL_EMIT":
            tool_emits.setdefault(evt.session_id, []).append(evt)

    ordered_sids = sorted(sessions_steps.keys(), key=lambda sid: (sessions_steps[sid][0].timestamp_ms, sid))

    # Detect shared leading Turn-0 blocks across sessions so shared system prompts map cleanly to role="system"
    pos_block_session_counts: dict[tuple[int, str], int] = {}
    for sid in ordered_sids:
        st0 = sessions_steps[sid][0]
        for b_idx, bid in enumerate(st0.block_ids):
            key = (b_idx, bid)
            pos_block_session_counts[key] = pos_block_session_counts.get(key, 0) + 1

    word_cache: dict[tuple[str, int], str] = {}
    sessions: list[AgenticSessionTrace] = []

    for sid in ordered_sids:
        steps = sessions_steps[sid]
        emits = tool_emits.get(sid, [])
        arrival_ms = steps[0].timestamp_ms

        st0 = steps[0]
        # Leading contiguous blocks shared by >=2 sessions (keeping at least 1 block for user message)
        sys_block_count = 0
        max_sys = max(0, len(st0.block_ids) - 1)
        while sys_block_count < max_sys and pos_block_session_counts.get((sys_block_count, st0.block_ids[sys_block_count]), 0) >= 2:
            sys_block_count += 1

        sys_blocks = st0.block_ids[:sys_block_count]
        sys_tokens = min(max(0, st0.prompt_tokens - 1), sys_block_count * page_size) if sys_block_count > 0 else 0
        sys_prompt = _render_blocks_to_token_words(
            sys_blocks, sys_tokens, page_size=page_size, word_cache=word_cache
        )

        turns: list[AgenticTurn] = []
        prev_cum_blocks: list[str] = []
        prev_cum_tokens = 0

        for idx, st in enumerate(steps):
            tool_wait = 0.0
            if idx < len(steps) - 1:
                next_ts = steps[idx + 1].timestamp_ms
                between_emits = [e for e in emits if st.timestamp_ms <= e.timestamp_ms <= next_ts]
                if between_emits:
                    tool_wait = max(0.0, next_ts - between_emits[-1].timestamp_ms)
                else:
                    tool_wait = max(0.0, next_ts - st.timestamp_ms)

            if idx == 0:
                user_blocks = st.block_ids[sys_block_count:]
                user_tokens = max(1, st.prompt_tokens - sys_tokens)
                user_msg = _render_blocks_to_token_words(
                    user_blocks, user_tokens, page_size=page_size, word_cache=word_cache
                )
                t_msgs: list[dict[str, str]] = []
                if sys_prompt:
                    t_msgs.append({"role": "system", "content": sys_prompt})
                t_msgs.append({"role": "user", "content": user_msg})
            else:
                lcp = 0
                limit = min(len(prev_cum_blocks), len(st.block_ids))
                while lcp < limit and prev_cum_blocks[lcp] == st.block_ids[lcp]:
                    lcp += 1
                delta_blocks = st.block_ids[lcp:] if lcp < len(st.block_ids) else st.block_ids[-1:]
                delta_tokens = max(1, st.prompt_tokens - prev_cum_tokens)
                user_msg = _render_blocks_to_token_words(
                    delta_blocks, delta_tokens, page_size=page_size, word_cache=word_cache
                )
                t_msgs = [{"role": "user", "content": user_msg}]

            asst_msg = _render_blocks_to_token_words(
                st.output_block_ids, st.output_tokens, page_size=page_size, word_cache=word_cache
            )
            turns.append(
                AgenticTurn(
                    turn_id=idx,
                    prompt_tokens=st.prompt_tokens,
                    output_tokens=st.output_tokens,
                    tool_wait_ms=round(tool_wait, 3),
                    user_message=user_msg,
                    recorded_assistant_reply=asst_msg,
                    block_ids=tuple(st.block_ids),
                    output_block_ids=tuple(st.output_block_ids),
                    phase=st.phase,
                    priority=st.priority,
                    turn_messages=tuple(t_msgs),
                )
            )
            prev_cum_blocks = list(st.block_ids) + list(st.output_block_ids)
            prev_cum_tokens = st.prompt_tokens + st.output_tokens

        sessions.append(
            AgenticSessionTrace(
                session_id=sid,
                arrival_ts_ms=arrival_ms,
                turns=tuple(turns),
                system_prompt=sys_prompt,
                regime=steps[0].regime,
                priority=max((t.priority for t in turns), default=0),
                source_dataset=source_dataset,
            )
        )

    return sessions


def export_sglang_agentic_trace_json(
    events: Sequence[TraceEvent],
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    source_dataset: str = "radixpulse_v4.2",
    include_block_ids: bool = True,
) -> Path:
    """Export RadixPulse TraceEvents to native upstream SGLang `AgenticTraceDataset` JSON (`.json`).

    Schema matches `sgl-project/sglang/python/sglang/benchmark/datasets/agentic_trace.py`:
      `{"metadata": {...}, "conversations": [[turn_dict, ...], ...]}`
    where each `turn_dict["messages"]` holds ONLY new non-assistant message deltas for that turn,
    `conversation[0]["prompt_tokens"]` is positive, and optional side-fields (`recorded_assistant`,
    `tool_wait_ms`, `arrival_ts`, `session_id`, `block_ids`) are cleanly ignored by upstream SGLang.
    """
    sessions = _trace_events_to_agentic_sessions(events, page_size=page_size, source_dataset=source_dataset)
    conversations = [s.to_native_conversation(include_block_ids=include_block_ids) for s in sessions]
    total_turns = sum(len(s.turns) for s in sessions)
    total_prompt = sum(t.prompt_tokens for s in sessions for t in s.turns)
    total_output = sum(t.output_tokens for s in sessions for t in s.turns)

    payload = {
        "metadata": {
            "schema": "sglang_agentic_trace_native_v1",
            "upstream_compat": "sgl-project/sglang/python/sglang/benchmark/datasets/agentic_trace.py",
            "source_dataset": source_dataset,
            "page_size": page_size,
            "num_conversations": len(conversations),
            "num_turns": total_turns,
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_output,
            "token_parity_mode": "phase1_deterministic_word_page_chunker",
            "phase2_calibration_note": (
                "Phase 1 offline CPU simulator replays deterministic block-prefix traces and "
                "schema-exact SGLang agentic-trace JSON payloads; live SGLang server "
                "tokenizer.encode() and sglang:cache_hit_rate calibration runs in Phase 2."
            ),
        },
        "conversations": conversations,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def export_sglang_agentic_trace_jsonl(
    events: Sequence[TraceEvent],
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    source_dataset: str = "radixpulse_v4.2",
) -> Path:
    """Export RadixPulse TraceEvents to backwards-compatible session-per-line JSONL."""
    sessions = _trace_events_to_agentic_sessions(events, page_size=page_size, source_dataset=source_dataset)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in sessions:
            fh.write(json.dumps(rec.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n")
    return out_path


def _parse_native_sglang_json_object(
    obj: Mapping[str, Any],
    *,
    page_size: int,
    fill_missing_timing: bool,
    rng: random.Random,
    default_arrival_rate_rps: float,
    default_tool_wait_range_ms: tuple[float, float],
) -> tuple[list[AgenticSessionTrace], SGLangTraceMetadata]:
    """Parse native upstream SGLang `AgenticTraceDataset` JSON (`{"metadata": ..., "conversations": [[turn, ...]]}`)."""
    convs = obj.get("conversations")
    if not isinstance(convs, list):
        raise ValueError("Native SGLang agentic-trace JSON must contain a 'conversations' list")
    top_meta = obj.get("metadata") if isinstance(obj.get("metadata"), Mapping) else {}
    default_source = str(top_meta.get("source_dataset") or "sglang_agentic_trace_native")

    sessions: list[AgenticSessionTrace] = []
    syn_arr = 0
    syn_tool = 0
    syn_sid = 0
    total_in = 0
    total_out = 0
    total_turns = 0
    cur_arrival_ms = 0.0

    for c_idx, conv in enumerate(convs):
        if not isinstance(conv, list):
            raise ValueError(f"conversations[{c_idx}] must be a list of turn objects")
        if not conv:
            continue
        first_turn = conv[0]
        if not isinstance(first_turn, dict):
            raise ValueError(f"conversations[{c_idx}][0] must be a JSON object")

        raw_sid = first_turn.get("session_id") or first_turn.get("conversation_id")
        if raw_sid is None or not str(raw_sid).strip():
            sid = f"sglang_conv_{c_idx + 1:05d}"
            syn_sid += 1
        else:
            sid = str(raw_sid).strip()

        if first_turn.get("arrival_ts_ms") is not None:
            arr_ms = validate_float("arrival_ts_ms", first_turn["arrival_ts_ms"], min_value=0.0)
        elif first_turn.get("arrival_ts") is not None:
            arr_ms = validate_float("arrival_ts", first_turn["arrival_ts"], min_value=0.0) * 1000.0
        elif fill_missing_timing:
            inter_ms = rng.expovariate(default_arrival_rate_rps) * 1000.0
            cur_arrival_ms += inter_ms
            arr_ms = round(cur_arrival_ms, 3)
            syn_arr += 1
        else:
            raise ValueError(f"Conversation {c_idx} ({sid}) missing arrival_ts / arrival_ts_ms")

        regime = str(first_turn.get("regime") or "sglang_agentic_trace")
        source_ds = str(first_turn.get("source_dataset") or default_source)
        sys_prompt = ""
        history_msgs: list[dict[str, str]] = []
        parsed_turns: list[AgenticTurn] = []

        for t_idx, td in enumerate(conv):
            if not isinstance(td, dict):
                raise ValueError(f"conversations[{c_idx}][{t_idx}] must be a JSON object")
            raw_msgs = td.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                continue

            turn_delta_msgs: list[dict[str, str]] = []
            user_parts: list[str] = []
            for m in raw_msgs:
                if not isinstance(m, dict):
                    raise ValueError(f"conversations[{c_idx}][{t_idx}] message must be a JSON object")
                role = str(m.get("role") or m.get("from") or "user").strip().lower()
                content = str(m.get("content") or m.get("value") or "")
                if role == "assistant":
                    raise ValueError(
                        f"Native SGLang turn conversations[{c_idx}][{t_idx}]['messages'] must contain "
                        "only non-assistant message deltas (store assistant replies in 'recorded_assistant')"
                    )
                if t_idx == 0 and role == "system" and not sys_prompt:
                    sys_prompt = content
                else:
                    user_parts.append(content)
                mdict = {"role": role, "content": content}
                turn_delta_msgs.append(mdict)
                history_msgs.append(mdict)

            user_msg = "\n".join(user_parts)
            asst_msg = str(
                td.get("recorded_assistant")
                or td.get("assistant_reply")
                or td.get("recorded_assistant_reply")
                or ""
            )

            raw_in = td.get("prompt_tokens", td.get("input_length"))
            if raw_in is not None:
                ptok = validate_int("prompt_tokens", int(raw_in), min_value=1)
            else:
                ptok = max(page_size, sum(_estimate_tokens(hm["content"]) for hm in history_msgs))

            raw_out = td.get("output_tokens", td.get("output_length"))
            if raw_out is not None:
                otok = validate_int("output_tokens", int(raw_out), min_value=0)
            else:
                otok = max(16, _estimate_tokens(asst_msg)) if asst_msg else 32

            raw_tw = td.get("tool_wait_ms", td.get("tool_interval_ms"))
            if raw_tw is not None:
                tw_ms = validate_float("tool_wait_ms", raw_tw, min_value=0.0)
            elif t_idx < len(conv) - 1 and fill_missing_timing:
                tw_ms = round(rng.uniform(*default_tool_wait_range_ms), 2)
                syn_tool += 1
            else:
                tw_ms = 0.0

            raw_blks = td.get("block_ids") or td.get("hash_ids")
            if isinstance(raw_blks, list) and raw_blks:
                blks = tuple(str(b) for b in raw_blks)
            else:
                blks = tuple(
                    messages_to_page_block_ids(
                        history_msgs, page_size=page_size, target_tokens=ptok, session_salt=sid
                    )
                )

            raw_out_blks = td.get("output_block_ids")
            if isinstance(raw_out_blks, list) and raw_out_blks:
                out_blks = tuple(str(b) for b in raw_out_blks)
            else:
                n_out_b = max(1, math.ceil(otok / page_size)) if otok > 0 else 0
                out_blks = tuple(f"{sid}_t{t_idx}_out_{i:03d}" for i in range(n_out_b))

            phase = str(td.get("phase") or ("INIT_SYSTEM" if t_idx == 0 else "TOOL_WAIT_RESUME"))
            raw_prio = td.get("priority", 0)
            t_prio = int(raw_prio) if not isinstance(raw_prio, bool) else 0

            parsed_turns.append(
                AgenticTurn(
                    turn_id=t_idx,
                    prompt_tokens=ptok,
                    output_tokens=otok,
                    tool_wait_ms=tw_ms,
                    user_message=user_msg,
                    recorded_assistant_reply=asst_msg,
                    block_ids=blks,
                    output_block_ids=out_blks,
                    phase=phase,
                    priority=t_prio,
                    turn_messages=tuple(turn_delta_msgs),
                )
            )
            if asst_msg:
                history_msgs.append({"role": "assistant", "content": asst_msg})

        if not parsed_turns:
            continue
        for pt in parsed_turns:
            total_in += pt.prompt_tokens
            total_out += pt.output_tokens
            total_turns += 1

        sessions.append(
            AgenticSessionTrace(
                session_id=sid,
                arrival_ts_ms=arr_ms,
                turns=tuple(parsed_turns),
                system_prompt=sys_prompt,
                regime=regime,
                priority=max((t.priority for t in parsed_turns), default=0),
                source_dataset=source_ds,
            )
        )

    sessions.sort(key=lambda s: (s.arrival_ts_ms, s.session_id))
    meta = SGLangTraceMetadata(
        num_sessions=len(sessions),
        num_turns=total_turns,
        total_prompt_tokens=total_in,
        total_output_tokens=total_out,
        synthesized_arrival_sessions=syn_arr,
        synthesized_tool_intervals=syn_tool,
        synthesized_session_ids=syn_sid,
        input_format="sglang_agentic_trace_native_json",
    )
    return sessions, meta


def load_sglang_agentic_trace_with_metadata(
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    fill_missing_timing: bool = True,
    seed: int = 2027,
    default_arrival_rate_rps: float = 2.0,
    default_tool_wait_range_ms: tuple[float, float] = (600.0, 2800.0),
) -> tuple[list[AgenticSessionTrace], SGLangTraceMetadata]:
    """Load native upstream SGLang `agentic-trace` `.json`, session `.jsonl`, OR AgentX Weka logs.

    Automatically detects and supports:
      1. Native upstream SGLang `AgenticTraceDataset` `.json`
         (`{"metadata": ..., "conversations": [[turn_dict, ...], ...]}`)
      2. Backwards-compatible session-per-line `.jsonl` (`session_id`, `arrival_ts`, `turns`)
      3. Raw AgentX Weka conversation JSONL (`conversations`/`messages` list of role/content dicts)
         by deterministically completing missing `session_id`, `arrival_ts`, and `tool_wait_ms`.
    """
    validate_int("page_size", page_size, min_value=1)
    validate_float("default_arrival_rate_rps", default_arrival_rate_rps, strict_positive=True)
    rng = random.Random(seed)
    in_path = Path(path)

    raw_text = in_path.read_text(encoding="utf-8")
    stripped_whole = raw_text.strip()
    if not stripped_whole:
        return [], SGLangTraceMetadata(0, 0, 0, 0, 0, 0, 0, input_format="empty")

    # Detect single top-level native upstream SGLang JSON object:
    # {"metadata": ..., "conversations": [[turn_dict, ...], ...]}
    try:
        whole_obj = json.loads(stripped_whole)
    except json.JSONDecodeError:
        whole_obj = None

    if isinstance(whole_obj, dict) and isinstance(whole_obj.get("conversations"), list):
        convs = whole_obj["conversations"]
        is_native_nested = (
            (len(convs) == 0 and in_path.suffix.lower() == ".json")
            or (len(convs) > 0 and isinstance(convs[0], list))
        )
        if is_native_nested:
            return _parse_native_sglang_json_object(
                whole_obj,
                page_size=page_size,
                fill_missing_timing=fill_missing_timing,
                rng=rng,
                default_arrival_rate_rps=default_arrival_rate_rps,
                default_tool_wait_range_ms=default_tool_wait_range_ms,
            )

    # Otherwise parse line-delimited JSONL (native `turns` OR AgentX Weka `conversations`/`messages`)
    sessions: list[AgenticSessionTrace] = []
    syn_arr = 0
    syn_tool = 0
    syn_sid = 0
    total_in = 0
    total_out = 0
    total_turns = 0
    cur_arrival_ms = 0.0

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {in_path.name}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Record on line {line_no} must be a JSON object")

        raw_sid = obj.get("session_id") or obj.get("conversation_id") or obj.get("id")
        if raw_sid is None or not str(raw_sid).strip():
            sid = f"weka_sess_{line_no:05d}"
            syn_sid += 1
        else:
            sid = str(raw_sid).strip()

        if "arrival_ts_ms" in obj and obj["arrival_ts_ms"] is not None:
            arr_ms = validate_float("arrival_ts_ms", obj["arrival_ts_ms"], min_value=0.0)
        elif "arrival_ts" in obj and obj["arrival_ts"] is not None:
            arr_s = validate_float("arrival_ts", obj["arrival_ts"], min_value=0.0)
            arr_ms = arr_s * 1000.0
        elif "timestamp_ms" in obj and obj["timestamp_ms"] is not None:
            arr_ms = validate_float("timestamp_ms", obj["timestamp_ms"], min_value=0.0)
        elif fill_missing_timing:
            inter_ms = rng.expovariate(default_arrival_rate_rps) * 1000.0
            cur_arrival_ms += inter_ms
            arr_ms = round(cur_arrival_ms, 3)
            syn_arr += 1
        else:
            raise ValueError(f"Record on line {line_no} ({sid}) missing arrival_ts / arrival_ts_ms")

        sys_prompt = str(obj.get("system_prompt") or "")
        regime = str(obj.get("regime") or "sglang_agentic_trace")
        sess_prio = int(obj.get("priority", 0)) if not isinstance(obj.get("priority", 0), bool) else 0
        source_ds = str(
            obj.get("source_dataset")
            or ("agentx_weka" if "conversations" in obj or "messages" in obj else "sglang_agentic_trace")
        )

        parsed_turns: list[AgenticTurn] = []
        if isinstance(obj.get("turns"), list) and obj["turns"]:
            raw_turns = obj["turns"]
            history_msgs: list[dict[str, str]] = []
            if sys_prompt:
                history_msgs.append({"role": "system", "content": sys_prompt})
            for t_idx, td in enumerate(raw_turns):
                if not isinstance(td, dict):
                    raise ValueError(f"Turn {t_idx} of {sid} must be a JSON object")
                user_msg = str(td.get("user_message") or td.get("prompt") or td.get("user") or "")
                asst_msg = str(
                    td.get("assistant_reply")
                    or td.get("recorded_assistant_reply")
                    or td.get("recorded_assistant")
                    or td.get("assistant")
                    or ""
                )
                t_msgs: list[dict[str, str]] = []
                if t_idx == 0 and sys_prompt:
                    t_msgs.append({"role": "system", "content": sys_prompt})
                if user_msg:
                    t_msgs.append({"role": "user", "content": user_msg})
                    history_msgs.append({"role": "user", "content": user_msg})

                raw_in = td.get("input_length", td.get("prompt_tokens"))
                ptok = (
                    validate_int("input_length", int(raw_in), min_value=1)
                    if raw_in is not None
                    else max(page_size, sum(_estimate_tokens(m["content"]) for m in history_msgs))
                )
                raw_out = td.get("output_length", td.get("output_tokens"))
                otok = (
                    validate_int("output_length", int(raw_out), min_value=0)
                    if raw_out is not None
                    else max(16, _estimate_tokens(asst_msg))
                )

                raw_tw = td.get("tool_wait_ms", td.get("tool_interval_ms"))
                if raw_tw is not None:
                    tw_ms = validate_float("tool_wait_ms", raw_tw, min_value=0.0)
                elif t_idx < len(raw_turns) - 1 and fill_missing_timing:
                    tw_ms = round(rng.uniform(*default_tool_wait_range_ms), 2)
                    syn_tool += 1
                else:
                    tw_ms = 0.0

                raw_blks = td.get("block_ids") or td.get("hash_ids")
                if isinstance(raw_blks, list) and raw_blks:
                    blks = tuple(str(b) for b in raw_blks)
                else:
                    blks = tuple(
                        messages_to_page_block_ids(
                            history_msgs, page_size=page_size, target_tokens=ptok, session_salt=sid
                        )
                    )

                raw_out_blks = td.get("output_block_ids")
                if isinstance(raw_out_blks, list) and raw_out_blks:
                    out_blks = tuple(str(b) for b in raw_out_blks)
                else:
                    n_out_b = max(1, math.ceil(otok / page_size)) if otok > 0 else 0
                    out_blks = tuple(f"{sid}_t{t_idx}_out_{i:03d}" for i in range(n_out_b))

                phase = str(td.get("phase") or ("INIT_SYSTEM" if t_idx == 0 else "TOOL_WAIT_RESUME"))
                t_prio = int(td.get("priority", sess_prio)) if not isinstance(td.get("priority", sess_prio), bool) else sess_prio
                parsed_turns.append(
                    AgenticTurn(
                        turn_id=int(td.get("turn_id", t_idx)),
                        prompt_tokens=ptok,
                        output_tokens=otok,
                        tool_wait_ms=tw_ms,
                        user_message=user_msg,
                        recorded_assistant_reply=asst_msg,
                        block_ids=blks,
                        output_block_ids=out_blks,
                        phase=phase,
                        priority=t_prio,
                        turn_messages=tuple(t_msgs),
                    )
                )
                if asst_msg:
                    history_msgs.append({"role": "assistant", "content": asst_msg})
        elif isinstance(obj.get("conversations") or obj.get("messages"), list):
            msgs = obj.get("conversations") or obj.get("messages")
            history_msgs = []
            turn_idx = 0
            i = 0
            while i < len(msgs):
                m = msgs[i]
                role = str(m.get("role") or m.get("from") or "user").lower()
                content = str(m.get("content") or m.get("value") or "")
                if role == "system":
                    sys_prompt = content
                    history_msgs.append({"role": "system", "content": content})
                    i += 1
                    continue
                if role in ("user", "human", "tool", "observation"):
                    t_msgs = []
                    if turn_idx == 0 and sys_prompt:
                        t_msgs.append({"role": "system", "content": sys_prompt})
                    t_msgs.append({"role": role, "content": content})
                    history_msgs.append({"role": role, "content": content})
                    asst_content = ""
                    if i + 1 < len(msgs):
                        nxt = msgs[i + 1]
                        nrole = str(nxt.get("role") or nxt.get("from") or "").lower()
                        if nrole in ("assistant", "gpt", "model"):
                            asst_content = str(nxt.get("content") or nxt.get("value") or "")
                            i += 1
                    ptok = max(page_size, sum(_estimate_tokens(hm["content"]) for hm in history_msgs))
                    otok = max(16, _estimate_tokens(asst_content))
                    has_more = (i + 1) < len(msgs)
                    tw_ms = round(rng.uniform(*default_tool_wait_range_ms), 2) if (has_more and fill_missing_timing) else 0.0
                    if has_more and fill_missing_timing:
                        syn_tool += 1
                    blks = tuple(
                        messages_to_page_block_ids(
                            history_msgs, page_size=page_size, target_tokens=ptok, session_salt=sid
                        )
                    )
                    out_blks = tuple(
                        f"{sid}_t{turn_idx}_out_{b:03d}" for b in range(max(1, math.ceil(otok / page_size)))
                    )
                    parsed_turns.append(
                        AgenticTurn(
                            turn_id=turn_idx,
                            prompt_tokens=ptok,
                            output_tokens=otok,
                            tool_wait_ms=tw_ms,
                            user_message=content,
                            recorded_assistant_reply=asst_content,
                            block_ids=blks,
                            output_block_ids=out_blks,
                            phase="INIT_SYSTEM" if turn_idx == 0 else "TOOL_WAIT_RESUME",
                            priority=sess_prio,
                            turn_messages=tuple(t_msgs),
                        )
                    )
                    if asst_content:
                        history_msgs.append({"role": "assistant", "content": asst_content})
                    turn_idx += 1
                i += 1
        else:
            raise ValueError(f"Record on line {line_no} ({sid}) must contain 'turns', 'conversations', or 'messages'")

        if not parsed_turns:
            continue

        for pt in parsed_turns:
            total_in += pt.prompt_tokens
            total_out += pt.output_tokens
            total_turns += 1

        sessions.append(
            AgenticSessionTrace(
                session_id=sid,
                arrival_ts_ms=arr_ms,
                turns=tuple(parsed_turns),
                system_prompt=sys_prompt,
                regime=regime,
                priority=sess_prio,
                source_dataset=source_ds,
            )
        )

    sessions.sort(key=lambda s: (s.arrival_ts_ms, s.session_id))
    meta = SGLangTraceMetadata(
        num_sessions=len(sessions),
        num_turns=total_turns,
        total_prompt_tokens=total_in,
        total_output_tokens=total_out,
        synthesized_arrival_sessions=syn_arr,
        synthesized_tool_intervals=syn_tool,
        synthesized_session_ids=syn_sid,
        input_format="sglang_agentic_trace_jsonl",
    )
    return sessions, meta


def load_sglang_agentic_trace(
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    fill_missing_timing: bool = True,
    seed: int = 2027,
) -> list[AgenticSessionTrace]:
    """Load SGLang `agentic-trace` (native `.json` or `.jsonl`) / AgentX Weka sessions."""
    sessions, _ = load_sglang_agentic_trace_with_metadata(
        path,
        page_size=page_size,
        fill_missing_timing=fill_missing_timing,
        seed=seed,
    )
    return sessions


# Backwards-compatible aliases
load_sglang_agentic_trace_jsonl_with_metadata = load_sglang_agentic_trace_with_metadata
load_sglang_agentic_trace_jsonl = load_sglang_agentic_trace


def sglang_sessions_to_trace_events(
    sessions: Sequence[AgenticSessionTrace],
    *,
    config: HardwareConfig | None = None,
    emit_lifecycle_hooks: bool = True,
) -> list[TraceEvent]:
    """Convert SGLang `AgenticSessionTrace` records into causal RadixPulse `TraceEvent`s."""
    cfg = config if config is not None else HardwareConfig()
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = 0

    for sess in sessions:
        t = sess.arrival_ts_ms
        for idx, turn in enumerate(sess.turns):
            seq += 1
            blks = (
                list(turn.block_ids)
                if turn.block_ids
                else [
                    f"{sess.session_id}_t{idx}_b{i:04d}"
                    for i in range(max(1, math.ceil(turn.prompt_tokens / cfg.block_size_tokens)))
                ]
            )
            out_blks = (
                list(turn.output_block_ids)
                if turn.output_block_ids
                else [
                    f"{sess.session_id}_t{idx}_o{i:03d}"
                    for i in range(max(1, math.ceil(max(1, turn.output_tokens) / cfg.block_size_tokens)))
                ]
            )
            raw.append(
                (
                    t,
                    seq,
                    {
                        "event_type": "LLM_STEP",
                        "regime": sess.regime,
                        "session_id": sess.session_id,
                        "branch_id": "main",
                        "phase": turn.phase,
                        "prompt_tokens": turn.prompt_tokens,
                        "output_tokens": turn.output_tokens,
                        "block_ids": blks,
                        "output_block_ids": out_blks,
                        "priority": turn.priority,
                    },
                )
            )
            step_ms = cfg.block_recompute_ms(max(1, len(blks))) + cfg.base_decode_step_ms * max(1, turn.output_tokens)
            t_done = t + step_ms
            if idx < len(sess.turns) - 1:
                if emit_lifecycle_hooks and turn.tool_wait_ms > 0.0:
                    seq += 1
                    raw.append(
                        (
                            t_done,
                            seq,
                            {
                                "event_type": "TOOL_CALL_EMIT",
                                "regime": sess.regime,
                                "session_id": sess.session_id,
                                "branch_id": "main",
                                "phase": "REASONING_STEP",
                                "block_ids": blks + out_blks,
                                "expected_tool_wait_ms": turn.tool_wait_ms,
                                "priority": turn.priority,
                            },
                        )
                    )
                t = t_done + turn.tool_wait_ms
            elif emit_lifecycle_hooks:
                seq += 1
                raw.append(
                    (
                        t_done + 1.0,
                        seq,
                        {
                            "event_type": "SESSION_COMPLETE",
                            "regime": sess.regime,
                            "session_id": sess.session_id,
                            "branch_id": "main",
                            "phase": "SYNTHESIS",
                        },
                    )
                )

    raw.sort(key=lambda x: (x[0], x[1]))
    events = [
        TraceEvent(event_id=f"sgt_{i:06d}", timestamp_ms=round(ts, 3), **payload)
        for i, (ts, _, payload) in enumerate(raw, start=1)
    ]
    return validate_trace_events(events)


@dataclass(frozen=True)
class ReplayTurnRequest:
    """Payload dispatched by `ClosedLoopReplayer` for a single closed-loop turn."""

    session_id: str
    turn_id: int
    dispatch_ts_ms: float
    prompt_tokens: int
    output_tokens: int
    messages: tuple[dict[str, str], ...]
    block_ids: tuple[str, ...]
    output_block_ids: tuple[str, ...]
    phase: str
    priority: int
    regime: str
    tool_wait_after_ms: float

    @property
    def simulated_ts_ms(self) -> float:
        return self.dispatch_ts_ms


@dataclass(frozen=True)
class ReplayTurnResponse:
    """Backend execution response returned to `ClosedLoopReplayer`."""

    session_id: str
    turn_id: int
    dispatch_ts_ms: float
    finish_ts_ms: float
    ttft_ms: float
    e2e_latency_ms: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    assistant_text: str = ""
    wall_time_ms: float | None = None

    @property
    def simulated_ts_ms(self) -> float:
        return self.dispatch_ts_ms

    @property
    def cache_hit_rate(self) -> float:
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0


@dataclass(frozen=True)
class ClosedLoopReplayResult:
    """Aggregate closed-loop replay report aligned with SGLang server metrics."""

    policy_or_backend: str
    use_recorded_assistant_history: bool
    num_sessions: int
    num_turns: int
    total_prompt_tokens: int
    total_cached_tokens: int
    cache_hit_rate: float  # SGLang `sglang:cache_hit_rate` == total_cached_tokens / total_prompt_tokens
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    e2e_mean_ms: float
    invariants_verified: bool = False
    turns: tuple[ReplayTurnResponse, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        return {
            "policy_or_backend": self.policy_or_backend,
            "use_recorded_assistant_history": self.use_recorded_assistant_history,
            "num_sessions": self.num_sessions,
            "num_turns": self.num_turns,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "sglang_cache_hit_rate": round(self.cache_hit_rate, 6),
            "ttft_mean_ms": round(self.ttft_mean_ms, 3),
            "ttft_p50_ms": round(self.ttft_p50_ms, 3),
            "ttft_p95_ms": round(self.ttft_p95_ms, 3),
            "e2e_mean_ms": round(self.e2e_mean_ms, 3),
            "invariants_verified": self.invariants_verified,
        }


class OfflineSimulatorBackend:
    """Pure-CPU offline SGLang-aligned backend backed by `KVCacheSimulator`.

    Supports all 4 mandatory Topic 3.2 eviction policies (`lru`, `slru`, `tlru`, `priority`)
    plus `PhaseGuard-KV`, enforcing strict monotonically non-decreasing event timestamps across
    `__call__` (`LLM_STEP`), `on_tool_call_emit` (`TOOL_CALL_EMIT`), `on_session_end`
    (`SESSION_COMPLETE`), and `finalize()`.
    """

    def __init__(
        self,
        *,
        policy: str = "lru",
        config: HardwareConfig | None = None,
        l1_only_sglang_mode: bool = True,
        emit_tool_hooks: bool = True,
        verify_invariants: bool = False,
    ) -> None:
        base_cfg = config if config is not None else HardwareConfig()
        if l1_only_sglang_mode:
            base_cfg = HardwareConfig(
                block_size_tokens=base_cfg.block_size_tokens,
                kv_bytes_per_token=base_cfg.kv_bytes_per_token,
                l1_hbm_capacity_bytes=base_cfg.l1_hbm_capacity_bytes,
                l2_dram_capacity_bytes=0,
                l3_ssd_capacity_bytes=0,
                l2_pcie_bw_bytes_per_s=base_cfg.l2_pcie_bw_bytes_per_s,
                l3_nvme_bw_bytes_per_s=base_cfg.l3_nvme_bw_bytes_per_s,
                l2_access_overhead_ms=base_cfg.l2_access_overhead_ms,
                l3_access_overhead_ms=base_cfg.l3_access_overhead_ms,
                prefill_tokens_per_s=base_cfg.prefill_tokens_per_s,
                base_decode_step_ms=base_cfg.base_decode_step_ms,
                prefill_recompute_multiplier=base_cfg.prefill_recompute_multiplier,
                chunked_prefill_overlap=base_cfg.chunked_prefill_overlap,
                engine_overhead_ms=base_cfg.engine_overhead_ms,
            )
        self.policy_name = policy
        self.config = base_cfg
        self.emit_tool_hooks = emit_tool_hooks
        self.verify_invariants = bool(verify_invariants)
        self.invariants_verified: bool = False
        self.sim = KVCacheSimulator(config=base_cfg, policy=policy)
        self._seq = 0
        self._last_ts = -1.0
        self.observed_timestamps: list[float] = []
        self.observed_events: list[tuple[float, str, str]] = []

    def _advance_clock(self, ts: float, kind: str, session_id: str) -> float:
        if self._last_ts >= 0.0 and ts < self._last_ts - 1e-12:
            raise RuntimeError(
                f"Chronological causality violation in OfflineSimulatorBackend ({kind} {session_id}): "
                f"ts={ts} < previous_ts={self._last_ts}"
            )
        clamped = ts if self._last_ts < 0.0 else max(self._last_ts, ts)
        self._last_ts = clamped
        self.observed_timestamps.append(clamped)
        self.observed_events.append((clamped, kind, session_id))
        self.sim.policy.on_tick(clamped)
        return clamped

    def __call__(self, req: ReplayTurnRequest) -> ReplayTurnResponse:
        ts = self._advance_clock(req.dispatch_ts_ms, "LLM_STEP", req.session_id)
        self._seq += 1
        self.sim._current_event_seq = self._seq

        evt = TraceEvent(
            event_id=f"cl_{self._seq:06d}",
            timestamp_ms=ts,
            event_type="LLM_STEP",
            regime=req.regime,
            session_id=req.session_id,
            branch_id="main",
            phase=req.phase,
            prompt_tokens=req.prompt_tokens,
            output_tokens=req.output_tokens,
            block_ids=list(req.block_ids),
            output_block_ids=list(req.output_block_ids),
            priority=req.priority,
        )
        step = self.sim._handle_llm_step(evt)
        self.sim._update_watermarks(ts)
        if self.verify_invariants:
            self.sim.verify_invariants(ts, deep=False)

        matched_blocks = step.l1_hit_blocks + step.l2_hit_blocks + step.l3_hit_blocks
        cached_tokens = min(req.prompt_tokens, matched_blocks * self.config.block_size_tokens)
        decode_ms = max(0, req.output_tokens - 1) * self.config.base_decode_step_ms
        e2e_ms = step.ttft_ms + decode_ms
        finish_ts = ts + e2e_ms

        return ReplayTurnResponse(
            session_id=req.session_id,
            turn_id=req.turn_id,
            dispatch_ts_ms=ts,
            finish_ts_ms=finish_ts,
            ttft_ms=step.ttft_ms,
            e2e_latency_ms=e2e_ms,
            prompt_tokens=req.prompt_tokens,
            cached_tokens=cached_tokens,
            output_tokens=req.output_tokens,
            assistant_text=f"sim_reply_{req.session_id}_t{req.turn_id}",
        )

    def on_tool_call_emit(self, req: ReplayTurnRequest, event_ts_ms: float) -> None:
        """Causal completion hook fired strictly at `finish_ts_ms` by the discrete-event scheduler."""
        ts = self._advance_clock(event_ts_ms, "TOOL_CALL_EMIT", req.session_id)
        if not self.emit_tool_hooks or req.tool_wait_after_ms <= 0.0:
            return
        self._seq += 1
        self.sim._current_event_seq = self._seq
        self.sim._tool_sessions.add(req.session_id)
        emit_evt = TraceEvent(
            event_id=f"cl_te_{self._seq:06d}",
            timestamp_ms=ts,
            event_type="TOOL_CALL_EMIT",
            regime=req.regime,
            session_id=req.session_id,
            branch_id="main",
            phase="REASONING_STEP",
            block_ids=list(req.block_ids) + list(req.output_block_ids),
            expected_tool_wait_ms=req.tool_wait_after_ms,
            priority=req.priority,
        )
        pkeys = self.sim._resolve_event_prefix_keys(emit_evt)
        self.sim.policy.on_tool_call_emit(emit_evt, pkeys, ts)
        self.sim._update_watermarks(ts)
        if self.verify_invariants:
            self.sim.verify_invariants(ts, deep=False)

    def on_session_end(self, session_id: str, regime: str, event_ts_ms: float) -> None:
        """Causal session-completion hook fired strictly at final turn `finish_ts_ms`."""
        ts = self._advance_clock(event_ts_ms, "SESSION_END", session_id)
        if not self.emit_tool_hooks:
            return
        self._seq += 1
        self.sim._current_event_seq = self._seq
        end_evt = TraceEvent(
            event_id=f"cl_sc_{self._seq:06d}",
            timestamp_ms=ts,
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=session_id,
            branch_id="main",
            phase="SYNTHESIS",
        )
        self.sim._handle_session_complete(end_evt)
        self.sim._update_watermarks(ts)
        if self.verify_invariants:
            self.sim.verify_invariants(ts, deep=False)

    def finalize(self, end_ts_ms: float) -> None:
        """Run end-of-replay tick and deep invariant verification."""
        if self._last_ts >= 0.0:
            ts = max(self._last_ts, end_ts_ms)
            self.sim.policy.on_tick(ts)
            self.sim.verify_invariants(ts, deep=True)
        self.invariants_verified = bool(self.verify_invariants)


class OpenAICompatibleSGLangBackend:
    """Stdlib HTTP client backend targeting a live SGLang OpenAI-compatible server (`/v1/chat/completions`).

    - Supports SSE streaming (`stream=True`, `stream_options={"include_usage": True}`) so `ttft_ms`
      measures genuine first non-empty token chunk arrival (`first_chunk_t - req_start_t`).
    - Fail-closed on missing usage telemetry: raises `ValueError` if the response omits
      `usage.prompt_tokens_details.cached_tokens` / `usage.cached_tokens` (unless explicitly
      configured with `allow_missing_cached_tokens=True`).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_s: float = 120.0,
        stream: bool = True,
        allow_missing_cached_tokens: bool = False,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = validate_float("timeout_s", timeout_s, strict_positive=True)
        self.stream = bool(stream)
        self.allow_missing_cached_tokens = bool(allow_missing_cached_tokens)
        self.api_key = api_key
        self.policy_name = f"sglang_live:{model}"

    def _extract_usage_counts(self, usage: Mapping[str, Any] | None, req: ReplayTurnRequest) -> tuple[int, int, int]:
        if not isinstance(usage, Mapping) or not usage:
            if self.allow_missing_cached_tokens:
                return req.prompt_tokens, 0, req.output_tokens
            raise ValueError(
                f"Live SGLang server response for {req.session_id} turn {req.turn_id} omitted 'usage' object; "
                "cannot reconcile cached_tokens (set allow_missing_cached_tokens=True only for smoke tests)."
            )

        raw_ptok = usage.get("prompt_tokens")
        if raw_ptok is None:
            if self.allow_missing_cached_tokens:
                ptok = req.prompt_tokens
            else:
                raise ValueError(
                    f"Live SGLang response for {req.session_id} turn {req.turn_id} omitted usage.prompt_tokens"
                )
        else:
            ptok = validate_int("usage.prompt_tokens", int(raw_ptok), min_value=0)

        details = usage.get("prompt_tokens_details")
        raw_ctok = None
        if isinstance(details, Mapping) and "cached_tokens" in details and details["cached_tokens"] is not None:
            raw_ctok = details["cached_tokens"]
        elif "cached_tokens" in usage and usage["cached_tokens"] is not None:
            raw_ctok = usage["cached_tokens"]

        if raw_ctok is None:
            if self.allow_missing_cached_tokens:
                ctok = 0
            else:
                raise ValueError(
                    f"Live SGLang response for {req.session_id} turn {req.turn_id} omitted "
                    "usage.prompt_tokens_details.cached_tokens / usage.cached_tokens; failing closed."
                )
        else:
            ctok = validate_int("usage.cached_tokens", int(raw_ctok), min_value=0)

        raw_otok = usage.get("completion_tokens")
        otok = validate_int("usage.completion_tokens", int(raw_otok), min_value=0) if raw_otok is not None else req.output_tokens
        return ptok, ctok, otok

    def __call__(self, req: ReplayTurnRequest) -> ReplayTurnResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(req.messages),
            "max_tokens": max(1, req.output_tokens),
            "temperature": 0.0,
        }
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()

        if self.stream:
            first_token_t: float | None = None
            text_chunks: list[str] = []
            usage: Mapping[str, Any] | None = None

            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if isinstance(chunk.get("usage"), Mapping):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices and isinstance(choices[0], Mapping):
                        delta = choices[0].get("delta") or {}
                        if isinstance(delta, Mapping):
                            content_piece = delta.get("content") or ""
                            reasoning_piece = delta.get("reasoning_content") or ""
                            tool_calls_piece = delta.get("tool_calls") or None
                            if (content_piece or reasoning_piece or tool_calls_piece) and first_token_t is None:
                                first_token_t = time.perf_counter()
                            if content_piece:
                                text_chunks.append(str(content_piece))

            t_end = time.perf_counter()
            e2e_ms = (t_end - t0) * 1000.0
            ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else e2e_ms
            asst_text = "".join(text_chunks)
            ptok, ctok, otok = self._extract_usage_counts(usage, req)
        else:
            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            ttft_ms = e2e_ms
            ptok, ctok, otok = self._extract_usage_counts(data.get("usage"), req)
            asst_text = ""
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], Mapping):
                asst_text = str((choices[0].get("message") or {}).get("content", ""))

        return ReplayTurnResponse(
            session_id=req.session_id,
            turn_id=req.turn_id,
            dispatch_ts_ms=req.dispatch_ts_ms,
            finish_ts_ms=req.dispatch_ts_ms + e2e_ms,
            ttft_ms=ttft_ms,
            e2e_latency_ms=e2e_ms,
            prompt_tokens=ptok,
            cached_tokens=ctok,
            output_tokens=otok,
            assistant_text=asst_text,
            wall_time_ms=e2e_ms,
        )


class ClosedLoopReplayer:
    """Chronological discrete-event closed-loop multi-turn replayer (SGLang Topic 3.2 & 3.1 parity).

    Min-heap event ordering across ALL concurrent sessions guarantees strict non-decreasing
    `simulated_ts_ms` across `TURN_START`, `LLM_STEP_END`, `TOOL_CALL_EMIT`, `TOOL_RETURN`, and
    `SESSION_END` so future completion hooks NEVER leak into earlier concurrent requests.

    Real-time tool-wait pacing (`pace_tool_waits=True`, `time_scale`) is cleanly decoupled from
    `simulated_ts_ms` and only sleeps during live-server replay when opted in.
    """

    _PRIO_LLM_STEP_END = 0
    _PRIO_TOOL_CALL_EMIT = 1
    _PRIO_SESSION_END = 2
    _PRIO_TOOL_RETURN = 3
    _PRIO_TURN_START = 4

    def __init__(
        self,
        backend: Callable[[ReplayTurnRequest], ReplayTurnResponse],
        *,
        use_recorded_assistant_history: bool = True,
        page_size: int = DEFAULT_PAGE_SIZE,
        pace_tool_waits: bool = False,
        time_scale: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.backend = backend
        self.use_recorded_assistant_history = bool(use_recorded_assistant_history)
        self.page_size = validate_int("page_size", page_size, min_value=1)
        self.pace_tool_waits = bool(pace_tool_waits)
        self.time_scale = validate_float("time_scale", time_scale, strict_positive=True)
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn

    def replay(self, sessions: Sequence[AgenticSessionTrace]) -> ClosedLoopReplayResult:
        # Min-heap of (event_ts_ms, event_prio, tie_seq, event_kind, session_idx, turn_idx, payload)
        pq: list[tuple[float, int, int, str, int, int, Any]] = []
        histories: dict[int, list[dict[str, str]]] = {}
        session_diverged: dict[int, bool] = {}
        tie = 0

        for s_idx, sess in enumerate(sessions):
            if not sess.turns:
                continue
            histories[s_idx] = []
            session_diverged[s_idx] = False
            tie += 1
            heapq.heappush(pq, (sess.arrival_ts_ms, self._PRIO_TURN_START, tie, "TURN_START", s_idx, 0, None))

        responses: list[ReplayTurnResponse] = []
        last_event_ts = -1.0

        while pq:
            event_ts, _, _, kind, s_idx, t_idx, payload = heapq.heappop(pq)
            if last_event_ts >= 0.0 and event_ts < last_event_ts - 1e-12:
                raise RuntimeError(
                    f"Discrete-event scheduler non-monotonic pop: {event_ts} < {last_event_ts} ({kind})"
                )
            last_event_ts = max(last_event_ts, event_ts) if last_event_ts >= 0.0 else event_ts
            sess = sessions[s_idx]

            if kind == "TURN_START":
                turn = sess.turns[t_idx]
                hist = histories[s_idx]
                delta_msgs = turn.non_assistant_messages(system_prompt=sess.system_prompt if t_idx == 0 else "")
                for dm in delta_msgs:
                    hist.append(dict(dm))

                if turn.block_ids and (self.use_recorded_assistant_history or not session_diverged[s_idx]):
                    blks = turn.block_ids
                else:
                    blks = tuple(
                        messages_to_page_block_ids(
                            hist,
                            page_size=self.page_size,
                            target_tokens=None if session_diverged[s_idx] else turn.prompt_tokens,
                            session_salt=sess.session_id,
                        )
                    )
                out_blks = turn.output_block_ids or tuple(
                    f"{sess.session_id}_t{t_idx}_o{i:03d}"
                    for i in range(max(1, math.ceil(max(1, turn.output_tokens) / self.page_size)))
                )

                req = ReplayTurnRequest(
                    session_id=sess.session_id,
                    turn_id=turn.turn_id,
                    dispatch_ts_ms=event_ts,
                    prompt_tokens=turn.prompt_tokens,
                    output_tokens=turn.output_tokens,
                    messages=tuple(dict(m) for m in hist),
                    block_ids=blks,
                    output_block_ids=out_blks,
                    phase=turn.phase,
                    priority=turn.priority,
                    regime=sess.regime,
                    tool_wait_after_ms=turn.tool_wait_ms if t_idx < len(sess.turns) - 1 else 0.0,
                )
                resp = self.backend(req)
                if resp.finish_ts_ms < req.dispatch_ts_ms:
                    raise RuntimeError(
                        f"Closed-loop causality violation on {sess.session_id} turn {t_idx}: "
                        f"finish_ts_ms={resp.finish_ts_ms} < dispatch_ts_ms={req.dispatch_ts_ms}"
                    )
                responses.append(resp)
                emit_wall = self.clock_fn()
                tie += 1
                heapq.heappush(
                    pq,
                    (resp.finish_ts_ms, self._PRIO_LLM_STEP_END, tie, "LLM_STEP_END", s_idx, t_idx, (req, resp, emit_wall)),
                )

            elif kind == "LLM_STEP_END":
                req, resp, emit_wall = payload
                turn = sess.turns[t_idx]
                hist = histories[s_idx]
                if self.use_recorded_assistant_history:
                    asst_for_history = turn.recorded_assistant_reply
                else:
                    asst_for_history = resp.assistant_text or turn.recorded_assistant_reply
                    if resp.assistant_text and resp.assistant_text != turn.recorded_assistant_reply:
                        session_diverged[s_idx] = True
                if asst_for_history:
                    hist.append({"role": "assistant", "content": asst_for_history})

                if t_idx + 1 < len(sess.turns):
                    if turn.tool_wait_ms > 0.0:
                        tie += 1
                        heapq.heappush(
                            pq,
                            (event_ts, self._PRIO_TOOL_CALL_EMIT, tie, "TOOL_CALL_EMIT", s_idx, t_idx, req),
                        )
                    tie += 1
                    heapq.heappush(
                        pq,
                        (
                            event_ts + turn.tool_wait_ms,
                            self._PRIO_TOOL_RETURN,
                            tie,
                            "TOOL_RETURN",
                            s_idx,
                            t_idx,
                            (turn.tool_wait_ms, emit_wall),
                        ),
                    )
                else:
                    tie += 1
                    heapq.heappush(
                        pq,
                        (event_ts, self._PRIO_SESSION_END, tie, "SESSION_END", s_idx, t_idx, None),
                    )

            elif kind == "TOOL_CALL_EMIT":
                hook = getattr(self.backend, "on_tool_call_emit", None)
                if callable(hook):
                    hook(payload, event_ts)

            elif kind == "SESSION_END":
                hook = getattr(self.backend, "on_session_end", None)
                if callable(hook):
                    hook(sess.session_id, sess.regime, event_ts)

            elif kind == "TOOL_RETURN":
                tool_wait_ms, emit_wall = payload
                if self.pace_tool_waits and tool_wait_ms > 0.0:
                    elapsed_s = max(0.0, self.clock_fn() - emit_wall)
                    target_s = (tool_wait_ms * self.time_scale) / 1000.0
                    rem_s = target_s - elapsed_s
                    if rem_s > 0.0:
                        self.sleep_fn(rem_s)
                tie += 1
                heapq.heappush(
                    pq,
                    (event_ts, self._PRIO_TURN_START, tie, "TURN_START", s_idx, t_idx + 1, None),
                )

        finalize = getattr(self.backend, "finalize", None)
        if callable(finalize):
            finalize(max(0.0, last_event_ts))

        total_prompt = sum(r.prompt_tokens for r in responses)
        total_cached = sum(r.cached_tokens for r in responses)
        ttfts = [r.ttft_ms for r in responses]
        e2es = [r.e2e_latency_ms for r in responses]
        label = getattr(self.backend, "policy_name", type(self.backend).__name__)
        inv_ok = bool(getattr(self.backend, "invariants_verified", False))

        return ClosedLoopReplayResult(
            policy_or_backend=label,
            use_recorded_assistant_history=self.use_recorded_assistant_history,
            num_sessions=len(sessions),
            num_turns=len(responses),
            total_prompt_tokens=total_prompt,
            total_cached_tokens=total_cached,
            cache_hit_rate=(total_cached / total_prompt) if total_prompt > 0 else 0.0,
            ttft_mean_ms=(sum(ttfts) / len(ttfts)) if ttfts else 0.0,
            ttft_p50_ms=percentile(ttfts, 50.0),
            ttft_p95_ms=percentile(ttfts, 95.0),
            e2e_mean_ms=(sum(e2es) / len(e2es)) if e2es else 0.0,
            invariants_verified=inv_ok,
            turns=tuple(responses),
        )


def reconcile_hit_rates(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute official SGLang Topic 3.2 simulator-vs-server hit-rate error grading report.

    Each item in `pairs` must have `policy`, `capacity_label`, `sim_hit_rate` (0..1),
    and `server_hit_rate` (0..1). Uses exact `Decimal` arithmetic to avoid binary float
    boundary misgrading (`0.50` vs `0.51` == exact `1.0 pp` -> `EXCELLENT`; `0.50` vs `0.52`
    == exact `2.0 pp` -> `PASS`).

    Official grading bar (`yinchao-ms-aiht2027.ms.show/3.2.html`):
      - Complete matrix required before `passes_official_bar=True`:
          * All 4 mandatory official policies `{"lru", "slru", "tlru", "priority"}` present
          * At least 2 distinct cache capacities (`len(capacities) >= 2`)
          * Every `(official_policy, capacity_label)` cell present uniquely (zero duplicates / missing cells)
          * Otherwise returns `grade="INCOMPLETE_MATRIX"`, `passes_official_bar=False`
      - EXCELLENT: complete matrix AND mean absolute error <= 1.0 pp AND max single combination <= 5.0 pp
      - PASS:      complete matrix AND mean absolute error <= 2.0 pp AND max single combination <= 5.0 pp
      - FAIL:      complete matrix AND exceeds PASS threshold
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    rows: list[dict[str, Any]] = []
    abs_errs_dec: list[Decimal] = []
    seen_cells: set[tuple[str, str]] = set()
    duplicate_cells: list[tuple[str, str]] = []
    official_capacities: set[str] = set()
    official_cells: set[tuple[str, str]] = set()
    official_policies_seen: set[str] = set()
    official_abs_errs_dec: list[Decimal] = []
    optional_policies_seen: set[str] = set()

    for p in pairs:
        pol_raw = str(p["policy"]).strip()
        pol_norm = pol_raw.lower()
        cap_label = str(p["capacity_label"]).strip()
        if not pol_norm or not cap_label:
            raise ValueError(f"Each pair must have non-empty policy and capacity_label, got {p!r}")

        sim_hr = validate_float("sim_hit_rate", p["sim_hit_rate"], min_value=0.0)
        srv_hr = validate_float("server_hit_rate", p["server_hit_rate"], min_value=0.0)
        if sim_hr > 1.0 or srv_hr > 1.0:
            raise ValueError(f"Hit rates must be in [0, 1], got sim={sim_hr}, server={srv_hr}")

        cell = (pol_norm, cap_label)
        if cell in seen_cells:
            duplicate_cells.append(cell)
        else:
            seen_cells.add(cell)

        sim_dec = Decimal(str(sim_hr))
        srv_dec = Decimal(str(srv_hr))
        err_pp_dec = abs(sim_dec - srv_dec) * Decimal("100")
        abs_errs_dec.append(err_pp_dec)

        is_official = pol_norm in OFFICIAL_T32_POLICIES
        if is_official:
            official_policies_seen.add(pol_norm)
            official_cells.add(cell)
            official_capacities.add(cap_label)
            official_abs_errs_dec.append(err_pp_dec)
        else:
            optional_policies_seen.add(pol_raw)

        rows.append(
            {
                "policy": pol_raw,
                "capacity_label": cap_label,
                "is_official_policy": is_official,
                "sim_hit_rate": round(sim_hr, 6),
                "server_hit_rate": round(srv_hr, 6),
                "abs_error_pp": round(float(err_pp_dec), 4),
            }
        )

    all_mae_pp_dec = sum(abs_errs_dec, Decimal("0")) / Decimal(len(abs_errs_dec))
    all_max_pp_dec = max(abs_errs_dec)
    if official_abs_errs_dec:
        mae_pp_dec = sum(official_abs_errs_dec, Decimal("0")) / Decimal(len(official_abs_errs_dec))
        max_pp_dec = max(official_abs_errs_dec)
    else:
        mae_pp_dec = all_mae_pp_dec
        max_pp_dec = all_max_pp_dec

    missing_policies = sorted(OFFICIAL_T32_POLICIES - official_policies_seen)
    sorted_caps = sorted(official_capacities)
    missing_cells = [
        (pol, cap)
        for cap in sorted_caps
        for pol in sorted(OFFICIAL_T32_POLICIES)
        if (pol, cap) not in official_cells
    ]
    matrix_complete = (
        len(missing_policies) == 0
        and len(sorted_caps) >= 2
        and len(missing_cells) == 0
        and len(duplicate_cells) == 0
    )

    if not matrix_complete:
        grade = "INCOMPLETE_MATRIX"
    elif mae_pp_dec <= Decimal("1.0") and max_pp_dec <= Decimal("5.0"):
        grade = "EXCELLENT"
    elif mae_pp_dec <= Decimal("2.0") and max_pp_dec <= Decimal("5.0"):
        grade = "PASS"
    else:
        grade = "FAIL"

    return {
        "num_combinations": len(rows),
        "num_official_combinations": len(official_abs_errs_dec),
        "distinct_capacities": sorted_caps,
        "matrix_complete": matrix_complete,
        "missing_policies": missing_policies,
        "missing_cells": [list(c) for c in missing_cells],
        "duplicate_cells": [list(c) for c in duplicate_cells],
        "optional_policies_excluded_from_grade": sorted(optional_policies_seen),
        "mean_abs_error_pp": round(float(mae_pp_dec), 4),
        "max_abs_error_pp": round(float(max_pp_dec), 4),
        "all_policies_mean_abs_error_pp": round(float(all_mae_pp_dec), 4),
        "all_policies_max_abs_error_pp": round(float(all_max_pp_dec), 4),
        "grade": grade,
        "passes_official_bar": matrix_complete and grade in ("PASS", "EXCELLENT"),
        "rows": rows,
    }


def evaluate_sglang_t32_matrix(
    sessions: Sequence[AgenticSessionTrace],
    *,
    capacities_gib: Sequence[float] = (4.0, 8.0, 16.0),
    policies: Sequence[str] = SGLANG_T32_POLICIES + ("PhaseGuard-KV",),
    base_config: HardwareConfig | None = None,
    l1_only_sglang_mode: bool = True,
    use_recorded_assistant_history: bool = True,
    verify_invariants: bool = False,
) -> list[dict[str, Any]]:
    """Run pure-CPU closed-loop evaluation across the Topic 3.2 `4 policies x capacities` matrix."""
    from .schema import GIB

    cfg0 = base_config if base_config is not None else HardwareConfig()
    rows: list[dict[str, Any]] = []
    for cap_gib in capacities_gib:
        cap_bytes = max(cfg0.kv_bytes_per_block, int(round(cap_gib * GIB)))
        cfg = HardwareConfig(
            block_size_tokens=cfg0.block_size_tokens,
            kv_bytes_per_token=cfg0.kv_bytes_per_token,
            l1_hbm_capacity_bytes=cap_bytes,
            l2_dram_capacity_bytes=0 if l1_only_sglang_mode else cfg0.l2_dram_capacity_bytes,
            l3_ssd_capacity_bytes=0 if l1_only_sglang_mode else cfg0.l3_ssd_capacity_bytes,
            l2_pcie_bw_bytes_per_s=cfg0.l2_pcie_bw_bytes_per_s,
            l3_nvme_bw_bytes_per_s=cfg0.l3_nvme_bw_bytes_per_s,
            l2_access_overhead_ms=cfg0.l2_access_overhead_ms,
            l3_access_overhead_ms=cfg0.l3_access_overhead_ms,
            prefill_tokens_per_s=cfg0.prefill_tokens_per_s,
            base_decode_step_ms=cfg0.base_decode_step_ms,
            prefill_recompute_multiplier=cfg0.prefill_recompute_multiplier,
            chunked_prefill_overlap=cfg0.chunked_prefill_overlap,
            engine_overhead_ms=cfg0.engine_overhead_ms,
        )
        for pol in policies:
            backend = OfflineSimulatorBackend(
                policy=pol,
                config=cfg,
                l1_only_sglang_mode=l1_only_sglang_mode,
                emit_tool_hooks=(pol in ("PhaseGuard-KV", "tlru", "TLRU", "priority", "Priority")),
                verify_invariants=verify_invariants,
            )
            replayer = ClosedLoopReplayer(
                backend,
                use_recorded_assistant_history=use_recorded_assistant_history,
                page_size=cfg.block_size_tokens,
            )
            res = replayer.replay(sessions)
            row = res.summary_dict()
            row["l1_gib"] = cap_gib
            row["l1_blocks"] = cfg.l1_capacity_blocks
            row["policy"] = pol
            rows.append(row)
    return rows
