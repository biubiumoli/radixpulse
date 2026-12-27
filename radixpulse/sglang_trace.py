"""SGLang Topic 3.2 `agentic-trace` JSONL converter (AgentX Weka ready) & Closed-Loop Replayer.

Aligned directly with SGLang `bench_serving` (`python/sglang/benchmark/datasets/agentic_trace.py`),
SGLang `srt/mem_cache/` (`cached_tokens` / `sglang:cache_hit_rate`), and HiSim pure-CPU parity:
  1. Bidirectional SGLang `agentic-trace` JSONL export & import preserving `session_id`,
     `arrival_ts`, `tool_wait_ms`, per-turn `turns`, `hash_ids`, and recorded `assistant` reply
     history, with automatic deterministic completion of missing arrival/tool-interval/session
     fields when ingesting public AgentX Weka trajectories.
  2. Strict `ClosedLoopReplayer`: dispatches turn `k+1` ONLY AFTER turn `k` completes plus
     `tool_wait_ms`, supporting `use_recorded_assistant_history=True` so offline CPU simulation
     and live SGLang servers observe the exact same token prefix sequence.
  3. Built-in `OfflineSimulatorBackend` (pure CPU across `lru`/`slru`/`tlru`/`priority`/
     `PhaseGuard-KV`), optional stdlib `OpenAICompatibleSGLangBackend`, and official Topic 3.2
     hit-rate error reconciliation (`<= 1.0 pp` excellent, `<= 2.0 pp` mean & `<= 5.0 pp` max pass).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import time
import urllib.request
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class SGLangTraceMetadata:
    """Explicit ingestion statistics for SGLang `agentic-trace` & AgentX Weka JSONL."""

    num_sessions: int
    num_turns: int
    total_prompt_tokens: int
    total_output_tokens: int
    synthesized_arrival_sessions: int
    synthesized_tool_intervals: int
    synthesized_session_ids: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_sessions": self.num_sessions,
            "num_turns": self.num_turns,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "synthesized_arrival_sessions": self.synthesized_arrival_sessions,
            "synthesized_tool_intervals": self.synthesized_tool_intervals,
            "synthesized_session_ids": self.synthesized_session_ids,
        }


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text.split()) * 1.35))


def _page_aligned_blocks_from_messages(
    messages: Sequence[Mapping[str, str]],
    target_tokens: int,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    session_salt: str = "sess",
) -> list[str]:
    """Deterministically map message history into page-aligned canonical block IDs.

    Identical preceding message prefixes always emit identical leading page block IDs
    so page alignment matches SGLang RadixCache page boundaries.
    """
    n_blocks = max(1, math.ceil(max(1, target_tokens) / page_size))
    # Build deterministic token-equivalent chunks per message
    raw_chunks: list[str] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        est_toks = max(page_size, _estimate_tokens(content))
        msg_blocks = max(1, math.ceil(est_toks / page_size))
        digest = hashlib.sha256(f"{role}|{content}".encode("utf-8")).hexdigest()[:16]
        for b in range(msg_blocks):
            raw_chunks.append(f"sgp_{digest}_p{b:04d}")
    if len(raw_chunks) >= n_blocks:
        return raw_chunks[:n_blocks]
    extra_needed = n_blocks - len(raw_chunks)
    last_digest = raw_chunks[-1] if raw_chunks else f"sgp_{session_salt}"
    for k in range(extra_needed):
        raw_chunks.append(f"{last_digest}_pad_{k:04d}")
    return raw_chunks


def export_sglang_agentic_trace_jsonl(
    events: Sequence[TraceEvent],
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    source_dataset: str = "radixpulse_v4.2",
) -> Path:
    """Export RadixPulse TraceEvents to SGLang `bench_serving` `agentic-trace` JSONL.

    Groups causal `LLM_STEP` turns by `session_id`, preserves `arrival_ts`, computes exact
    observed `tool_wait_ms` intervals from `TOOL_CALL_EMIT` / inter-turn gaps, retains page-aligned
    `block_ids`, and populates deterministic recorded `assistant_reply` strings for closed-loop parity.
    """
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
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for sid in ordered_sids:
            steps = sessions_steps[sid]
            emits = tool_emits.get(sid, [])
            arrival_ms = steps[0].timestamp_ms
            turns: list[AgenticTurn] = []
            for idx, st in enumerate(steps):
                tool_wait = 0.0
                if idx < len(steps) - 1:
                    next_ts = steps[idx + 1].timestamp_ms
                    # Prefer exact gap from TOOL_CALL_EMIT -> next LLM_STEP when available
                    between_emits = [e for e in emits if st.timestamp_ms <= e.timestamp_ms <= next_ts]
                    if between_emits:
                        tool_wait = max(0.0, next_ts - between_emits[-1].timestamp_ms)
                    else:
                        tool_wait = max(0.0, next_ts - st.timestamp_ms)

                user_msg = (
                    f"[session={sid} turn={idx} phase={st.phase} "
                    f"prompt_tokens={st.prompt_tokens} blocks={len(st.block_ids)}]"
                )
                asst_msg = (
                    f"[recorded_assistant session={sid} turn={idx} "
                    f"output_tokens={st.output_tokens} out_blocks={len(st.output_block_ids)}]"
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
                    )
                )

            rec = AgenticSessionTrace(
                session_id=sid,
                arrival_ts_ms=arrival_ms,
                turns=tuple(turns),
                system_prompt=f"[system regime={steps[0].regime} page_size={page_size}]",
                regime=steps[0].regime,
                priority=max((t.priority for t in turns), default=0),
                source_dataset=source_dataset,
            )
            fh.write(json.dumps(rec.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n")

    return out_path


def load_sglang_agentic_trace_jsonl_with_metadata(
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    fill_missing_timing: bool = True,
    seed: int = 2027,
    default_arrival_rate_rps: float = 2.0,
    default_tool_wait_range_ms: tuple[float, float] = (600.0, 2800.0),
) -> tuple[list[AgenticSessionTrace], SGLangTraceMetadata]:
    """Load SGLang `agentic-trace` OR public AgentX Weka JSONL traces.

    Supports both:
      - Native SGLang `agentic-trace` schema (`session_id`, `arrival_ts`/`arrival_ts_ms`, `turns`)
      - Public AgentX Weka style conversation logs (`conversations` / `messages` / `trajectory`)
        by deterministically completing missing `session_id`, `arrival_ts`, and `tool_wait_ms`.
    """
    validate_int("page_size", page_size, min_value=1)
    validate_float("default_arrival_rate_rps", default_arrival_rate_rps, strict_positive=True)
    rng = random.Random(seed)
    in_path = Path(path)

    sessions: list[AgenticSessionTrace] = []
    syn_arr = 0
    syn_tool = 0
    syn_sid = 0
    total_in = 0
    total_out = 0
    total_turns = 0
    cur_arrival_ms = 0.0

    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {in_path.name}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Record on line {line_no} must be a JSON object")

            # 1. Session ID (complete if missing, e.g. raw AgentX Weka rows)
            raw_sid = obj.get("session_id") or obj.get("conversation_id") or obj.get("id")
            if raw_sid is None or not str(raw_sid).strip():
                sid = f"weka_sess_{line_no:05d}"
                syn_sid += 1
            else:
                sid = str(raw_sid).strip()

            # 2. Arrival timestamp (ms or s; complete via Poisson inter-arrival if absent)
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
            source_ds = str(obj.get("source_dataset") or ("agentx_weka" if "conversations" in obj or "messages" in obj else "sglang_agentic_trace"))

            # 3. Parse turns (native `turns` OR AgentX Weka `conversations`/`messages`)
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
                    asst_msg = str(td.get("assistant_reply") or td.get("recorded_assistant_reply") or td.get("assistant") or "")
                    history_msgs.append({"role": "user", "content": user_msg})

                    raw_in = td.get("input_length", td.get("prompt_tokens"))
                    ptok = validate_int("input_length", int(raw_in), min_value=1) if raw_in is not None else max(page_size, sum(_estimate_tokens(m["content"]) for m in history_msgs))
                    raw_out = td.get("output_length", td.get("output_tokens"))
                    otok = validate_int("output_length", int(raw_out), min_value=0) if raw_out is not None else max(16, _estimate_tokens(asst_msg))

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
                        blks = tuple(_page_aligned_blocks_from_messages(history_msgs, ptok, page_size=page_size, session_salt=sid))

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
                        blks = tuple(_page_aligned_blocks_from_messages(history_msgs, ptok, page_size=page_size, session_salt=sid))
                        out_blks = tuple(f"{sid}_t{turn_idx}_out_{b:03d}" for b in range(max(1, math.ceil(otok / page_size))))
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
    )
    return sessions, meta


def load_sglang_agentic_trace_jsonl(
    path: str | Path,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    fill_missing_timing: bool = True,
    seed: int = 2027,
) -> list[AgenticSessionTrace]:
    """Load SGLang `agentic-trace` / AgentX Weka JSONL sessions."""
    sessions, _ = load_sglang_agentic_trace_jsonl_with_metadata(
        path,
        page_size=page_size,
        fill_missing_timing=fill_missing_timing,
        seed=seed,
    )
    return sessions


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
            blks = list(turn.block_ids) if turn.block_ids else [f"{sess.session_id}_t{idx}_b{i:04d}" for i in range(max(1, math.ceil(turn.prompt_tokens / cfg.block_size_tokens)))]
            out_blks = list(turn.output_block_ids) if turn.output_block_ids else [f"{sess.session_id}_t{idx}_o{i:03d}" for i in range(max(1, math.ceil(max(1, turn.output_tokens) / cfg.block_size_tokens)))]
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
        }


class OfflineSimulatorBackend:
    """Pure-CPU offline SGLang-aligned backend backed by `KVCacheSimulator`.

    Supports all 4 mandatory Topic 3.2 eviction policies (`lru`, `slru`, `tlru`, `priority`)
    plus `PhaseGuard-KV`, reporting page-aligned `cached_tokens` and `sglang:cache_hit_rate`.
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
        self.verify_invariants = verify_invariants
        self.sim = KVCacheSimulator(config=base_cfg, policy=policy)
        self._seq = 0
        self._last_ts = 0.0

    def __call__(self, req: ReplayTurnRequest) -> ReplayTurnResponse:
        ts = max(self._last_ts, req.dispatch_ts_ms)
        self._last_ts = ts
        self._seq += 1
        self.sim._current_event_seq = self._seq
        self.sim.policy.on_tick(ts)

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

        # Page-aligned cached tokens matching SGLang server `prompt_tokens_details.cached_tokens`
        matched_blocks = step.l1_hit_blocks + step.l2_hit_blocks + step.l3_hit_blocks
        cached_tokens = min(req.prompt_tokens, matched_blocks * self.config.block_size_tokens)
        decode_ms = max(0, req.output_tokens - 1) * self.config.base_decode_step_ms
        e2e_ms = step.ttft_ms + decode_ms
        finish_ts = ts + e2e_ms

        if self.emit_tool_hooks and req.tool_wait_after_ms > 0.0:
            self.sim._tool_sessions.add(req.session_id)
            emit_evt = TraceEvent(
                event_id=f"cl_te_{self._seq:06d}",
                timestamp_ms=finish_ts,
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
            self.sim.policy.on_tool_call_emit(emit_evt, pkeys, finish_ts)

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
            assistant_text=f"[sim_reply session={req.session_id} turn={req.turn_id}]",
        )


class OpenAICompatibleSGLangBackend:
    """Stdlib HTTP client backend targeting a live SGLang OpenAI-compatible server (`/v1/chat/completions`).

    Reads exact `usage.prompt_tokens` and `usage.prompt_tokens_details.cached_tokens` returned
    by SGLang so `ClosedLoopReplayer` reconciles live server hit rates against `OfflineSimulatorBackend`.
    """

    def __init__(self, base_url: str, model: str, *, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.policy_name = f"sglang_live:{model}"

    def __call__(self, req: ReplayTurnRequest) -> ReplayTurnResponse:
        body = json.dumps(
            {
                "model": self.model,
                "messages": list(req.messages),
                "max_tokens": max(1, req.output_tokens),
                "temperature": 0.0,
            }
        ).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        usage = data.get("usage", {})
        ptok = int(usage.get("prompt_tokens", req.prompt_tokens))
        ctok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        otok = int(usage.get("completion_tokens", req.output_tokens))
        asst_text = ""
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            asst_text = str((choices[0].get("message") or {}).get("content", ""))
        return ReplayTurnResponse(
            session_id=req.session_id,
            turn_id=req.turn_id,
            dispatch_ts_ms=req.dispatch_ts_ms,
            finish_ts_ms=req.dispatch_ts_ms + e2e_ms,
            ttft_ms=e2e_ms,
            e2e_latency_ms=e2e_ms,
            prompt_tokens=ptok,
            cached_tokens=ctok,
            output_tokens=otok,
            assistant_text=asst_text,
        )


class ClosedLoopReplayer:
    """Strict event-driven closed-loop multi-turn replayer (SGLang Topic 3.2 & 3.1 parity).

    Invariant: For every session, turn `k + 1` is scheduled strictly at
        `turn_k.finish_ts_ms + turn_k.tool_wait_ms`
    (never dispatched before turn `k` finishes).

    When `use_recorded_assistant_history=True` (default for simulator-vs-server reconciliation),
    each turn appends the trace's recorded `assistant_reply` to the conversation history rather
    than live sampled text, guaranteeing token-for-token prefix parity between CPU simulator
    and live SGLang server.
    """

    def __init__(
        self,
        backend: Callable[[ReplayTurnRequest], ReplayTurnResponse],
        *,
        use_recorded_assistant_history: bool = True,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> None:
        self.backend = backend
        self.use_recorded_assistant_history = bool(use_recorded_assistant_history)
        self.page_size = validate_int("page_size", page_size, min_value=1)

    def replay(self, sessions: Sequence[AgenticSessionTrace]) -> ClosedLoopReplayResult:
        # Priority queue of (ready_ts_ms, tie_seq, session_idx, turn_idx)
        pq: list[tuple[float, int, int, int]] = []
        histories: dict[int, list[dict[str, str]]] = {}
        tie = 0
        for s_idx, sess in enumerate(sessions):
            if not sess.turns:
                continue
            hist: list[dict[str, str]] = []
            if sess.system_prompt:
                hist.append({"role": "system", "content": sess.system_prompt})
            histories[s_idx] = hist
            tie += 1
            heapq.heappush(pq, (sess.arrival_ts_ms, tie, s_idx, 0))

        responses: list[ReplayTurnResponse] = []

        while pq:
            ready_ts, _, s_idx, t_idx = heapq.heappop(pq)
            sess = sessions[s_idx]
            turn = sess.turns[t_idx]
            hist = histories[s_idx]
            if turn.user_message:
                hist.append({"role": "user", "content": turn.user_message})

            blks = turn.block_ids or tuple(
                _page_aligned_blocks_from_messages(
                    hist, turn.prompt_tokens, page_size=self.page_size, session_salt=sess.session_id
                )
            )
            out_blks = turn.output_block_ids or tuple(
                f"{sess.session_id}_t{t_idx}_o{i:03d}"
                for i in range(max(1, math.ceil(max(1, turn.output_tokens) / self.page_size)))
            )

            req = ReplayTurnRequest(
                session_id=sess.session_id,
                turn_id=turn.turn_id,
                dispatch_ts_ms=ready_ts,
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

            # Append recorded assistant reply (reconciliation parity) OR live assistant text
            asst_for_history = (
                turn.recorded_assistant_reply
                if self.use_recorded_assistant_history
                else (resp.assistant_text or turn.recorded_assistant_reply)
            )
            if asst_for_history:
                hist.append({"role": "assistant", "content": asst_for_history})

            # Schedule next turn strictly AFTER current turn completes + tool_wait_ms
            if t_idx + 1 < len(sess.turns):
                next_ts = resp.finish_ts_ms + turn.tool_wait_ms
                tie += 1
                heapq.heappush(pq, (next_ts, tie, s_idx, t_idx + 1))

        total_prompt = sum(r.prompt_tokens for r in responses)
        total_cached = sum(r.cached_tokens for r in responses)
        ttfts = [r.ttft_ms for r in responses]
        e2es = [r.e2e_latency_ms for r in responses]
        label = getattr(self.backend, "policy_name", type(self.backend).__name__)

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
            turns=tuple(responses),
        )


def reconcile_hit_rates(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute official SGLang Topic 3.2 simulator-vs-server hit-rate error grading report.

    Each item in `pairs` must have `policy`, `capacity_label`, `sim_hit_rate` (0..1),
    and `server_hit_rate` (0..1). Official grading bar (`yinchao-ms-aiht2027.ms.show/3.2.html`):
      - EXCELLENT: mean absolute error <= 1.0 pp AND max single combination <= 5.0 pp
      - PASS:      mean absolute error <= 2.0 pp AND max single combination <= 5.0 pp
      - FAIL:      otherwise
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    rows: list[dict[str, Any]] = []
    abs_errs_pp: list[float] = []
    for p in pairs:
        sim_hr = validate_float("sim_hit_rate", p["sim_hit_rate"], min_value=0.0)
        srv_hr = validate_float("server_hit_rate", p["server_hit_rate"], min_value=0.0)
        if sim_hr > 1.0 or srv_hr > 1.0:
            raise ValueError(f"Hit rates must be in [0, 1], got sim={sim_hr}, server={srv_hr}")
        err_pp = abs(sim_hr - srv_hr) * 100.0
        abs_errs_pp.append(err_pp)
        rows.append(
            {
                "policy": str(p["policy"]),
                "capacity_label": str(p["capacity_label"]),
                "sim_hit_rate": round(sim_hr, 6),
                "server_hit_rate": round(srv_hr, 6),
                "abs_error_pp": round(err_pp, 4),
            }
        )
    mae_pp = sum(abs_errs_pp) / len(abs_errs_pp)
    max_pp = max(abs_errs_pp)
    if mae_pp <= 1.0 and max_pp <= 5.0:
        grade = "EXCELLENT"
    elif mae_pp <= 2.0 and max_pp <= 5.0:
        grade = "PASS"
    else:
        grade = "FAIL"
    return {
        "num_combinations": len(rows),
        "mean_abs_error_pp": round(mae_pp, 4),
        "max_abs_error_pp": round(max_pp, 4),
        "grade": grade,
        "passes_official_bar": grade in ("PASS", "EXCELLENT"),
        "rows": rows,
    }


def evaluate_sglang_t32_matrix(
    sessions: Sequence[AgenticSessionTrace],
    *,
    capacities_gib: Sequence[float] = (4.0, 8.0, 16.0),
    policies: Sequence[str] = SGLANG_T32_POLICIES + ("PhaseGuard-KV",),
    base_config: HardwareConfig | None = None,
    l1_only_sglang_mode: bool = True,
) -> list[dict[str, Any]]:
    """Run pure-CPU closed-loop evaluation across the Topic 3.2 `4 policies × capacities` matrix."""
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
            )
            replayer = ClosedLoopReplayer(backend, use_recorded_assistant_history=True, page_size=cfg.block_size_tokens)
            res = replayer.replay(sessions)
            row = res.summary_dict()
            row["l1_gib"] = cap_gib
            row["l1_blocks"] = cfg.l1_capacity_blocks
            row["policy"] = pol
            rows.append(row)
    return rows
