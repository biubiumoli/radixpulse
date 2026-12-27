"""Open-format trace adapters for Mooncake FAST'25 / SGLang JSONL and vLLM / BurstGPT CSV.

Strictly non-fabricating defaults:
- Missing/partial Mooncake hash_ids generate request-unique tail blocks (zero fake cross-request sharing).
- BurstGPT CSV defaults to shared_system_blocks=0 and inherit_session_history=False (no synthetic prefix
  sharing unless explicitly opted in), and preserves original token counts & truncation telemetry.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .schema import (
    TraceEvent,
    validate_float,
    validate_int,
    validate_trace_events,
)

DEFAULT_BLOCK_SIZE_TOKENS = 16
DEFAULT_MOONCAKE_CHUNK_TOKENS = 512
MAX_SAFE_REQUEST_BLOCKS = 496


@dataclass(frozen=True)
class AdapterMetadata:
    """Explicit ingestion & truncation accounting metadata for open-format traces."""

    source_format: str
    num_requests: int
    raw_input_tokens: int
    raw_output_tokens: int
    effective_prompt_tokens: int
    effective_output_tokens: int
    truncated_requests: int
    truncated_blocks: int
    synthetic_sharing_mode: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "num_requests": self.num_requests,
            "raw_input_tokens": self.raw_input_tokens,
            "raw_output_tokens": self.raw_output_tokens,
            "effective_prompt_tokens": self.effective_prompt_tokens,
            "effective_output_tokens": self.effective_output_tokens,
            "truncated_requests": self.truncated_requests,
            "truncated_blocks": self.truncated_blocks,
            "synthetic_sharing_mode": self.synthetic_sharing_mode,
        }


def _expand_hash_ids_to_blocks(
    hash_ids: Sequence[Any],
    input_length: int,
    *,
    request_uid: str,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
    chunk_tokens: int = DEFAULT_MOONCAKE_CHUNK_TOKENS,
    max_request_blocks: int = MAX_SAFE_REQUEST_BLOCKS,
) -> tuple[list[str], int, int]:
    """Expand Mooncake/SGLang coarse hash_ids into exact block_size_tokens block IDs.

    Returns (block_ids, effective_prompt_tokens, truncated_blocks).
    Any unhashed tail blocks beyond `hash_ids` are strictly request-unique via `request_uid`
    so unrelated requests NEVER collide on missing hash_ids.
    """
    validate_int("input_length", input_length, min_value=1)
    validate_int("block_size_tokens", block_size_tokens, min_value=1)
    validate_int("chunk_tokens", chunk_tokens, min_value=block_size_tokens)
    validate_int("max_request_blocks", max_request_blocks, min_value=1)
    if not request_uid:
        raise ValueError("request_uid must be non-empty")

    raw_blocks = max(1, math.ceil(input_length / block_size_tokens))
    target_blocks = min(raw_blocks, max_request_blocks)
    truncated_blocks = max(0, raw_blocks - target_blocks)
    sub_per_chunk = max(1, chunk_tokens // block_size_tokens)

    blocks: list[str] = []
    for h_idx, raw_hid in enumerate(hash_ids):
        hid_str = str(raw_hid).strip()
        if not hid_str:
            raise ValueError(f"Empty hash_id at index {h_idx}")
        for sub_i in range(sub_per_chunk):
            if len(blocks) >= target_blocks:
                break
            blocks.append(f"mc_h{hid_str}_s{sub_i:02d}")
        if len(blocks) >= target_blocks:
            break

    # P1-03 FIX: Unknown tail blocks are strictly request-unique (NEVER shared across requests!)
    tail_idx = 0
    while len(blocks) < target_blocks:
        blocks.append(f"mc_tail_{request_uid}_{tail_idx:04d}")
        tail_idx += 1

    eff_prompt_tokens = min(input_length, target_blocks * block_size_tokens)
    return blocks, eff_prompt_tokens, truncated_blocks


def load_mooncake_jsonl_with_metadata(
    path: str | Path,
    *,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
    chunk_tokens: int = DEFAULT_MOONCAKE_CHUNK_TOKENS,
    regime: str = "mooncake_open_trace",
    max_request_blocks: int = MAX_SAFE_REQUEST_BLOCKS,
) -> tuple[list[TraceEvent], AdapterMetadata]:
    """Load Mooncake FAST'25 / SGLang bench_serving JSONL traces with explicit truncation metadata."""
    in_path = Path(path)
    raw_rows: list[tuple[float, int, dict[str, Any]]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid Mooncake JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Mooncake record on line {line_no} must be a JSON object")
            if "timestamp" not in obj or "input_length" not in obj:
                raise ValueError(f"Mooncake record on line {line_no} missing 'timestamp' or 'input_length'")
            ts = validate_float("timestamp", obj["timestamp"], min_value=0.0)
            in_len = validate_int("input_length", obj["input_length"], min_value=1)
            out_len = validate_int("output_length", obj.get("output_length", 16), min_value=0)
            hash_ids = obj.get("hash_ids", [])
            if not isinstance(hash_ids, list):
                raise ValueError(f"Mooncake record on line {line_no}: 'hash_ids' must be a list")
            raw_rows.append((ts, line_no, {"in_len": in_len, "out_len": out_len, "hash_ids": hash_ids, "meta": obj}))

    raw_rows.sort(key=lambda r: (r[0], r[1]))
    events: list[TraceEvent] = []
    raw_in_total = 0
    raw_out_total = 0
    eff_in_total = 0
    eff_out_total = 0
    trunc_reqs = 0
    trunc_blks = 0

    for idx, (ts, line_no, info) in enumerate(raw_rows, start=1):
        meta = info["meta"]
        raw_in_total += info["in_len"]
        raw_out_total += info["out_len"]
        raw_out_blocks = max(1, math.ceil(info["out_len"] / block_size_tokens)) if info["out_len"] > 0 else 0
        out_blocks_n = min(32, raw_out_blocks)
        out_trunc = max(0, raw_out_blocks - out_blocks_n)
        prompt_cap = max(1, max_request_blocks - out_blocks_n)
        req_uid = f"r{idx:06d}_l{line_no}"
        block_ids, eff_prompt_tokens, p_trunc = _expand_hash_ids_to_blocks(
            info["hash_ids"],
            info["in_len"],
            request_uid=req_uid,
            block_size_tokens=block_size_tokens,
            chunk_tokens=chunk_tokens,
            max_request_blocks=prompt_cap,
        )
        if p_trunc > 0 or out_trunc > 0:
            trunc_reqs += 1
            trunc_blks += p_trunc + out_trunc

        sid = str(meta.get("session_id") or f"mc_req_{idx:05d}")
        bid = str(meta.get("branch_id") or "main")
        out_block_ids = [f"{sid}_o{idx:05d}_{i:02d}" for i in range(out_blocks_n)]
        eff_out_toks = out_blocks_n * block_size_tokens
        eff_in_total += eff_prompt_tokens
        eff_out_total += eff_out_toks

        events.append(
            TraceEvent(
                event_id=f"mc_{idx:06d}",
                timestamp_ms=round(ts, 3),
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=meta.get("parent_session_id"),
                branch_id=bid,
                phase=str(meta.get("phase") or "REASONING_STEP"),
                prompt_tokens=eff_prompt_tokens,
                output_tokens=eff_out_toks,
                block_ids=block_ids,
                output_block_ids=out_block_ids,
            )
        )

    validated = validate_trace_events(events)
    adapter_meta = AdapterMetadata(
        source_format="mooncake_fast25_jsonl",
        num_requests=len(validated),
        raw_input_tokens=raw_in_total,
        raw_output_tokens=raw_out_total,
        effective_prompt_tokens=eff_in_total,
        effective_output_tokens=eff_out_total,
        truncated_requests=trunc_reqs,
        truncated_blocks=trunc_blks,
        synthetic_sharing_mode=False,
    )
    return validated, adapter_meta


def load_mooncake_jsonl(
    path: str | Path,
    *,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
    chunk_tokens: int = DEFAULT_MOONCAKE_CHUNK_TOKENS,
    regime: str = "mooncake_open_trace",
    max_request_blocks: int = MAX_SAFE_REQUEST_BLOCKS,
) -> list[TraceEvent]:
    """Load Mooncake FAST'25 / SGLang bench_serving JSONL traces into validated RadixPulse TraceEvents."""
    events, _ = load_mooncake_jsonl_with_metadata(
        path,
        block_size_tokens=block_size_tokens,
        chunk_tokens=chunk_tokens,
        regime=regime,
        max_request_blocks=max_request_blocks,
    )
    return events


def export_mooncake_jsonl(
    events: Sequence[TraceEvent],
    path: str | Path,
    *,
    chunk_tokens: int = DEFAULT_MOONCAKE_CHUNK_TOKENS,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
) -> Path:
    """Export RadixPulse LLM_STEP events into Mooncake FAST'25 / SGLang bench_serving JSONL format."""
    validated = validate_trace_events(events)
    validate_int("block_size_tokens", block_size_tokens, min_value=1)
    validate_int("chunk_tokens", chunk_tokens, min_value=block_size_tokens)
    blocks_per_chunk = max(1, chunk_tokens // block_size_tokens)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_id_map: dict[str, int] = {}
    next_id = 1

    with out_path.open("w", encoding="utf-8") as fh:
        for evt in validated:
            if evt.event_type != "LLM_STEP":
                continue
            hash_ids: list[int] = []
            prev_digest = "MC_ROOT"
            for start in range(0, len(evt.block_ids), blocks_per_chunk):
                chunk_slice = evt.block_ids[start : start + blocks_per_chunk]
                sig = hashlib.sha256(f"{prev_digest}|{'|'.join(chunk_slice)}".encode("utf-8")).hexdigest()[:24]
                if sig not in chunk_id_map:
                    chunk_id_map[sig] = next_id
                    next_id += 1
                hash_ids.append(chunk_id_map[sig])
                prev_digest = sig

            record = {
                "timestamp": int(round(evt.timestamp_ms)),
                "input_length": evt.prompt_tokens,
                "output_length": evt.output_tokens,
                "hash_ids": hash_ids,
                "session_id": evt.session_id,
                "branch_id": evt.branch_id,
                "phase": evt.phase,
            }
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    return out_path


def load_burstgpt_csv_with_metadata(
    path: str | Path,
    *,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
    regime: str = "vllm_burstgpt_trace",
    shared_system_blocks: int = 0,
    inherit_session_history: bool = False,
    max_request_blocks: int = MAX_SAFE_REQUEST_BLOCKS,
) -> tuple[list[TraceEvent], AdapterMetadata]:
    """Load vLLM / BurstGPT CSV traces into causal RadixPulse TraceEvents with explicit metadata.

    Conservative non-fabricating defaults (P1-04):
      - shared_system_blocks=0 (zero synthetic cross-session system prompt sharing unless opted in)
      - inherit_session_history=False (zero synthetic multi-turn prefix chaining unless opted in)
    Supports 'Conversation ID', 'Session ID', and 'session_id' columns (P2-02).
    """
    in_path = Path(path)
    validate_int("block_size_tokens", block_size_tokens, min_value=1)
    validate_int("shared_system_blocks", shared_system_blocks, min_value=0)
    validate_int("max_request_blocks", max_request_blocks, min_value=1)
    if not isinstance(inherit_session_history, bool):
        raise ValueError("inherit_session_history must be a bool")

    parsed_rows: list[tuple[float, int, dict[str, str]]] = []
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV trace file: {in_path.name}")
        for idx, row in enumerate(reader, start=1):
            ts_raw = row.get("Timestamp") or row.get("timestamp")
            req_raw = row.get("Request tokens") or row.get("prompt_tokens") or row.get("input_length")
            if ts_raw is None or req_raw is None:
                raise ValueError(f"CSV row {idx} missing Timestamp or Request tokens column")
            ts_sec = validate_float("Timestamp", float(ts_raw), min_value=0.0)
            parsed_rows.append((ts_sec * 1000.0, idx, row))

    parsed_rows.sort(key=lambda item: (item[0], item[1]))
    sys_prefix = [f"bgpt_sys_{i:04d}" for i in range(shared_system_blocks)]
    conv_history: dict[str, list[str]] = {}
    events: list[TraceEvent] = []

    raw_in_total = 0
    raw_out_total = 0
    eff_in_total = 0
    eff_out_total = 0
    trunc_reqs = 0
    trunc_blks = 0

    for idx, (ts_ms, row_no, row) in enumerate(parsed_rows, start=1):
        req_tok = validate_int(
            "Request tokens",
            int(float(row.get("Request tokens") or row.get("prompt_tokens") or row.get("input_length") or 0)),
            min_value=1,
        )
        resp_tok = validate_int(
            "Response tokens",
            int(float(row.get("Response tokens") or row.get("output_tokens") or row.get("output_length") or 0)),
            min_value=0,
        )
        # P2-02 FIX: Explicitly parse 'Session ID' alongside 'Conversation ID' and 'session_id'
        conv_id = (
            row.get("Conversation ID")
            or row.get("Session ID")
            or row.get("session_id")
            or ""
        ).strip()
        log_type = (row.get("Log Type") or "").strip()

        raw_in_total += req_tok
        raw_out_total += resp_tok

        raw_out_blocks = max(1, math.ceil(resp_tok / block_size_tokens)) if resp_tok > 0 else 0
        out_blocks_n = min(32, raw_out_blocks)
        out_trunc = max(0, raw_out_blocks - out_blocks_n)
        prompt_cap = max(1, max_request_blocks - out_blocks_n)
        raw_prompt_blocks = max(1, math.ceil(req_tok / block_size_tokens))
        target_blocks = min(prompt_cap, raw_prompt_blocks)
        p_trunc = max(0, raw_prompt_blocks - target_blocks)

        if p_trunc > 0 or out_trunc > 0:
            trunc_reqs += 1
            trunc_blks += p_trunc + out_trunc

        if conv_id:
            sid = f"conv_{conv_id}"
            if inherit_session_history:
                hist = list(conv_history.get(sid, sys_prefix[: min(len(sys_prefix), target_blocks)]))
                if len(hist) > target_blocks:
                    hist = hist[:target_blocks]
                elif len(hist) < target_blocks:
                    extra = target_blocks - len(hist)
                    hist.extend(f"{sid}_t{idx:05d}_p{i:04d}" for i in range(extra))
                block_ids = hist
                phase = "INIT_SYSTEM" if sid not in conv_history else "TOOL_WAIT_RESUME"
            else:
                sys_n = min(len(sys_prefix), target_blocks)
                block_ids = list(sys_prefix[:sys_n]) + [
                    f"{sid}_r{idx:05d}_p{i:04d}" for i in range(target_blocks - sys_n)
                ]
                phase = "INIT_SYSTEM"
        else:
            sid = f"bgpt_req_{idx:05d}"
            sys_n = (
                min(len(sys_prefix), target_blocks)
                if (shared_system_blocks > 0 and "conversation" in log_type.lower())
                else 0
            )
            block_ids = list(sys_prefix[:sys_n]) + [f"{sid}_p{i:04d}" for i in range(target_blocks - sys_n)]
            phase = "INIT_SYSTEM"

        out_block_ids = [f"{sid}_o{idx:05d}_{i:02d}" for i in range(out_blocks_n)]
        if conv_id and inherit_session_history:
            conv_history[sid] = (block_ids + out_block_ids)[:max_request_blocks]

        eff_p_toks = min(req_tok, len(block_ids) * block_size_tokens)
        eff_o_toks = out_blocks_n * block_size_tokens
        eff_in_total += eff_p_toks
        eff_out_total += eff_o_toks

        events.append(
            TraceEvent(
                event_id=f"bgpt_{idx:06d}",
                timestamp_ms=round(ts_ms, 3),
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                branch_id="main",
                phase=phase,
                prompt_tokens=eff_p_toks,
                output_tokens=eff_o_toks,
                block_ids=block_ids,
                output_block_ids=out_block_ids,
            )
        )

    validated = validate_trace_events(events)
    synthetic_mode = bool(shared_system_blocks > 0 or inherit_session_history)
    adapter_meta = AdapterMetadata(
        source_format="vllm_burstgpt_csv",
        num_requests=len(validated),
        raw_input_tokens=raw_in_total,
        raw_output_tokens=raw_out_total,
        effective_prompt_tokens=eff_in_total,
        effective_output_tokens=eff_out_total,
        truncated_requests=trunc_reqs,
        truncated_blocks=trunc_blks,
        synthetic_sharing_mode=synthetic_mode,
    )
    return validated, adapter_meta


def load_burstgpt_csv(
    path: str | Path,
    *,
    block_size_tokens: int = DEFAULT_BLOCK_SIZE_TOKENS,
    regime: str = "vllm_burstgpt_trace",
    shared_system_blocks: int = 0,
    inherit_session_history: bool = False,
    max_request_blocks: int = MAX_SAFE_REQUEST_BLOCKS,
) -> list[TraceEvent]:
    """Load vLLM / BurstGPT CSV traces with conservative non-fabricating defaults."""
    events, _ = load_burstgpt_csv_with_metadata(
        path,
        block_size_tokens=block_size_tokens,
        regime=regime,
        shared_system_blocks=shared_system_blocks,
        inherit_session_history=inherit_session_history,
        max_request_blocks=max_request_blocks,
    )
    return events


def detect_and_load_trace(
    path: str | Path,
    fmt: str = "auto",
    *,
    shared_system_blocks: int = 0,
    inherit_session_history: bool = False,
) -> list[TraceEvent]:
    """Load a trace file in RadixPulse JSONL, SGLang agentic-trace JSONL, Mooncake JSONL, or BurstGPT CSV."""
    from .schema import load_trace_jsonl
    from .sglang_trace import load_sglang_agentic_trace_jsonl, sglang_sessions_to_trace_events

    in_path = Path(path)
    chosen = fmt.lower().strip()
    if chosen == "auto":
        if in_path.suffix.lower() == ".csv":
            chosen = "burstgpt"
        elif in_path.suffix.lower() == ".json":
            sample = json.loads(in_path.read_text(encoding="utf-8"))
            if isinstance(sample, dict) and isinstance(sample.get("conversations"), list):
                chosen = "sglang-agentic"
            else:
                raise ValueError(f"Unrecognized .json trace format in {in_path.name}")
        else:
            with in_path.open("r", encoding="utf-8") as fh:
                first_line = next((ln.strip() for ln in fh if ln.strip()), "")
            if not first_line:
                return []
            sample = json.loads(first_line)
            if isinstance(sample, dict) and ("turns" in sample or "conversations" in sample or "messages" in sample):
                chosen = "sglang-agentic"
            elif isinstance(sample, dict) and "hash_ids" in sample and "input_length" in sample:
                chosen = "mooncake"
            else:
                chosen = "radixpulse"

    if chosen == "radixpulse":
        return load_trace_jsonl(in_path)
    if chosen in ("sglang-agentic", "sglang_agentic", "agentic-trace"):
        sessions = load_sglang_agentic_trace_jsonl(in_path)
        return sglang_sessions_to_trace_events(sessions)
    if chosen == "mooncake":
        return load_mooncake_jsonl(in_path)
    if chosen == "burstgpt":
        return load_burstgpt_csv(
            in_path,
            shared_system_blocks=shared_system_blocks,
            inherit_session_history=inherit_session_history,
        )
    raise ValueError(
        f"Unsupported trace format: {fmt!r} (expected auto, radixpulse, sglang-agentic, mooncake, burstgpt)"
    )
