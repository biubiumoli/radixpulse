"""Physical hardware constants, RSI-010 validation, canonical prefix addressing, and trace JSONL I/O."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# Reference architectures (BF16 KV cache geometries)
QWEN25_32B_NUM_LAYERS = 64
QWEN25_32B_NUM_KV_HEADS = 8
QWEN25_32B_HEAD_DIM = 128
QWEN25_32B_KV_DTYPE_BYTES = 2
QWEN25_32B_KV_BYTES_PER_TOKEN = (
    2 * QWEN25_32B_NUM_LAYERS * QWEN25_32B_NUM_KV_HEADS * QWEN25_32B_HEAD_DIM * QWEN25_32B_KV_DTYPE_BYTES
)  # 262_144 bytes/token (256 KiB/token)

# Qwen2.5-7B-Instruct BF16: 28L x 4 GQA KV heads x 128d x 2B x 2 (K+V) = 57,344 bytes/token (56 KiB/token)
QWEN25_7B_KV_BYTES_PER_TOKEN = 2 * 28 * 4 * 128 * 2

# MLA-style light-KV / high-recompute geometry (e.g. DeepSeek-V2 latent 576d x 60L x 2B = 69,120 bytes/token)
MLA_LIGHT_KV_BYTES_PER_TOKEN = 60 * 576 * 2

GIB = 1024**3

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "LLM_STEP",
        "TOOL_CALL_EMIT",
        "PREFETCH_HINT",
        "SUBAGENT_FANOUT",
        "BRANCH_PRUNED",
        "SESSION_COMPLETE",
    }
)

VALID_PHASES: frozenset[str] = frozenset(
    {
        "INIT_SYSTEM",
        "REASONING_STEP",
        "TOOL_WAIT_RESUME",
        "SUBAGENT_TASK",
        "SPECULATIVE_BRANCH",
        "SYNTHESIS",
    }
)

PRODUCTION_REGIMES: tuple[str, ...] = (
    "multi_turn_tool_loop",
    "fanout_subagent_tree",
    "rag_shared_corpus",
    "speculative_branch_prune",
    "mixed_production_diurnal",
)

PATHOLOGICAL_REGIME: str = "zero_sharing_random"
ALL_REGIMES: tuple[str, ...] = PRODUCTION_REGIMES + (PATHOLOGICAL_REGIME,)


def validate_int(name: str, value: Any, *, min_value: int = 0) -> int:
    """Strictly validate an integer parameter (rejecting booleans and non-ints)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(value).__name__}: {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def validate_float(
    name: str,
    value: Any,
    *,
    min_value: float = 0.0,
    strict_positive: bool = False,
) -> float:
    """Strictly validate a finite numeric parameter (rejecting bool, NaN, Inf, out-of-range)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool), got {type(value).__name__}: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_positive:
        if not (fval > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {fval}")
    else:
        if fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    return fval


def _validate_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _validate_str_list(name: str, value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of non-empty strings, got {type(value).__name__}")
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{name}[{idx}] must be a non-empty str, got {item!r}")
        result.append(item)
    return result


def compute_prefix_keys(block_ids: Sequence[str], parent_prefix_key: str = "ROOT") -> list[str]:
    """Compute canonical SHA-256 chained prefix keys preserving Transformer KV causality.

    Two requests share block i if and only if their entire preceding block sequence
    block_ids[0..i] (and parent_prefix_key) is identical.
    """
    _validate_nonempty_str("parent_prefix_key", parent_prefix_key)
    prev = parent_prefix_key
    keys: list[str] = []
    for idx, chunk_id in enumerate(block_ids):
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"block_ids[{idx}] must be a non-empty str, got {chunk_id!r}")
        digest = hashlib.sha256(f"{prev}|{chunk_id}".encode("utf-8")).hexdigest()[:20]
        keys.append(digest)
        prev = digest
    return keys


@dataclass(frozen=True)
class HardwareConfig:
    """Physically grounded 3-tier KV-cache hardware profile (L1 HBM -> L2 DRAM -> L3 NVMe)."""

    block_size_tokens: int = 16
    kv_bytes_per_token: int = QWEN25_32B_KV_BYTES_PER_TOKEN  # 262_144 bytes/token
    l1_hbm_capacity_bytes: int = 8 * GIB
    l2_dram_capacity_bytes: int = 16 * GIB
    l3_ssd_capacity_bytes: int = 256 * GIB
    l2_pcie_bw_bytes_per_s: float = 32e9
    l3_nvme_bw_bytes_per_s: float = 6e9
    l2_access_overhead_ms: float = 0.35
    l3_access_overhead_ms: float = 1.80
    prefill_tokens_per_s: float = 12_000.0
    base_decode_step_ms: float = 12.0
    prefill_recompute_multiplier: float = 1.0
    chunked_prefill_overlap: bool = False
    engine_overhead_ms: float = 0.0

    def __post_init__(self) -> None:
        bs = validate_int("block_size_tokens", self.block_size_tokens, min_value=1)
        bpt = validate_int("kv_bytes_per_token", self.kv_bytes_per_token, min_value=1)
        bpb = bs * bpt
        validate_int("l1_hbm_capacity_bytes", self.l1_hbm_capacity_bytes, min_value=bpb)
        validate_int("l2_dram_capacity_bytes", self.l2_dram_capacity_bytes, min_value=0)
        validate_int("l3_ssd_capacity_bytes", self.l3_ssd_capacity_bytes, min_value=0)
        object.__setattr__(
            self,
            "l2_pcie_bw_bytes_per_s",
            validate_float("l2_pcie_bw_bytes_per_s", self.l2_pcie_bw_bytes_per_s, strict_positive=True),
        )
        object.__setattr__(
            self,
            "l3_nvme_bw_bytes_per_s",
            validate_float("l3_nvme_bw_bytes_per_s", self.l3_nvme_bw_bytes_per_s, strict_positive=True),
        )
        object.__setattr__(
            self,
            "l2_access_overhead_ms",
            validate_float("l2_access_overhead_ms", self.l2_access_overhead_ms, min_value=0.0),
        )
        object.__setattr__(
            self,
            "l3_access_overhead_ms",
            validate_float("l3_access_overhead_ms", self.l3_access_overhead_ms, min_value=0.0),
        )
        object.__setattr__(
            self,
            "prefill_tokens_per_s",
            validate_float("prefill_tokens_per_s", self.prefill_tokens_per_s, strict_positive=True),
        )
        object.__setattr__(
            self,
            "base_decode_step_ms",
            validate_float("base_decode_step_ms", self.base_decode_step_ms, min_value=0.0),
        )
        object.__setattr__(
            self,
            "prefill_recompute_multiplier",
            validate_float(
                "prefill_recompute_multiplier",
                self.prefill_recompute_multiplier,
                strict_positive=True,
            ),
        )
        if not isinstance(self.chunked_prefill_overlap, bool):
            raise ValueError(
                f"chunked_prefill_overlap must be a bool, got {type(self.chunked_prefill_overlap).__name__}"
            )
        object.__setattr__(
            self,
            "engine_overhead_ms",
            validate_float("engine_overhead_ms", self.engine_overhead_ms, min_value=0.0),
        )

    @property
    def kv_bytes_per_block(self) -> int:
        return self.block_size_tokens * self.kv_bytes_per_token

    @property
    def l1_capacity_blocks(self) -> int:
        return self.l1_hbm_capacity_bytes // self.kv_bytes_per_block

    @property
    def l2_capacity_blocks(self) -> int:
        return self.l2_dram_capacity_bytes // self.kv_bytes_per_block

    @property
    def l3_capacity_blocks(self) -> int:
        return self.l3_ssd_capacity_bytes // self.kv_bytes_per_block

    def block_l2_fetch_ms(self, num_blocks: int = 1, *, include_overhead: bool = True) -> float:
        xfer = ((num_blocks * self.kv_bytes_per_block) / self.l2_pcie_bw_bytes_per_s) * 1000.0
        return (self.l2_access_overhead_ms if include_overhead and num_blocks > 0 else 0.0) + xfer

    def block_l3_fetch_ms(self, num_blocks: int = 1, *, include_overhead: bool = True) -> float:
        nvme = ((num_blocks * self.kv_bytes_per_block) / self.l3_nvme_bw_bytes_per_s) * 1000.0
        ov = self.l3_access_overhead_ms if include_overhead and num_blocks > 0 else 0.0
        return ov + nvme + self.block_l2_fetch_ms(num_blocks, include_overhead=include_overhead)

    def block_recompute_ms(self, num_blocks: int = 1) -> float:
        return ((num_blocks * self.block_size_tokens) / self.prefill_tokens_per_s) * 1000.0 * self.prefill_recompute_multiplier

    def l3_breakeven_bw_gb_s(self, *, include_overhead: bool = True) -> float:
        """Exact full 2-hop break-even L3 bandwidth (GB/s) where block_l3_fetch_ms == block_recompute_ms.

        Solves: l3_overhead_ms + (block_bytes / 1e9) / B * 1000 + block_l2_fetch_ms == block_recompute_ms.
        Returns math.inf if fixed overhead + L2 hop already equals or exceeds GPU recompute latency.
        """
        recomp_ms = self.block_recompute_ms(1)
        l2_ms = self.block_l2_fetch_ms(1, include_overhead=include_overhead)
        l3_ov_ms = self.l3_access_overhead_ms if include_overhead else 0.0
        remaining_ms = recomp_ms - l3_ov_ms - l2_ms
        if remaining_ms <= 0.0:
            return math.inf
        return ((self.kv_bytes_per_block / 1e9) * 1000.0) / remaining_ms

    def block_saved_ms(self, from_tier: str = "L3", *, include_overhead: bool = False) -> float:
        """Analytical per-block marginal latency saved: min(fetch_cost, recompute_cost)."""
        recomp = self.block_recompute_ms(1)
        if from_tier == "L2":
            fetch = self.block_l2_fetch_ms(1, include_overhead=include_overhead)
        elif from_tier == "L3":
            fetch = self.block_l3_fetch_ms(1, include_overhead=include_overhead)
        else:
            raise ValueError(f"Unknown tier for block_saved_ms: {from_tier!r}")
        return min(fetch, recomp)

    def tier_capacity_bytes(self, tier: str) -> int:
        if tier == "L1":
            return self.l1_hbm_capacity_bytes
        if tier == "L2":
            return self.l2_dram_capacity_bytes
        if tier == "L3":
            return self.l3_ssd_capacity_bytes
        raise ValueError(f"Unknown tier: {tier!r}")

    def tier_capacity_blocks(self, tier: str) -> int:
        if tier == "L1":
            return self.l1_capacity_blocks
        if tier == "L2":
            return self.l2_capacity_blocks
        if tier == "L3":
            return self.l3_capacity_blocks
        raise ValueError(f"Unknown tier: {tier!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_size_tokens": self.block_size_tokens,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_bytes_per_block": self.kv_bytes_per_block,
            "l1_hbm_capacity_bytes": self.l1_hbm_capacity_bytes,
            "l2_dram_capacity_bytes": self.l2_dram_capacity_bytes,
            "l3_ssd_capacity_bytes": self.l3_ssd_capacity_bytes,
            "l2_pcie_bw_bytes_per_s": self.l2_pcie_bw_bytes_per_s,
            "l3_nvme_bw_bytes_per_s": self.l3_nvme_bw_bytes_per_s,
            "l2_access_overhead_ms": self.l2_access_overhead_ms,
            "l3_access_overhead_ms": self.l3_access_overhead_ms,
            "prefill_tokens_per_s": self.prefill_tokens_per_s,
            "base_decode_step_ms": self.base_decode_step_ms,
            "prefill_recompute_multiplier": self.prefill_recompute_multiplier,
            "chunked_prefill_overlap": self.chunked_prefill_overlap,
            "engine_overhead_ms": self.engine_overhead_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareConfig:
        allowed = {
            "block_size_tokens",
            "kv_bytes_per_token",
            "l1_hbm_capacity_bytes",
            "l2_dram_capacity_bytes",
            "l3_ssd_capacity_bytes",
            "l2_pcie_bw_bytes_per_s",
            "l3_nvme_bw_bytes_per_s",
            "l2_access_overhead_ms",
            "l3_access_overhead_ms",
            "prefill_tokens_per_s",
            "base_decode_step_ms",
            "prefill_recompute_multiplier",
            "chunked_prefill_overlap",
            "engine_overhead_ms",
        }
        kwargs = {k: data[k] for k in allowed if k in data}
        return cls(**kwargs)


MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen25_32b_bf16": {
        "display_name": "Qwen2.5-32B-Instruct BF16 (GQA 64L×8KV)",
        "kv_bytes_per_token": QWEN25_32B_KV_BYTES_PER_TOKEN,
        "prefill_tokens_per_s": 12_000.0,
        "base_decode_step_ms": 12.0,
        "prefill_recompute_multiplier": 1.0,
    },
    "qwen25_7b_bf16": {
        "display_name": "Qwen2.5-7B-Instruct BF16 (GQA 28L×4KV)",
        "kv_bytes_per_token": QWEN25_7B_KV_BYTES_PER_TOKEN,
        "prefill_tokens_per_s": 26_000.0,
        "base_decode_step_ms": 6.5,
        "prefill_recompute_multiplier": 1.0,
    },
    "mla_light_kv_high_recompute": {
        "display_name": "MLA Light-KV High-Recompute (60L×576 Latent)",
        "kv_bytes_per_token": MLA_LIGHT_KV_BYTES_PER_TOKEN,
        "prefill_tokens_per_s": 16_000.0,
        "base_decode_step_ms": 10.0,
        "prefill_recompute_multiplier": 1.65,
    },
}


def make_model_hardware_config(
    profile_name: str,
    *,
    l1_blocks: int = 2048,
    l2_blocks: int = 4096,
    l3_blocks: int = 65536,
    l1_gib: float | None = None,
    l2_gib: float | None = None,
    l3_gib: float | None = None,
    **overrides: Any,
) -> HardwareConfig:
    """Build a physically consistent HardwareConfig for any named model geometry (iso-token or fixed-GiB)."""
    if profile_name not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile_name!r}; expected one of {sorted(MODEL_PROFILES)}")
    spec = MODEL_PROFILES[profile_name]
    bs = int(overrides.get("block_size_tokens", 16))
    bpb = bs * int(spec["kv_bytes_per_token"])
    l1_bytes = int(round(l1_gib * GIB)) if l1_gib is not None else l1_blocks * bpb
    l2_bytes = int(round(l2_gib * GIB)) if l2_gib is not None else l2_blocks * bpb
    l3_bytes = int(round(l3_gib * GIB)) if l3_gib is not None else l3_blocks * bpb
    kwargs: dict[str, Any] = {
        "block_size_tokens": bs,
        "kv_bytes_per_token": spec["kv_bytes_per_token"],
        "l1_hbm_capacity_bytes": max(bpb, l1_bytes),
        "l2_dram_capacity_bytes": max(0, l2_bytes),
        "l3_ssd_capacity_bytes": max(0, l3_bytes),
        "prefill_tokens_per_s": spec["prefill_tokens_per_s"],
        "base_decode_step_ms": spec["base_decode_step_ms"],
        "prefill_recompute_multiplier": spec["prefill_recompute_multiplier"],
    }
    kwargs.update(overrides)
    return HardwareConfig(**kwargs)


@dataclass(frozen=True)
class SignalNoiseConfig:
    """Causal lifecycle-signal imperfection profile (delay / drop) for robustness evaluation."""

    tool_emit_delay_ms: float = 0.0
    branch_pruned_drop_prob: float = 0.0
    prefetch_hint_delay_ms: float = 0.0
    prefetch_hint_drop_prob: float = 0.0
    global_hook_drop_prob: float = 0.0
    seed: int = 2027

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tool_emit_delay_ms",
            validate_float("tool_emit_delay_ms", self.tool_emit_delay_ms, min_value=0.0),
        )
        bp = validate_float("branch_pruned_drop_prob", self.branch_pruned_drop_prob, min_value=0.0)
        if bp > 1.0:
            raise ValueError(f"branch_pruned_drop_prob must be <= 1.0, got {bp}")
        object.__setattr__(self, "branch_pruned_drop_prob", bp)

        object.__setattr__(
            self,
            "prefetch_hint_delay_ms",
            validate_float("prefetch_hint_delay_ms", self.prefetch_hint_delay_ms, min_value=0.0),
        )
        pf = validate_float("prefetch_hint_drop_prob", self.prefetch_hint_drop_prob, min_value=0.0)
        if pf > 1.0:
            raise ValueError(f"prefetch_hint_drop_prob must be <= 1.0, got {pf}")
        object.__setattr__(self, "prefetch_hint_drop_prob", pf)

        gh = validate_float("global_hook_drop_prob", self.global_hook_drop_prob, min_value=0.0)
        if gh > 1.0:
            raise ValueError(f"global_hook_drop_prob must be <= 1.0, got {gh}")
        object.__setattr__(self, "global_hook_drop_prob", gh)
        validate_int("seed", self.seed, min_value=0)

    @property
    def is_ideal(self) -> bool:
        return (
            self.tool_emit_delay_ms == 0.0
            and self.branch_pruned_drop_prob == 0.0
            and self.prefetch_hint_delay_ms == 0.0
            and self.prefetch_hint_drop_prob == 0.0
            and self.global_hook_drop_prob == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_emit_delay_ms": self.tool_emit_delay_ms,
            "branch_pruned_drop_prob": self.branch_pruned_drop_prob,
            "prefetch_hint_delay_ms": self.prefetch_hint_delay_ms,
            "prefetch_hint_drop_prob": self.prefetch_hint_drop_prob,
            "global_hook_drop_prob": self.global_hook_drop_prob,
            "seed": self.seed,
        }


@dataclass
class TraceEvent:
    """Single strictly causal agentic KV-cache workload event."""

    event_id: str
    timestamp_ms: float
    event_type: str
    regime: str
    session_id: str
    parent_session_id: str | None = None
    branch_id: str = "main"
    phase: str = "REASONING_STEP"
    prompt_tokens: int = 0
    output_tokens: int = 0
    block_ids: list[str] = field(default_factory=list)
    output_block_ids: list[str] = field(default_factory=list)
    expected_tool_wait_ms: float = 0.0
    fanout_width: int = 0
    lead_time_ms: float = 0.0
    priority: int = 0
    ttl_ms: float | None = None

    def __post_init__(self) -> None:
        self.event_id = _validate_nonempty_str("event_id", self.event_id)
        self.timestamp_ms = validate_float("timestamp_ms", self.timestamp_ms, min_value=0.0)
        self.event_type = _validate_nonempty_str("event_type", self.event_type)
        if self.event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type {self.event_type!r}; expected one of {sorted(VALID_EVENT_TYPES)}")
        self.regime = _validate_nonempty_str("regime", self.regime)
        self.session_id = _validate_nonempty_str("session_id", self.session_id)
        if self.parent_session_id is not None:
            self.parent_session_id = _validate_nonempty_str("parent_session_id", self.parent_session_id)
        self.branch_id = _validate_nonempty_str("branch_id", self.branch_id)
        self.phase = _validate_nonempty_str("phase", self.phase)
        if self.phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase {self.phase!r}; expected one of {sorted(VALID_PHASES)}")
        self.prompt_tokens = validate_int("prompt_tokens", self.prompt_tokens, min_value=0)
        self.output_tokens = validate_int("output_tokens", self.output_tokens, min_value=0)
        self.block_ids = _validate_str_list("block_ids", self.block_ids)
        self.output_block_ids = _validate_str_list("output_block_ids", self.output_block_ids)
        self.expected_tool_wait_ms = validate_float(
            "expected_tool_wait_ms", self.expected_tool_wait_ms, min_value=0.0
        )
        self.fanout_width = validate_int("fanout_width", self.fanout_width, min_value=0)
        self.lead_time_ms = validate_float("lead_time_ms", self.lead_time_ms, min_value=0.0)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError(f"priority must be an int (not bool), got {type(self.priority).__name__}: {self.priority!r}")
        if self.ttl_ms is not None:
            self.ttl_ms = validate_float("ttl_ms", self.ttl_ms, strict_positive=True)

        if self.event_type == "LLM_STEP":
            if self.prompt_tokens < 1:
                raise ValueError(f"LLM_STEP event {self.event_id} requires prompt_tokens >= 1")
            if not self.block_ids:
                raise ValueError(f"LLM_STEP event {self.event_id} requires non-empty block_ids")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event_id": self.event_id,
            "timestamp_ms": self.timestamp_ms,
            "event_type": self.event_type,
            "regime": self.regime,
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "branch_id": self.branch_id,
            "phase": self.phase,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "block_ids": list(self.block_ids),
            "output_block_ids": list(self.output_block_ids),
            "expected_tool_wait_ms": self.expected_tool_wait_ms,
            "fanout_width": self.fanout_width,
            "lead_time_ms": self.lead_time_ms,
        }
        if self.priority != 0:
            payload["priority"] = self.priority
        if self.ttl_ms is not None:
            payload["ttl_ms"] = self.ttl_ms
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceEvent:
        if not isinstance(data, Mapping):
            raise ValueError(f"TraceEvent payload must be a JSON object, got {type(data).__name__}")
        required = ("event_id", "timestamp_ms", "event_type", "regime", "session_id")
        for req in required:
            if req not in data:
                raise ValueError(f"Missing required TraceEvent field: {req!r}")
        return cls(
            event_id=data["event_id"],
            timestamp_ms=data["timestamp_ms"],
            event_type=data["event_type"],
            regime=data["regime"],
            session_id=data["session_id"],
            parent_session_id=data.get("parent_session_id", None),
            branch_id=data.get("branch_id", "main"),
            phase=data.get("phase", "REASONING_STEP"),
            prompt_tokens=data.get("prompt_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            block_ids=data.get("block_ids", []),
            output_block_ids=data.get("output_block_ids", []),
            expected_tool_wait_ms=data.get("expected_tool_wait_ms", 0.0),
            fanout_width=data.get("fanout_width", 0),
            lead_time_ms=data.get("lead_time_ms", 0.0),
            priority=data.get("priority", 0),
            ttl_ms=data.get("ttl_ms", None),
        )


def validate_trace_events(events: Sequence[TraceEvent]) -> list[TraceEvent]:
    """Validate that a sequence of TraceEvents has strictly non-decreasing timestamps."""
    validated: list[TraceEvent] = []
    prev_ts: float = -1.0
    for idx, evt in enumerate(events):
        if not isinstance(evt, TraceEvent):
            raise ValueError(f"events[{idx}] must be a TraceEvent, got {type(evt).__name__}")
        if idx > 0 and evt.timestamp_ms < prev_ts:
            raise ValueError(
                f"Non-monotonic trace timestamp at index {idx} ({evt.event_id}): "
                f"{evt.timestamp_ms} < previous {prev_ts}"
            )
        prev_ts = evt.timestamp_ms
        validated.append(evt)
    return validated


def save_trace_jsonl(events: Sequence[TraceEvent], path: str | Path) -> Path:
    """Validate and serialize a trace to deterministic UTF-8 JSONL."""
    validated = validate_trace_events(events)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for evt in validated:
            fh.write(json.dumps(evt.to_dict(), separators=(",", ":")) + "\n")
    return out_path


def load_trace_jsonl(path: str | Path) -> list[TraceEvent]:
    """Load and strictly validate a trace from a UTF-8 JSONL file."""
    in_path = Path(path)
    events: list[TraceEvent] = []
    prev_ts: float = -1.0
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {in_path.name}: {exc}") from exc
            evt = TraceEvent.from_dict(payload)
            if events and evt.timestamp_ms < prev_ts:
                raise ValueError(
                    f"Non-monotonic trace timestamp on line {line_no} ({evt.event_id}): "
                    f"{evt.timestamp_ms} < previous {prev_ts}"
                )
            prev_ts = evt.timestamp_ms
            events.append(evt)
    return events
