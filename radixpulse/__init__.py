"""RadixPulse: Deterministic Agentic KV-Cache Trace Corpus, Replayer & 3-Tier Simulator."""

from .benchmark import run_benchmark_suite
from .policies import (
    POLICY_NAMES,
    CachePolicy,
    FIFOPolicy,
    LFUPolicy,
    LRUPolicy,
    PhaseGuardKVPolicy,
    RadixLRUPolicy,
    S3FIFOPrefixPolicy,
    create_policy,
)
from .schema import (
    ALL_REGIMES,
    GIB,
    PATHOLOGICAL_REGIME,
    PRODUCTION_REGIMES,
    VALID_EVENT_TYPES,
    VALID_PHASES,
    HardwareConfig,
    TraceEvent,
    compute_prefix_keys,
    load_trace_jsonl,
    save_trace_jsonl,
    validate_trace_events,
)
from .simulator import (
    BlockRecord,
    KVCacheSimulator,
    SimulationResult,
    StepRecord,
    TimelineFrame,
    simulate_trace,
)
from .traces import generate_all_traces, generate_regime_trace, write_all_traces

__version__ = "1.0.0"

__all__ = [
    "ALL_REGIMES",
    "BlockRecord",
    "CachePolicy",
    "FIFOPolicy",
    "GIB",
    "HardwareConfig",
    "KVCacheSimulator",
    "LFUPolicy",
    "LRUPolicy",
    "PATHOLOGICAL_REGIME",
    "POLICY_NAMES",
    "PRODUCTION_REGIMES",
    "PhaseGuardKVPolicy",
    "RadixLRUPolicy",
    "S3FIFOPrefixPolicy",
    "SimulationResult",
    "StepRecord",
    "TimelineFrame",
    "TraceEvent",
    "VALID_EVENT_TYPES",
    "VALID_PHASES",
    "__version__",
    "compute_prefix_keys",
    "create_policy",
    "generate_all_traces",
    "generate_regime_trace",
    "load_trace_jsonl",
    "run_benchmark_suite",
    "save_trace_jsonl",
    "simulate_trace",
    "validate_trace_events",
    "write_all_traces",
]
