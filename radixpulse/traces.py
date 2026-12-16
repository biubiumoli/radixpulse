"""Deterministic seeded generator for 5 production agentic regimes + 1 zero-sharing counterexample."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from .schema import (
    ALL_REGIMES,
    PATHOLOGICAL_REGIME,
    PRODUCTION_REGIMES,
    TraceEvent,
    save_trace_jsonl,
)

BLOCK_SIZE_TOKENS = 16
MAX_SAFE_REQUEST_BLOCKS = 496  # 7,936 tokens (<= 8,192 tokens = 2 GiB, fits cleanly even at 4 GiB L1)


def _make_blocks(prefix: str, count: int, start_idx: int = 0) -> list[str]:
    return [f"{prefix}_b{i:04d}" for i in range(start_idx, start_idx + count)]


def _noisy_tool_wait_prior(rng: random.Random, actual_wait_ms: float) -> float:
    """Return a strictly causal noisy prior estimate of tool latency (never exact future wait)."""
    factor = math.exp(rng.gauss(0.0, 0.35))
    prior = max(200.0, min(5500.0, round(actual_wait_ms * factor, 2)))
    if abs(prior - actual_wait_ms) < 5.0:
        prior = round(min(5500.0, actual_wait_ms * 1.18 + 11.0), 2)
    return prior


def _zipf_weights(n: int, s: float = 1.15) -> list[float]:
    return [1.0 / ((i + 1) ** s) for i in range(n)]


def _sample_zipf_indices(rng: random.Random, weights: list[float], k: int) -> list[int]:
    """Sample k distinct indices without replacement weighted by Zipf distribution."""
    pool = list(range(len(weights)))
    w = list(weights)
    chosen: list[int] = []
    for _ in range(min(k, len(pool))):
        total = sum(w)
        r = rng.random() * total
        acc = 0.0
        pick = len(pool) - 1
        for idx, weight in enumerate(w):
            acc += weight
            if r <= acc:
                pick = idx
                break
        chosen.append(pool.pop(pick))
        w.pop(pick)
    return chosen


def _finalize_events(raw_events: list[tuple[float, int, dict[str, Any]]]) -> list[TraceEvent]:
    """Sort causally by (timestamp_ms, tie_break) and assign canonical sequential event_ids."""
    raw_events.sort(key=lambda item: (item[0], item[1]))
    events: list[TraceEvent] = []
    for idx, (ts, _, payload) in enumerate(raw_events, start=1):
        events.append(
            TraceEvent(
                event_id=f"evt_{idx:06d}",
                timestamp_ms=round(ts, 3),
                **payload,
            )
        )
    return events


def _emit(
    raw: list[tuple[float, int, dict[str, Any]]],
    seq_counter: list[int],
    timestamp_ms: float,
    **kwargs: Any,
) -> None:
    seq_counter[0] += 1
    raw.append((float(timestamp_ms), seq_counter[0], kwargs))


def generate_multi_turn_tool_loop(seed: int = 2027) -> list[TraceEvent]:
    """Regime 1: 24 concurrent SWE-agent multi-turn tool sessions + background 1-turn scan traffic."""
    rng = random.Random(seed + 101)
    regime = "multi_turn_tool_loop"
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    sys_coding = _make_blocks("sys_coding_v1", 64)  # 1,024 tokens shared system prompt

    # 24 concurrent/staggered SWE-agent sessions (6-9 turns each) overlapping tightly
    num_sessions = 24
    for s_idx in range(num_sessions):
        sid = f"swe_{s_idx:03d}"
        t = rng.uniform(0.0, 5_500.0)
        num_turns = rng.randint(6, 9)
        task_init = _make_blocks(f"{sid}_task", rng.randint(24, 40))
        history: list[str] = list(sys_coding) + task_init

        for turn in range(num_turns):
            out_blocks_n = rng.randint(14, 22)
            if len(history) + out_blocks_n > MAX_SAFE_REQUEST_BLOCKS:
                break
            out_blocks = _make_blocks(f"{sid}_t{turn:02d}_out", out_blocks_n)
            phase = "INIT_SYSTEM" if turn == 0 else "TOOL_WAIT_RESUME"
            _emit(
                raw,
                seq,
                t,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase=phase,
                prompt_tokens=len(history) * BLOCK_SIZE_TOKENS,
                output_tokens=len(out_blocks) * BLOCK_SIZE_TOKENS,
                block_ids=list(history),
                output_block_ids=list(out_blocks),
            )
            history = history + out_blocks

            t_after_llm = t + rng.uniform(80.0, 170.0)
            is_last_turn = turn == num_turns - 1 or (len(history) + 52 > MAX_SAFE_REQUEST_BLOCKS)
            if not is_last_turn:
                actual_wait = rng.uniform(700.0, 4200.0)
                prior_wait = _noisy_tool_wait_prior(rng, actual_wait)
                _emit(
                    raw,
                    seq,
                    t_after_llm,
                    event_type="TOOL_CALL_EMIT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="REASONING_STEP",
                    block_ids=list(history),
                    expected_tool_wait_ms=prior_wait,
                )

                lead_ms = round(rng.uniform(22.0, 45.0), 2)
                t_prefetch = t_after_llm + actual_wait
                _emit(
                    raw,
                    seq,
                    t_prefetch,
                    event_type="PREFETCH_HINT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="TOOL_WAIT_RESUME",
                    block_ids=list(history),
                    lead_time_ms=lead_ms,
                )
                obs_n = rng.randint(28, 44)
                if len(history) + obs_n + 20 > MAX_SAFE_REQUEST_BLOCKS:
                    obs_n = max(8, MAX_SAFE_REQUEST_BLOCKS - len(history) - 22)
                history = history + _make_blocks(f"{sid}_t{turn:02d}_obs", obs_n)
                t = t_prefetch + lead_ms
            else:
                _emit(
                    raw,
                    seq,
                    t_after_llm + 15.0,
                    event_type="SESSION_COMPLETE",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="SYNTHESIS",
                )
                break

    # Continuous background 1-turn scan queries creating realistic L1 & L2 eviction pressure
    max_t = max(item[0] for item in raw) if raw else 24_000.0
    for q_idx in range(210):
        qid = f"scan_{q_idx:03d}"
        t_q = rng.uniform(150.0, max_t * 0.97)
        p_blocks = _make_blocks(f"{qid}_p", rng.randint(56, 84))  # 896-1,344 tok (~87-124 ms cold prefill)
        o_blocks = _make_blocks(f"{qid}_o", rng.randint(12, 18))
        _emit(
            raw,
            seq,
            t_q,
            event_type="LLM_STEP",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_blocks) * BLOCK_SIZE_TOKENS,
            output_tokens=len(o_blocks) * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
        _emit(
            raw,
            seq,
            t_q + rng.uniform(60.0, 120.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    return _finalize_events(raw)


def generate_fanout_subagent_tree(seed: int = 2027) -> list[TraceEvent]:
    """Regime 2: 14 multi-agent trees with shared 3-5K-token dossier trunks and 5-7 child subagents."""
    rng = random.Random(seed + 202)
    regime = "fanout_subagent_tree"
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    sys_orch = _make_blocks("sys_orchestrator_v1", 32)  # 512 tokens

    num_trees = 14
    for tree_idx in range(num_trees):
        pid = f"tree_{tree_idx:02d}_parent"
        # Overlapping bursts of 5-6 active trees across 0..9,500 ms
        t_start = (tree_idx // 5) * 3200.0 + rng.uniform(0.0, 1100.0)

        # Parent builds 3,328-4,864 token (208-304 block) dossier trunk across 2 ingest steps
        dossier_p1 = _make_blocks(f"{pid}_dos1", rng.randint(80, 108))
        p_prompt1 = list(sys_orch) + dossier_p1
        p_out1 = _make_blocks(f"{pid}_plan1", 12)
        _emit(
            raw,
            seq,
            t_start,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_prompt1) * BLOCK_SIZE_TOKENS,
            output_tokens=len(p_out1) * BLOCK_SIZE_TOKENS,
            block_ids=list(p_prompt1),
            output_block_ids=list(p_out1),
        )

        t_p2 = t_start + rng.uniform(160.0, 280.0)
        dossier_p2 = _make_blocks(f"{pid}_dos2", rng.randint(80, 112))
        p_prompt2 = p_prompt1 + p_out1 + dossier_p2
        p_out2 = _make_blocks(f"{pid}_plan2", 16)
        _emit(
            raw,
            seq,
            t_p2,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="REASONING_STEP",
            prompt_tokens=len(p_prompt2) * BLOCK_SIZE_TOKENS,
            output_tokens=len(p_out2) * BLOCK_SIZE_TOKENS,
            block_ids=list(p_prompt2),
            output_block_ids=list(p_out2),
        )

        trunk = p_prompt2 + p_out2  # 220-280 blocks (3,520-4,480 tokens)
        fanout_width = rng.randint(5, 7)
        t_fanout = t_p2 + rng.uniform(110.0, 190.0)
        _emit(
            raw,
            seq,
            t_fanout,
            event_type="SUBAGENT_FANOUT",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SUBAGENT_TASK",
            block_ids=list(trunk),
            fanout_width=fanout_width,
        )

        # Spawn 5-7 parallel/staggered child subagents sharing the entire parent trunk
        max_child_done = t_fanout
        for c_idx in range(fanout_width):
            cid = f"tree_{tree_idx:02d}_child_{c_idx:02d}"
            t_c = t_fanout + rng.uniform(50.0, 2600.0)
            c_task = _make_blocks(f"{cid}_task", rng.randint(44, 68))
            c_out1 = _make_blocks(f"{cid}_out1", rng.randint(14, 20))
            c_prompt1 = trunk + c_task
            _emit(
                raw,
                seq,
                t_c,
                event_type="LLM_STEP",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
                prompt_tokens=len(c_prompt1) * BLOCK_SIZE_TOKENS,
                output_tokens=len(c_out1) * BLOCK_SIZE_TOKENS,
                block_ids=list(c_prompt1),
                output_block_ids=list(c_out1),
            )
            c_hist = c_prompt1 + c_out1
            t_c_after1 = t_c + rng.uniform(80.0, 150.0)

            actual_wait = rng.uniform(600.0, 2200.0)
            _emit(
                raw,
                seq,
                t_c_after1,
                event_type="TOOL_CALL_EMIT",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
                block_ids=list(c_hist),
                expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
            )
            lead_ms = round(rng.uniform(22.0, 44.0), 2)
            t_c_pf = t_c_after1 + actual_wait
            _emit(
                raw,
                seq,
                t_c_pf,
                event_type="PREFETCH_HINT",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="TOOL_WAIT_RESUME",
                block_ids=list(c_hist),
                lead_time_ms=lead_ms,
            )
            c_obs_n = min(rng.randint(24, 40), MAX_SAFE_REQUEST_BLOCKS - len(c_hist) - 18)
            c_prompt2 = c_hist + _make_blocks(f"{cid}_obs", max(8, c_obs_n))
            c_out2 = _make_blocks(f"{cid}_out2", 16)
            t_c2 = t_c_pf + lead_ms
            _emit(
                raw,
                seq,
                t_c2,
                event_type="LLM_STEP",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
                prompt_tokens=len(c_prompt2) * BLOCK_SIZE_TOKENS,
                output_tokens=len(c_out2) * BLOCK_SIZE_TOKENS,
                block_ids=list(c_prompt2),
                output_block_ids=list(c_out2),
            )
            t_c_done = t_c2 + rng.uniform(70.0, 130.0)
            _emit(
                raw,
                seq,
                t_c_done,
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
            )
            if t_c_done > max_child_done:
                max_child_done = t_c_done

        # Parent synthesis turn reusing full parent trunk
        t_synth = max_child_done + rng.uniform(80.0, 220.0)
        synth_obs = _make_blocks(f"{pid}_synth_in", rng.randint(36, 56))
        synth_prompt = trunk + synth_obs
        synth_out = _make_blocks(f"{pid}_synth_out", 20)
        _emit(
            raw,
            seq,
            t_synth,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
            prompt_tokens=len(synth_prompt) * BLOCK_SIZE_TOKENS,
            output_tokens=len(synth_out) * BLOCK_SIZE_TOKENS,
            block_ids=list(synth_prompt),
            output_block_ids=list(synth_out),
        )
        _emit(
            raw,
            seq,
            t_synth + rng.uniform(90.0, 150.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    # Background single-turn cluster traffic adding realistic L1/L2 churn
    max_t = max(item[0] for item in raw) if raw else 16_000.0
    for q_idx in range(150):
        qid = f"bg_tree_q_{q_idx:03d}"
        t_q = rng.uniform(120.0, max_t * 0.97)
        p_blocks = _make_blocks(f"{qid}_p", rng.randint(56, 84))
        o_blocks = _make_blocks(f"{qid}_o", 16)
        _emit(
            raw,
            seq,
            t_q,
            event_type="LLM_STEP",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_blocks) * BLOCK_SIZE_TOKENS,
            output_tokens=len(o_blocks) * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
        _emit(
            raw,
            seq,
            t_q + rng.uniform(60.0, 110.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    return _finalize_events(raw)


def generate_rag_shared_corpus(seed: int = 2027) -> list[TraceEvent]:
    """Regime 3: 160 RAG queries over Zipf(s=1.15) 32-document corpus + 20% cold tail scans."""
    rng = random.Random(seed + 303)
    regime = "rag_shared_corpus"
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    sys_rag = _make_blocks("sys_rag_v1", 32)  # 512 tokens
    # 32 corpus chunks of 1,024-2,048 tokens (64-128 blocks)
    corpus_docs: list[list[str]] = [
        _make_blocks(f"corpus_doc_{d:02d}", rng.randint(64, 128)) for d in range(32)
    ]
    zipf_w = _zipf_weights(32, s=1.15)

    num_queries = 160
    cold_count = int(round(0.20 * num_queries))  # 32 cold tail scans (20%)
    is_cold_flags = [True] * cold_count + [False] * (num_queries - cold_count)
    rng.shuffle(is_cold_flags)

    for q_idx in range(num_queries):
        sid = f"rag_{q_idx:03d}"
        t = q_idx * 95.0 + rng.uniform(0.0, 80.0)

        if is_cold_flags[q_idx]:
            # Cold tail scan: unique uncached doc (1,024-1,664 tok) + query
            cold_doc = _make_blocks(f"{sid}_cold_doc", rng.randint(56, 88))
            cold_q = _make_blocks(f"{sid}_q", rng.randint(16, 28))
            prompt = list(sys_rag) + cold_doc + cold_q
            out = _make_blocks(f"{sid}_o", 16)
            _emit(
                raw,
                seq,
                t,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="INIT_SYSTEM",
                prompt_tokens=len(prompt) * BLOCK_SIZE_TOKENS,
                output_tokens=len(out) * BLOCK_SIZE_TOKENS,
                block_ids=prompt,
                output_block_ids=out,
            )
            _emit(
                raw,
                seq,
                t + rng.uniform(70.0, 130.0),
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="SYNTHESIS",
            )
            continue

        # Shared Zipf corpus query: draw 1-3 documents sorted canonically for prefix reuse
        num_docs = rng.choices([1, 2, 3], weights=[0.35, 0.45, 0.20], k=1)[0]
        doc_indices = sorted(_sample_zipf_indices(rng, zipf_w, num_docs))
        prompt: list[str] = list(sys_rag)
        for d_idx in doc_indices:
            doc_blocks = corpus_docs[d_idx]
            if len(prompt) + len(doc_blocks) + 64 <= MAX_SAFE_REQUEST_BLOCKS:
                prompt.extend(doc_blocks)
        user_q = _make_blocks(f"{sid}_u0", rng.randint(20, 32))
        prompt.extend(user_q)
        out0 = _make_blocks(f"{sid}_o0", rng.randint(12, 18))

        _emit(
            raw,
            seq,
            t,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(prompt) * BLOCK_SIZE_TOKENS,
            output_tokens=len(out0) * BLOCK_SIZE_TOKENS,
            block_ids=list(prompt),
            output_block_ids=list(out0),
        )
        hist = prompt + out0
        t_after0 = t + rng.uniform(70.0, 140.0)

        # 45% of warm RAG queries perform a multi-turn follow-up after tool/citation check
        if rng.random() < 0.45 and len(hist) + 56 <= MAX_SAFE_REQUEST_BLOCKS:
            actual_wait = rng.uniform(550.0, 2200.0)
            _emit(
                raw,
                seq,
                t_after0,
                event_type="TOOL_CALL_EMIT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="REASONING_STEP",
                block_ids=list(hist),
                expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
            )
            lead_ms = round(rng.uniform(22.0, 45.0), 2)
            t_pf = t_after0 + actual_wait
            _emit(
                raw,
                seq,
                t_pf,
                event_type="PREFETCH_HINT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="TOOL_WAIT_RESUME",
                block_ids=list(hist),
                lead_time_ms=lead_ms,
            )
            follow_prompt = hist + _make_blocks(f"{sid}_u1", rng.randint(20, 32))
            out1 = _make_blocks(f"{sid}_o1", 16)
            t1 = t_pf + lead_ms
            _emit(
                raw,
                seq,
                t1,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="TOOL_WAIT_RESUME",
                prompt_tokens=len(follow_prompt) * BLOCK_SIZE_TOKENS,
                output_tokens=len(out1) * BLOCK_SIZE_TOKENS,
                block_ids=list(follow_prompt),
                output_block_ids=list(out1),
            )
            _emit(
                raw,
                seq,
                t1 + rng.uniform(60.0, 120.0),
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="SYNTHESIS",
            )
        else:
            _emit(
                raw,
                seq,
                t_after0 + 10.0,
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="SYNTHESIS",
            )

    # Additional short background one-shot scans to push L2 into realistic contention
    max_t = max(item[0] for item in raw) if raw else 16_000.0
    for q_idx in range(60):
        qid = f"rag_bg_{q_idx:03d}"
        t_q = rng.uniform(150.0, max_t * 0.96)
        p_blocks = _make_blocks(f"{qid}_p", rng.randint(56, 84))
        o_blocks = _make_blocks(f"{qid}_o", 12)
        _emit(
            raw,
            seq,
            t_q,
            event_type="LLM_STEP",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_blocks) * BLOCK_SIZE_TOKENS,
            output_tokens=len(o_blocks) * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
        _emit(
            raw,
            seq,
            t_q + rng.uniform(60.0, 110.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    return _finalize_events(raw)


def generate_speculative_branch_prune(seed: int = 2027) -> list[TraceEvent]:
    """Regime 4: 18 Tree-of-Thought / Best-of-N verification tasks with 5 branches & pruning."""
    rng = random.Random(seed + 404)
    regime = "speculative_branch_prune"
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    sys_tot = _make_blocks("sys_tot_verify_v1", 32)  # 512 tokens

    num_tasks = 18
    for task_idx in range(num_tasks):
        sid = f"tot_{task_idx:02d}"
        # Overlapping waves of 6 concurrent tasks across 0..10,000 ms
        t_start = (task_idx // 6) * 3400.0 + rng.uniform(0.0, 950.0)

        # Build shared 2,560-3,584 token (160-224 block) problem trunk in 2 turns
        trunk_p1 = list(sys_tot) + _make_blocks(f"{sid}_prob1", rng.randint(68, 92))
        trunk_o1 = _make_blocks(f"{sid}_tr_o1", 12)
        _emit(
            raw,
            seq,
            t_start,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(trunk_p1) * BLOCK_SIZE_TOKENS,
            output_tokens=len(trunk_o1) * BLOCK_SIZE_TOKENS,
            block_ids=list(trunk_p1),
            output_block_ids=list(trunk_o1),
        )

        t_tr2 = t_start + rng.uniform(130.0, 210.0)
        trunk_p2 = trunk_p1 + trunk_o1 + _make_blocks(f"{sid}_prob2", rng.randint(60, 88))
        trunk_o2 = _make_blocks(f"{sid}_tr_o2", 16)
        _emit(
            raw,
            seq,
            t_tr2,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="REASONING_STEP",
            prompt_tokens=len(trunk_p2) * BLOCK_SIZE_TOKENS,
            output_tokens=len(trunk_o2) * BLOCK_SIZE_TOKENS,
            block_ids=list(trunk_p2),
            output_block_ids=list(trunk_o2),
        )
        trunk = trunk_p2 + trunk_o2  # 188-240 blocks

        # Fork 5 speculative branches (each 64-96 blocks = 1,024-1,536 tokens + output)
        branch_histories: dict[str, list[str]] = {}
        branch_end_times: dict[str, float] = {}
        for b_idx in range(5):
            bid = f"b{b_idx}"
            t_b = t_tr2 + 130.0 + b_idx * rng.uniform(45.0, 85.0)
            b_steps = _make_blocks(f"{sid}_{bid}_spec", rng.randint(60, 88))
            b_prompt = trunk + b_steps
            b_out = _make_blocks(f"{sid}_{bid}_out0", rng.randint(16, 24))
            _emit(
                raw,
                seq,
                t_b,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=bid,
                phase="SPECULATIVE_BRANCH",
                prompt_tokens=len(b_prompt) * BLOCK_SIZE_TOKENS,
                output_tokens=len(b_out) * BLOCK_SIZE_TOKENS,
                block_ids=list(b_prompt),
                output_block_ids=list(b_out),
            )
            branch_histories[bid] = b_prompt + b_out
            branch_end_times[bid] = t_b + rng.uniform(80.0, 140.0)

        # Verifier scores all 5 branches and prunes 3 or 4 losing branches causally
        t_verify = max(branch_end_times.values()) + rng.uniform(60.0, 140.0)
        all_bids = [f"b{i}" for i in range(5)]
        rng.shuffle(all_bids)
        num_prune = rng.choice([3, 4])
        pruned_bids = all_bids[:num_prune]
        surviving_bids = all_bids[num_prune:]

        for p_idx, bid in enumerate(pruned_bids):
            _emit(
                raw,
                seq,
                t_verify + p_idx * 4.0,
                event_type="BRANCH_PRUNED",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=bid,
                phase="SPECULATIVE_BRANCH",
                block_ids=list(branch_histories[bid]),
            )

        # Surviving 1-2 branches continue 2-3 deep reasoning steps
        max_surv_done = t_verify + 50.0
        for bid in surviving_bids:
            b_hist = list(branch_histories[bid])
            t_s = t_verify + rng.uniform(60.0, 200.0)
            deep_turns = rng.randint(2, 3)
            for d_turn in range(deep_turns):
                actual_wait = rng.uniform(700.0, 2400.0)
                _emit(
                    raw,
                    seq,
                    t_s,
                    event_type="TOOL_CALL_EMIT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id=bid,
                    phase="REASONING_STEP",
                    block_ids=list(b_hist),
                    expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
                )
                lead_ms = round(rng.uniform(22.0, 44.0), 2)
                t_pf = t_s + actual_wait
                _emit(
                    raw,
                    seq,
                    t_pf,
                    event_type="PREFETCH_HINT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id=bid,
                    phase="TOOL_WAIT_RESUME",
                    block_ids=list(b_hist),
                    lead_time_ms=lead_ms,
                )
                add_n = min(rng.randint(24, 36), MAX_SAFE_REQUEST_BLOCKS - len(b_hist) - 18)
                if add_n < 4:
                    break
                step_prompt = b_hist + _make_blocks(f"{sid}_{bid}_d{d_turn}_in", add_n)
                step_out = _make_blocks(f"{sid}_{bid}_d{d_turn}_out", 16)
                t_step = t_pf + lead_ms
                _emit(
                    raw,
                    seq,
                    t_step,
                    event_type="LLM_STEP",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id=bid,
                    phase="REASONING_STEP" if d_turn < deep_turns - 1 else "SYNTHESIS",
                    prompt_tokens=len(step_prompt) * BLOCK_SIZE_TOKENS,
                    output_tokens=len(step_out) * BLOCK_SIZE_TOKENS,
                    block_ids=list(step_prompt),
                    output_block_ids=list(step_out),
                )
                b_hist = step_prompt + step_out
                t_s = t_step + rng.uniform(80.0, 140.0)
                if t_s > max_surv_done:
                    max_surv_done = t_s

        _emit(
            raw,
            seq,
            max_surv_done + 25.0,
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    # Interleaved background single-turn queries adding realistic L1/L2 pressure
    max_t = max(item[0] for item in raw) if raw else 16_000.0
    for q_idx in range(130):
        qid = f"bg_tot_q_{q_idx:03d}"
        t_q = rng.uniform(120.0, max_t * 0.97)
        p_blocks = _make_blocks(f"{qid}_p", rng.randint(56, 84))
        o_blocks = _make_blocks(f"{qid}_o", 16)
        _emit(
            raw,
            seq,
            t_q,
            event_type="LLM_STEP",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_blocks) * BLOCK_SIZE_TOKENS,
            output_tokens=len(o_blocks) * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
        _emit(
            raw,
            seq,
            t_q + rng.uniform(60.0, 110.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=qid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    return _finalize_events(raw)


def _diurnal_arrival_ms(rng: random.Random, total_horizon_ms: float = 20_000.0) -> float:
    """Sample arrival time from a diurnal low -> peak burst -> recovery wave."""
    while True:
        u = rng.random()
        density = 0.20 + 1.30 * math.exp(-(((u - 0.45) / 0.18) ** 2))
        if rng.random() * 1.5 <= density:
            return u * total_horizon_ms


def generate_mixed_production_diurnal(seed: int = 2027) -> list[TraceEvent]:
    """Regime 5: Combined diurnal production workload (~285 LLM_STEPs, all 4 patterns + ~18% cold queries)."""
    rng = random.Random(seed + 505)
    regime = "mixed_production_diurnal"
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    sys_coding = _make_blocks("mix_sys_coding", 64)
    sys_orch = _make_blocks("mix_sys_orch", 32)
    sys_rag = _make_blocks("mix_sys_rag", 32)
    sys_tot = _make_blocks("mix_sys_tot", 32)
    # 16 focused RAG corpus documents (56-96 blocks) so hot docs warm up cleanly during the diurnal wave
    corpus_docs = [_make_blocks(f"mix_doc_{d:02d}", rng.randint(56, 92)) for d in range(16)]
    zipf_w = _zipf_weights(16, s=1.15)

    # 1. Multi-turn SWE tool-loop sessions: 10 sessions x 6-7 turns (~65 LLM_STEPs)
    for s_idx in range(10):
        sid = f"mix_swe_{s_idx:02d}"
        t = _diurnal_arrival_ms(rng, 7_500.0)
        turns = rng.randint(6, 7)
        hist = list(sys_coding) + _make_blocks(f"{sid}_task", rng.randint(24, 36))
        for turn in range(turns):
            out = _make_blocks(f"{sid}_t{turn}_out", 16)
            if len(hist) + len(out) > MAX_SAFE_REQUEST_BLOCKS:
                break
            _emit(
                raw,
                seq,
                t,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="INIT_SYSTEM" if turn == 0 else "TOOL_WAIT_RESUME",
                prompt_tokens=len(hist) * BLOCK_SIZE_TOKENS,
                output_tokens=len(out) * BLOCK_SIZE_TOKENS,
                block_ids=list(hist),
                output_block_ids=list(out),
            )
            hist = hist + out
            t_after = t + rng.uniform(75.0, 140.0)
            if turn < turns - 1 and len(hist) + 52 <= MAX_SAFE_REQUEST_BLOCKS:
                actual_wait = rng.uniform(900.0, 3400.0)
                _emit(
                    raw,
                    seq,
                    t_after,
                    event_type="TOOL_CALL_EMIT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="REASONING_STEP",
                    block_ids=list(hist),
                    expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
                )
                lead_ms = round(rng.uniform(22.0, 44.0), 2)
                t_pf = t_after + actual_wait
                _emit(
                    raw,
                    seq,
                    t_pf,
                    event_type="PREFETCH_HINT",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="TOOL_WAIT_RESUME",
                    block_ids=list(hist),
                    lead_time_ms=lead_ms,
                )
                hist = hist + _make_blocks(f"{sid}_t{turn}_obs", rng.randint(28, 38))
                t = t_pf + lead_ms
            else:
                _emit(
                    raw,
                    seq,
                    t_after + 15.0,
                    event_type="SESSION_COMPLETE",
                    regime=regime,
                    session_id=sid,
                    parent_session_id=None,
                    branch_id="main",
                    phase="SYNTHESIS",
                )
                break

    # 2. Fanout subagent trees: 6 trees x (2 parent build + 5 children + 1 synthesis = 48 LLM_STEPs)
    for tr_idx in range(6):
        pid = f"mix_tree_{tr_idx:02d}_parent"
        t_start = _diurnal_arrival_ms(rng, 10_000.0)
        p_prompt1 = list(sys_orch) + _make_blocks(f"{pid}_dos1", rng.randint(76, 96))
        p_out1 = _make_blocks(f"{pid}_p1", 12)
        _emit(
            raw,
            seq,
            t_start,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_prompt1) * BLOCK_SIZE_TOKENS,
            output_tokens=len(p_out1) * BLOCK_SIZE_TOKENS,
            block_ids=list(p_prompt1),
            output_block_ids=list(p_out1),
        )
        t_p2 = t_start + 170.0
        p_prompt2 = p_prompt1 + p_out1 + _make_blocks(f"{pid}_dos2", rng.randint(76, 100))
        p_out2 = _make_blocks(f"{pid}_p2", 16)
        _emit(
            raw,
            seq,
            t_p2,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="REASONING_STEP",
            prompt_tokens=len(p_prompt2) * BLOCK_SIZE_TOKENS,
            output_tokens=len(p_out2) * BLOCK_SIZE_TOKENS,
            block_ids=list(p_prompt2),
            output_block_ids=list(p_out2),
        )
        trunk = p_prompt2 + p_out2
        fanout_w = 5
        t_fo = t_p2 + rng.uniform(90.0, 150.0)
        _emit(
            raw,
            seq,
            t_fo,
            event_type="SUBAGENT_FANOUT",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SUBAGENT_TASK",
            block_ids=list(trunk),
            fanout_width=fanout_w,
        )
        max_c_done = t_fo
        for c_idx in range(fanout_w):
            cid = f"mix_tree_{tr_idx:02d}_c{c_idx}"
            t_c = t_fo + rng.uniform(40.0, 2200.0)
            c_prompt = trunk + _make_blocks(f"{cid}_task", rng.randint(44, 68))
            c_out = _make_blocks(f"{cid}_out", 16)
            _emit(
                raw,
                seq,
                t_c,
                event_type="LLM_STEP",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
                prompt_tokens=len(c_prompt) * BLOCK_SIZE_TOKENS,
                output_tokens=len(c_out) * BLOCK_SIZE_TOKENS,
                block_ids=list(c_prompt),
                output_block_ids=list(c_out),
            )
            t_done = t_c + rng.uniform(80.0, 140.0)
            _emit(
                raw,
                seq,
                t_done,
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=cid,
                parent_session_id=pid,
                branch_id=f"sub_{c_idx}",
                phase="SUBAGENT_TASK",
            )
            if t_done > max_c_done:
                max_c_done = t_done
        t_sy = max_c_done + rng.uniform(70.0, 160.0)
        sy_prompt = trunk + _make_blocks(f"{pid}_sy_in", 44)
        sy_out = _make_blocks(f"{pid}_sy_out", 16)
        _emit(
            raw,
            seq,
            t_sy,
            event_type="LLM_STEP",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
            prompt_tokens=len(sy_prompt) * BLOCK_SIZE_TOKENS,
            output_tokens=len(sy_out) * BLOCK_SIZE_TOKENS,
            block_ids=list(sy_prompt),
            output_block_ids=list(sy_out),
        )
        _emit(
            raw,
            seq,
            t_sy + 110.0,
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=pid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    # 3. Speculative branch-prune tasks: 7 tasks (~63 LLM_STEPs)
    for t_idx in range(7):
        sid = f"mix_tot_{t_idx:02d}"
        t_start = _diurnal_arrival_ms(rng, 10_000.0)
        tr_p1 = list(sys_tot) + _make_blocks(f"{sid}_p1", rng.randint(68, 88))
        tr_o1 = _make_blocks(f"{sid}_o1", 12)
        _emit(
            raw,
            seq,
            t_start,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(tr_p1) * BLOCK_SIZE_TOKENS,
            output_tokens=len(tr_o1) * BLOCK_SIZE_TOKENS,
            block_ids=list(tr_p1),
            output_block_ids=list(tr_o1),
        )
        t_tr2 = t_start + 150.0
        tr_p2 = tr_p1 + tr_o1 + _make_blocks(f"{sid}_p2", rng.randint(64, 84))
        tr_o2 = _make_blocks(f"{sid}_o2", 16)
        _emit(
            raw,
            seq,
            t_tr2,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="REASONING_STEP",
            prompt_tokens=len(tr_p2) * BLOCK_SIZE_TOKENS,
            output_tokens=len(tr_o2) * BLOCK_SIZE_TOKENS,
            block_ids=list(tr_p2),
            output_block_ids=list(tr_o2),
        )
        trunk = tr_p2 + tr_o2
        b_hist_map: dict[str, list[str]] = {}
        b_done_map: dict[str, float] = {}
        for b_idx in range(5):
            bid = f"b{b_idx}"
            t_b = t_tr2 + 120.0 + b_idx * rng.uniform(45.0, 80.0)
            b_prompt = trunk + _make_blocks(f"{sid}_{bid}_spec", rng.randint(56, 84))
            b_out = _make_blocks(f"{sid}_{bid}_out0", 16)
            _emit(
                raw,
                seq,
                t_b,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=bid,
                phase="SPECULATIVE_BRANCH",
                prompt_tokens=len(b_prompt) * BLOCK_SIZE_TOKENS,
                output_tokens=len(b_out) * BLOCK_SIZE_TOKENS,
                block_ids=list(b_prompt),
                output_block_ids=list(b_out),
            )
            b_hist_map[bid] = b_prompt + b_out
            b_done_map[bid] = t_b + 100.0

        t_ver = max(b_done_map.values()) + 75.0
        bids = [f"b{i}" for i in range(5)]
        rng.shuffle(bids)
        for p_idx, bid in enumerate(bids[:4]):
            _emit(
                raw,
                seq,
                t_ver + p_idx * 4.0,
                event_type="BRANCH_PRUNED",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=bid,
                phase="SPECULATIVE_BRANCH",
                block_ids=list(b_hist_map[bid]),
            )
        surv = bids[4]
        s_hist = list(b_hist_map[surv])
        t_s = t_ver + 70.0
        for d_turn in range(2):
            actual_wait = rng.uniform(800.0, 2400.0)
            _emit(
                raw,
                seq,
                t_s,
                event_type="TOOL_CALL_EMIT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=surv,
                phase="REASONING_STEP",
                block_ids=list(s_hist),
                expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
            )
            lead_ms = round(rng.uniform(22.0, 44.0), 2)
            t_pf = t_s + actual_wait
            _emit(
                raw,
                seq,
                t_pf,
                event_type="PREFETCH_HINT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=surv,
                phase="TOOL_WAIT_RESUME",
                block_ids=list(s_hist),
                lead_time_ms=lead_ms,
            )
            step_p = s_hist + _make_blocks(f"{sid}_{surv}_d{d_turn}", 32)
            step_o = _make_blocks(f"{sid}_{surv}_o{d_turn}", 16)
            t_st = t_pf + lead_ms
            _emit(
                raw,
                seq,
                t_st,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id=surv,
                phase="SYNTHESIS" if d_turn == 1 else "REASONING_STEP",
                prompt_tokens=len(step_p) * BLOCK_SIZE_TOKENS,
                output_tokens=len(step_o) * BLOCK_SIZE_TOKENS,
                block_ids=list(step_p),
                output_block_ids=list(step_o),
            )
            s_hist = step_p + step_o
            t_s = t_st + 100.0
        _emit(
            raw,
            seq,
            t_s + 20.0,
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    # 4. Warm Zipf RAG queries: 42 queries (~58 LLM_STEPs with follow-ups)
    for r_idx in range(42):
        sid = f"mix_rag_{r_idx:02d}"
        t = _diurnal_arrival_ms(rng, 16_000.0)
        ndocs = rng.choices([1, 2], weights=[0.55, 0.45], k=1)[0]
        doc_ids = sorted(_sample_zipf_indices(rng, zipf_w, ndocs))
        prompt = list(sys_rag)
        for d in doc_ids:
            prompt.extend(corpus_docs[d])
        prompt.extend(_make_blocks(f"{sid}_q0", rng.randint(18, 28)))
        out0 = _make_blocks(f"{sid}_o0", 16)
        _emit(
            raw,
            seq,
            t,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(prompt) * BLOCK_SIZE_TOKENS,
            output_tokens=len(out0) * BLOCK_SIZE_TOKENS,
            block_ids=list(prompt),
            output_block_ids=list(out0),
        )
        hist = prompt + out0
        t_after = t + 95.0
        if rng.random() < 0.40 and len(hist) + 52 <= MAX_SAFE_REQUEST_BLOCKS:
            actual_wait = rng.uniform(600.0, 1900.0)
            _emit(
                raw,
                seq,
                t_after,
                event_type="TOOL_CALL_EMIT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="REASONING_STEP",
                block_ids=list(hist),
                expected_tool_wait_ms=_noisy_tool_wait_prior(rng, actual_wait),
            )
            lead_ms = round(rng.uniform(22.0, 44.0), 2)
            t_pf = t_after + actual_wait
            _emit(
                raw,
                seq,
                t_pf,
                event_type="PREFETCH_HINT",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="TOOL_WAIT_RESUME",
                block_ids=list(hist),
                lead_time_ms=lead_ms,
            )
            fp = hist + _make_blocks(f"{sid}_q1", 24)
            fo = _make_blocks(f"{sid}_o1", 16)
            t1 = t_pf + lead_ms
            _emit(
                raw,
                seq,
                t1,
                event_type="LLM_STEP",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="TOOL_WAIT_RESUME",
                prompt_tokens=len(fp) * BLOCK_SIZE_TOKENS,
                output_tokens=len(fo) * BLOCK_SIZE_TOKENS,
                block_ids=list(fp),
                output_block_ids=list(fo),
            )
            _emit(
                raw,
                seq,
                t1 + 85.0,
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="SYNTHESIS",
            )
        else:
            _emit(
                raw,
                seq,
                t_after + 10.0,
                event_type="SESSION_COMPLETE",
                regime=regime,
                session_id=sid,
                parent_session_id=None,
                branch_id="main",
                phase="SYNTHESIS",
            )

    # 5. Single-turn cold queries (~18% of ~285 LLM_STEPs: 54 queries)
    for c_idx in range(54):
        sid = f"mix_cold_{c_idx:02d}"
        t = _diurnal_arrival_ms(rng, 16_500.0)
        p_blocks = _make_blocks(f"{sid}_p", rng.randint(56, 84))
        o_blocks = _make_blocks(f"{sid}_o", 16)
        _emit(
            raw,
            seq,
            t,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=len(p_blocks) * BLOCK_SIZE_TOKENS,
            output_tokens=len(o_blocks) * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
        _emit(
            raw,
            seq,
            t + rng.uniform(60.0, 110.0),
            event_type="SESSION_COMPLETE",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="SYNTHESIS",
        )

    return _finalize_events(raw)


def generate_zero_sharing_random(seed: int = 2027) -> list[TraceEvent]:
    """Pathological Counterexample (RSI-010): 80 independent requests, zero prefix reuse, zero branches."""
    rng = random.Random(seed + 909)
    regime = PATHOLOGICAL_REGIME
    raw: list[tuple[float, int, dict[str, Any]]] = []
    seq = [0]

    for idx in range(80):
        sid = f"zrand_{idx:03d}"
        t = idx * 220.0 + rng.uniform(0.0, 60.0)
        n_prompt = rng.randint(64, 176)
        n_out = rng.randint(16, 32)
        p_blocks = [f"zr_{idx:03d}_p_{j:03d}_{rng.getrandbits(32):08x}" for j in range(n_prompt)]
        o_blocks = [f"zr_{idx:03d}_o_{j:03d}_{rng.getrandbits(32):08x}" for j in range(n_out)]
        _emit(
            raw,
            seq,
            t,
            event_type="LLM_STEP",
            regime=regime,
            session_id=sid,
            parent_session_id=None,
            branch_id="main",
            phase="INIT_SYSTEM",
            prompt_tokens=n_prompt * BLOCK_SIZE_TOKENS,
            output_tokens=n_out * BLOCK_SIZE_TOKENS,
            block_ids=p_blocks,
            output_block_ids=o_blocks,
        )
    return _finalize_events(raw)


def generate_regime_trace(regime: str, seed: int = 2027) -> list[TraceEvent]:
    """Generate a single deterministic trace for the named regime."""
    generators = {
        "multi_turn_tool_loop": generate_multi_turn_tool_loop,
        "fanout_subagent_tree": generate_fanout_subagent_tree,
        "rag_shared_corpus": generate_rag_shared_corpus,
        "speculative_branch_prune": generate_speculative_branch_prune,
        "mixed_production_diurnal": generate_mixed_production_diurnal,
        "zero_sharing_random": generate_zero_sharing_random,
    }
    if regime not in generators:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {list(generators.keys())}")
    return generators[regime](seed=seed)


def generate_all_traces(
    seed: int = 2027,
    *,
    include_pathological: bool = True,
) -> dict[str, list[TraceEvent]]:
    """Generate all benchmark regime traces deterministically."""
    regimes = ALL_REGIMES if include_pathological else PRODUCTION_REGIMES
    return {regime: generate_regime_trace(regime, seed=seed) for regime in regimes}


def write_all_traces(output_dir: str | Path, seed: int = 2027) -> dict[str, Path]:
    """Generate and persist all 6 JSONL trace files into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = generate_all_traces(seed=seed, include_pathological=True)
    written: dict[str, Path] = {}
    for regime, events in traces.items():
        path = out_dir / f"{regime}.jsonl"
        save_trace_jsonl(events, path)
        written[regime] = path
    return written
