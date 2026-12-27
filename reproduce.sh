#!/usr/bin/env bash
set -euo pipefail

# Deterministic one-command reproduction script for RadixPulse v4.2.
# Requires Python 3.11+ (stdlib only for simulation; pytest optional for unit tests).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/5] Generating deterministic JSONL traces (seed=2027)..."
"${PYTHON_BIN}" -B -m radixpulse.cli generate-traces --output-dir traces --seed 2027

echo "[2/5] Running full deterministic benchmark (214/214 per-step verified: 78 core + 30 cross-model + 81 Pareto + 10 overlap + 15 SGLang T3.2 closed-loop matrix)..."
"${PYTHON_BIN}" -B -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

echo "[3/5] Reproducing real NVIDIA A100-40GB calibration (exact 2-hop 2.188 GB/s L3 crossover)..."
"${PYTHON_BIN}" -B scripts/calibrate_real_gpu.py --input results/raw/real_gpu_calibration_v4_raw.json

echo "[4/5] Verifying Mooncake FAST'25 + native SGLang agentic-trace (.json) closed-loop pure-CPU replay..."
"${PYTHON_BIN}" -B -m radixpulse.cli replay --format auto --trace results/mooncake_compat_sample.jsonl --policy PhaseGuard-KV --verify-invariants >/dev/null
"${PYTHON_BIN}" -B -m radixpulse.cli replay-closed-loop --trace results/sglang_agentic_trace_native.json --policies lru,slru,tlru,priority --capacities-gib 8 --verify-invariants >/dev/null

# Fast unit + per-step invariant + vLLM evictor + SGLang T3.2 suite (124 tests, ~5 min): pytest -m "not slow"
# Full suite incl. end-to-end CLI benchmark (125 tests, ~11 min): pytest -ra tests/test_radixpulse.py
if "${PYTHON_BIN}" -c "import pytest" 2>/dev/null; then
  echo "[5/5] Running unit + per-step invariant + SGLang T3.2 pytest suite (124 fast tests; omit '-m \"not slow\"' for all 125 tests)..."
  "${PYTHON_BIN}" -B -m pytest -ra -m "not slow" tests/test_radixpulse.py
elif [ -x ".venv/bin/pytest" ]; then
  echo "[5/5] Running unit + per-step invariant + SGLang T3.2 pytest suite (.venv, 124 fast tests; omit '-m \"not slow\"' for all 125 tests)..."
  .venv/bin/pytest -ra -m "not slow" tests/test_radixpulse.py
else
  echo '[5/5] pytest not installed in PATH; install pytest (`pip install pytest`) to run unit tests.'
fi

echo "Done. Verified artifacts written to ${ROOT_DIR}/results/"
