#!/usr/bin/env bash
set -euo pipefail

# Deterministic one-command reproduction script for RadixPulse.
# Requires Python 3.11+ (stdlib only for simulation; pytest optional for unit tests).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/4] Generating deterministic JSONL traces (seed=2027)..."
"${PYTHON_BIN}" -B -m radixpulse.cli generate-traces --output-dir traces --seed 2027

echo "[2/4] Running full 199-invocation benchmark -> 174 summary records (78 core per-step verified + 30 cross-model [10 cells x 3 policies] + 81 Pareto grid + 10 chunked-overlap)..."
"${PYTHON_BIN}" -B -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

echo "[3/4] Verifying Mooncake FAST'25 JSONL schema auto-detection self-roundtrip replay..."
"${PYTHON_BIN}" -B -m radixpulse.cli replay --format auto --trace results/mooncake_compat_sample.jsonl --policy PhaseGuard-KV --verify-invariants >/dev/null

# Unit + per-step invariant suite (100 tests, ~5 min): pytest -m "not slow"
# Full suite incl. end-to-end 199-invocation CLI benchmark (101 tests, ~11 min): pytest -ra tests/test_radixpulse.py
if "${PYTHON_BIN}" -c "import pytest" 2>/dev/null; then
  echo "[4/4] Running unit + per-step invariant pytest suite (100 tests, ~5 min; omit '-m \"not slow\"' for all 101 tests)..."
  "${PYTHON_BIN}" -B -m pytest -ra -m "not slow" tests/test_radixpulse.py
elif [ -x ".venv/bin/pytest" ]; then
  echo "[4/4] Running unit + per-step invariant pytest suite (.venv, 100 tests, ~5 min; omit '-m \"not slow\"' for all 101 tests)..."
  .venv/bin/pytest -ra -m "not slow" tests/test_radixpulse.py
else
  echo '[4/4] pytest not installed in PATH; install pytest (`pip install pytest`) to run unit tests.'
fi

echo "Done. Verified artifacts written to ${ROOT_DIR}/results/"
