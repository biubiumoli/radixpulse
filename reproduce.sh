#!/usr/bin/env bash
set -euo pipefail

# Deterministic one-command reproduction script for RadixPulse.
# Requires Python 3.11+ (stdlib only for simulation; pytest optional for unit tests).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/4] Generating deterministic JSONL traces (seed=2027)..."
"${PYTHON_BIN}" -B -m radixpulse.cli generate-traces --output-dir traces --seed 2027

echo "[2/4] Running full 78-run benchmark (60 primary + 5 Mooncake schema + 3 paired hooks-off + 10 imperfect-signal) with per-step invariants..."
"${PYTHON_BIN}" -B -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

echo "[3/4] Verifying Mooncake FAST'25 JSONL schema auto-detection self-roundtrip replay..."
"${PYTHON_BIN}" -B -m radixpulse.cli replay --format auto --trace results/mooncake_compat_sample.jsonl --policy PhaseGuard-KV --verify-invariants >/dev/null

if "${PYTHON_BIN}" -c "import pytest" 2>/dev/null; then
  echo "[4/4] Running pytest verification suite (91 tests)..."
  "${PYTHON_BIN}" -B -m pytest -ra tests/test_radixpulse.py
elif [ -x ".venv/bin/pytest" ]; then
  echo "[4/4] Running pytest verification suite (.venv, 91 tests)..."
  .venv/bin/pytest -ra tests/test_radixpulse.py
else
  echo '[4/4] pytest not installed in PATH; install pytest (`pip install pytest`) to run unit tests.'
fi

echo "Done. Verified artifacts written to ${ROOT_DIR}/results/"
