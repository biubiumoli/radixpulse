#!/usr/bin/env bash
set -euo pipefail

# Deterministic one-command reproduction script for RadixPulse.
# Requires Python 3.11+ (stdlib only for simulation; pytest optional for unit tests).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/3] Generating deterministic JSONL traces (seed=2027)..."
"${PYTHON_BIN}" -B -m radixpulse.cli generate-traces --output-dir traces --seed 2027

echo "[2/3] Running full 60-run benchmark suite with per-step invariant checks..."
"${PYTHON_BIN}" -B -m radixpulse.cli benchmark --output-dir results --seed 2027 --verify-invariants

if "${PYTHON_BIN}" -c "import pytest" 2>/dev/null; then
  echo "[3/3] Running pytest verification suite..."
  "${PYTHON_BIN}" -B -m pytest -v
elif [ -x ".venv/bin/pytest" ]; then
  echo "[3/3] Running pytest verification suite (.venv)..."
  .venv/bin/pytest -v
else
  echo '[3/3] pytest not installed in PATH; install pytest (`pip install pytest`) to run unit tests.'
fi

echo "Done. Verified artifacts written to ${ROOT_DIR}/results/"
