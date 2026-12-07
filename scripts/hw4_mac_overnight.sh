#!/bin/bash
# Run while lid is open and plugged in. Screen may be locked. No parallel GPU jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-essential}"
cd "$ROOT"
: "${NANOLM_DIR:=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm}"
export NANOLM_DIR
PY="$NANOLM_DIR/.venv/bin/python"
if [ ! -f "$PY" ]; then
  echo "Missing venv interpreter at $PY" >&2
  exit 1
fi
mkdir -p "$ROOT/HW4_Iteration_02_Results"
echo "Starting HW4 corrective mode: $MODE" 
"$PY" scripts/hw4_corrective.py prepare
"$PY" scripts/hw4_corrective.py test
"$PY" scripts/hw4_corrective.py run baseline
"$PY" scripts/hw4_corrective.py run leaky_relu2
if [ "$MODE" = "full" ]; then
  "$PY" scripts/hw4_corrective.py run residual_center
  "$PY" scripts/hw4_corrective.py run stack
elif [ "$MODE" != "essential" ]; then
  echo "Choose essential or full" >&2
  exit 2
fi
"$PY" scripts/hw4_corrective.py analyze
"$PY" scripts/hw4_corrective.py pack
printf 'DONE: %s\n' "$ROOT/HW4_Iteration_02_Results/analysis/matched_comparison.md"
