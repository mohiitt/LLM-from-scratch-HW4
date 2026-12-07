#!/bin/bash
# Task 4 compression -> report/package -> optional full L5 baseline
set -uo pipefail
ROOT="/Users/mohit/LLM-from-scratch-HW4"
cd "$ROOT"
export NANOLM_DIR="/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm"
PY="$NANOLM_DIR/.venv/bin/python"
LOG="$ROOT/hw4_corrected_task4.log"
PIPELOG="$ROOT/hw4_task4_auto.log"
DONE="$ROOT/HW4_Iteration_02_Results/corrected_compression_review/TASK4_PIPELINE_COMPLETE.txt"
STATUS="$ROOT/HW4_Iteration_02_Results/corrected_compression_review/task4_pipeline_status.txt"

log(){ printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$PIPELOG"; }
set_status(){ mkdir -p "$(dirname "$STATUS")"; printf '%s\n' "$*" > "$STATUS"; log "STATUS: $*"; }

set_status "task4_run"
log "Starting hw4_final_fixes.py run"
TASK4_RC=0
/usr/bin/caffeinate -i -s "$PY" scripts/hw4_final_fixes.py run >> "$LOG" 2>&1 || TASK4_RC=$?
log "task4 run exit=$TASK4_RC"

if [ "$TASK4_RC" -ne 0 ]; then
  log "Task4 failed; retrying once after status dump"
  "$PY" scripts/hw4_final_fixes.py status >> "$PIPELOG" 2>&1 || true
  /usr/bin/caffeinate -i -s "$PY" scripts/hw4_final_fixes.py run >> "$LOG" 2>&1 || TASK4_RC=$?
  log "task4 retry exit=$TASK4_RC"
fi

set_status "report_package"
REPORT_RC=0
"$PY" scripts/hw4_final_fixes.py report >> "$LOG" 2>&1 || REPORT_RC=$?
PACK_RC=0
"$PY" scripts/hw4_final_fixes.py package >> "$LOG" 2>&1 || PACK_RC=$?
log "report_exit=$REPORT_RC package_exit=$PACK_RC"

EVIDENCE="$ROOT/HW4_Iteration_02_Results/corrected_compression_review/HW4_Corrected_Task4_Reviewer_Evidence.zip"
if [ ! -f "$EVIDENCE" ]; then
  log "ERROR: evidence zip missing after package"
fi

# Optional full-budget L5 baseline (separate cohort)
set_status "optional_full_l5"
L5_RC=0
log "Starting optional full L5 2500-step baseline (3 seeds)"
(
  cd "$NANOLM_DIR"
  /usr/bin/caffeinate -i -s "$PY" -m nanolm.sweep \
    --sweep "$ROOT/configs/hw4_full_l5_optional.yaml"
) >> "$ROOT/hw4_optional_full_L5.log" 2>&1 || L5_RC=$?
log "full_L5 exit=$L5_RC"

{
  echo "HW4 Task4 + optional L5 pipeline complete"
  echo "finished_at: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "task4_exit: $TASK4_RC"
  echo "report_exit: $REPORT_RC"
  echo "package_exit: $PACK_RC"
  echo "full_l5_exit: $L5_RC"
  echo "evidence_zip: $EVIDENCE"
  echo "evidence_exists: $([ -f "$EVIDENCE" ] && echo yes || echo no)"
  echo ""
  echo "=== task4 status ==="
  "$PY" scripts/hw4_final_fixes.py status 2>&1 || true
} | tee "$DONE"

set_status "COMPLETE"
log "PIPELINE COMPLETE -> $DONE"
printf 'TASK4_PIPELINE_COMPLETE\n'
exit 0
