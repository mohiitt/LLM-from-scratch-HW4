#!/bin/bash
# Single-owner overnight pipeline: essential -> full -> verify.
# Do not launch more than one copy of this script.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
: "${NANOLM_DIR:=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm}"
export NANOLM_DIR
PY="$NANOLM_DIR/.venv/bin/python"
PIPELINE_LOG="$ROOT/hw4_auto_pipeline.log"
OVERNIGHT_LOG="$ROOT/hw4_corrective_overnight.log"
FULL_LOG="$ROOT/hw4_corrective_full.log"
DONE_MARKER="$ROOT/HW4_Iteration_02_Results/PIPELINE_COMPLETE.txt"
STATUS_MARKER="$ROOT/HW4_Iteration_02_Results/pipeline_status.txt"
LOCK="$ROOT/HW4_Iteration_02_Results/.training.lock"
SELF_LOCK="$ROOT/HW4_Iteration_02_Results/.pipeline.lock"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$PIPELINE_LOG"
}

set_status() {
  mkdir -p "$(dirname "$STATUS_MARKER")"
  printf '%s\n' "$*" > "$STATUS_MARKER"
  log "STATUS: $*"
}

clear_orphans() {
  if [ -f "$LOCK" ]; then
    local lpid
    lpid="$(tr -cd '0-9' < "$LOCK" || true)"
    if [ -z "$lpid" ] || ! kill -0 "$lpid" 2>/dev/null; then
      log "Removing orphan training.lock (pid=${lpid:-none})"
      rm -f "$LOCK"
    else
      log "ERROR: live training.lock held by pid $lpid"
      return 1
    fi
  fi
  find "$ROOT/HW4_Iteration_02_Results/outputs" -name CLAIM 2>/dev/null | while read -r c; do
    log "Removing orphan CLAIM: $c"
    rm -f "$c"
  done
  return 0
}

# Exclusive pipeline ownership
mkdir -p "$ROOT/HW4_Iteration_02_Results"
if [ -f "$SELF_LOCK" ]; then
  old="$(tr -cd '0-9' < "$SELF_LOCK" || true)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    log "Another pipeline already running as pid $old; exiting"
    exit 0
  fi
  rm -f "$SELF_LOCK"
fi
printf '%s' "$$" > "$SELF_LOCK"
trap 'rm -f "$SELF_LOCK"' EXIT

log "Auto pipeline starting (pid $$)"
set_status "starting"

if ! clear_orphans; then
  set_status "aborted_live_lock"
  exit 1
fi

ESSENTIAL_EXIT=0
FULL_EXIT=0
VERIFY_EXIT=0

# Phase 1: essential
set_status "running_essential"
log "Launching essential overnight"
/usr/bin/caffeinate -i -s /bin/bash "$ROOT/scripts/hw4_mac_overnight.sh" essential \
  >> "$OVERNIGHT_LOG" 2>&1 || ESSENTIAL_EXIT=$?
log "Essential exited rc=$ESSENTIAL_EXIT"

if [ "$ESSENTIAL_EXIT" -ne 0 ]; then
  log "Essential failed; clearing orphans and retrying once"
  clear_orphans || true
  /usr/bin/caffeinate -i -s /bin/bash "$ROOT/scripts/hw4_mac_overnight.sh" essential \
    >> "$OVERNIGHT_LOG" 2>&1 || ESSENTIAL_EXIT=$?
  log "Essential retry exited rc=$ESSENTIAL_EXIT"
fi

STATUS_OUT="$("$PY" "$ROOT/scripts/hw4_corrective.py" status 2>&1 || true)"
log "Status after essential:
$STATUS_OUT"

# Phase 2: full (skips completed seeds)
clear_orphans || true
set_status "running_full"
log "Launching full overnight"
/usr/bin/caffeinate -i -s /bin/bash "$ROOT/scripts/hw4_mac_overnight.sh" full \
  >> "$FULL_LOG" 2>&1 || FULL_EXIT=$?
log "Full exited rc=$FULL_EXIT"

if [ "$FULL_EXIT" -ne 0 ]; then
  log "Full failed; clearing orphans and retrying once"
  clear_orphans || true
  /usr/bin/caffeinate -i -s /bin/bash "$ROOT/scripts/hw4_mac_overnight.sh" full \
    >> "$FULL_LOG" 2>&1 || FULL_EXIT=$?
  log "Full retry exited rc=$FULL_EXIT"
fi

STATUS_OUT="$("$PY" "$ROOT/scripts/hw4_corrective.py" status 2>&1 || true)"
log "Status after full:
$STATUS_OUT"

set_status "analyze_pack"
"$PY" "$ROOT/scripts/hw4_corrective.py" analyze >> "$PIPELINE_LOG" 2>&1 || log "analyze failed (continuing)"
"$PY" "$ROOT/scripts/hw4_corrective.py" pack >> "$PIPELINE_LOG" 2>&1 || log "pack failed (continuing)"

# Phase 3: compression / sliding-window verification
set_status "verify_quant_sliding"
log "Running verify_quant_sliding.py --source original --seed 7"
/usr/bin/caffeinate -i -s "$PY" "$ROOT/scripts/verify_quant_sliding.py" \
  --source original --seed 7 \
  --bits 8 --compressor zlib --stride 128 \
  >> "$PIPELINE_LOG" 2>&1 || VERIFY_EXIT=$?
log "verify original exit=$VERIFY_EXIT"

if [ "$VERIFY_EXIT" -ne 0 ]; then
  log "Retrying verify with --source corrective --seed 7"
  /usr/bin/caffeinate -i -s "$PY" "$ROOT/scripts/verify_quant_sliding.py" \
    --source corrective --seed 7 \
    --bits 8 --compressor zlib --stride 128 \
    >> "$PIPELINE_LOG" 2>&1 || VERIFY_EXIT=$?
  log "verify corrective exit=$VERIFY_EXIT"
fi

FINAL_STATUS="$("$PY" "$ROOT/scripts/hw4_corrective.py" status 2>&1 || true)"
{
  echo "HW4 auto pipeline complete"
  echo "finished_at: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "essential_exit: $ESSENTIAL_EXIT"
  echo "full_exit: $FULL_EXIT"
  echo "verify_exit: $VERIFY_EXIT"
  echo ""
  echo "=== status ==="
  echo "$FINAL_STATUS"
  echo ""
  echo "Logs:"
  echo "  $OVERNIGHT_LOG"
  echo "  $FULL_LOG"
  echo "  $PIPELINE_LOG"
} | tee "$DONE_MARKER"

set_status "COMPLETE"
log "PIPELINE COMPLETE -> $DONE_MARKER"
printf 'PIPELINE_COMPLETE\n'
exit 0
