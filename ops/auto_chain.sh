#!/bin/bash
# Auto-chain: baseline 2 train → eval → baseline 1 train → eval
# Runs inside tmux so it survives laptop close.
# Handles training crashes gracefully — evaluates whatever checkpoint exists.
set -uo pipefail  # no -e: we handle errors ourselves

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
LOG="$PROJ/logs/auto_chain.log"
mkdir -p "$PROJ/logs"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== AUTO-CHAIN STARTED ==="

# ── Step 1: Wait for baseline 2 training to finish ──
log "Waiting for baseline2 tmux session to finish..."
while tmux has-session -t baseline2 2>/dev/null; do
    sleep 60
done
log "Baseline 2 training session ended."

# Check if it finished cleanly or crashed
if grep -q "FINISHED" "$PROJ/baseline2/logs/train.log" 2>/dev/null; then
    log "Baseline 2: completed normally."
elif grep -q "watchdog" "$PROJ/baseline2/logs/train.log" 2>/dev/null; then
    log "WARNING: Baseline 2 crashed (watchdog divergence). Will evaluate last checkpoint."
elif grep -q "Traceback" "$PROJ/baseline2/logs/train.log" 2>/dev/null; then
    log "WARNING: Baseline 2 crashed (error). Will evaluate last checkpoint."
else
    log "Baseline 2 ended (unknown status). Will evaluate last checkpoint."
fi

# ── Step 2: Wait for constructed 4K build if still running ──
if pgrep -f "build_constructed_4k" >/dev/null 2>&1; then
    log "Waiting for constructed 4K build to finish..."
    while pgrep -f "build_constructed_4k" >/dev/null 2>&1; do
        sleep 30
    done
fi
if [ -f "$PROJ/data/student_eval/constructed_4k/test.jsonl" ]; then
    CNT=$(wc -l < "$PROJ/data/student_eval/constructed_4k/test.jsonl")
    log "Constructed 4K: $CNT rows"
else
    log "WARNING: constructed_4k/test.jsonl not found — eval will use fallback"
fi

# ── Step 3: Run auto-eval pipeline ──
log "Launching auto_eval_pipeline.sh..."
if bash "$PROJ/auto_eval_pipeline.sh" 2>&1 | tee -a "$LOG"; then
    log "Auto-eval pipeline completed successfully."
else
    log "WARNING: Auto-eval pipeline exited with errors (check logs above)."
fi

log "=== AUTO-CHAIN COMPLETE ==="
log "Results in: $PROJ/logs/eval_results/"
