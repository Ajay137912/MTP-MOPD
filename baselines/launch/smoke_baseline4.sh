#!/bin/bash
# Smoke test for Baseline 4: 64 prompts only (uniform, 6 teachers)
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
LOG=$PROJ/baseline4/logs

mkdir -p "$LOG"
cd "$PROJ"

export BIG="$PROJ"
export PROJ="$PROJ"
export OPD_OUTPUT_ROOT="$PROJ/baseline4"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPD_DATA_DIR="$PROJ/data/student_train"
on_error() {
    local code=$?
    trap - ERR
    "$PY" scripts/baseline4_control.py status SMOKE_FAILED "Smoke exit $code; full run not launched."
    exit "$code"
}
trap on_error ERR
if [ -e "$PROJ/baseline4/checkpoints/phase2/uniform_async_smoke" ]; then
    echo 'Existing smoke checkpoints; refusing implicit resume. Review before any repeat.'
    exit 1
fi
export SMOKE_MAX_PROMPTS=64
export OPD_RUN_SUFFIX=_smoke
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,7}"
"$PY" scripts/baseline4_control.py preflight smoke
"$PY" scripts/baseline4_control.py status SMOKE_RUNNING "Starting exactly 64 prompts from local SFT-warmup; isolated smoke checkpoints."

echo "=== Smoke Baseline 4: uniform (64 prompts) ===" | tee "$LOG/smoke.log"
echo "Started: $(date)" | tee -a "$LOG/smoke.log"

# Verify all 6 teachers exist
for t in T_gen T_IF T_language T_evidence T_math T_code; do
    dir=$PROJ/models/teachers/$t
    if [ ! -f "$dir/config.json" ]; then
        echo "ERROR: teacher $t not found at $dir"
        exit 1
    fi
done
if [ ! -f "$PROJ/baseline4/models/student_init/config.json" ]; then
    echo "ERROR: SFT warmup not found at baseline4/models/student_init/"
    exit 1
fi
echo "All models verified." | tee -a "$LOG/smoke.log"

$PY scripts/baseline4_train.py \
    --exp uniform \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init "$PROJ/baseline4/models/student_init" \
    --student-max-mem 100GiB \
    --teachers-per-gpu 6 \
    --gen-batch 4 \
    --max-gen 1024 \
    --lr 5e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --watchdog-streak 100 \
    --ckpt-every-prompts 64 \
    2>&1 | tee -a "$LOG/smoke.log"

"$PY" scripts/baseline4_control.py verify smoke
"$PY" scripts/baseline4_control.py status SMOKE_PASSED "64 prompts verified; finite telemetry and complete optimizer resume state; full run may start from SFT-warmup."
echo "=== Smoke Baseline 4 VERIFIED COMPLETE: $(date) ===" | tee -a "$LOG/smoke.log"
