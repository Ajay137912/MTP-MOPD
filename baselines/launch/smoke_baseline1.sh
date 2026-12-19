#!/bin/bash
# Smoke test for Baseline 1: 64 prompts only (single_generalist, T_gen only)
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
LOG=$PROJ/baseline1/logs

mkdir -p "$LOG"
cd "$PROJ"

export BIG="$PROJ"
export PROJ="$PROJ"
export OPD_DATA_DIR="$PROJ/data/student_train"
export SMOKE_MAX_PROMPTS=64

echo "=== Smoke Baseline 1: single_generalist (64 prompts) ===" | tee "$LOG/smoke.log"
echo "Started: $(date)" | tee -a "$LOG/smoke.log"

# Baseline 1: student on cuda:0 (phys GPU 1), T_gen + replica on cuda:1 (phys GPU 6)
CUDA_VISIBLE_DEVICES=1,6 $PY scripts/opd_train_async.py \
    --exp single_generalist \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init "$PROJ/baseline1/models/student_init" \
    --student-max-mem 100GiB \
    --teachers-per-gpu 2 \
    --gen-batch 8 \
    --max-gen 1024 \
    --lr 5e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --ckpt-every-prompts 32 \
    2>&1 | tee -a "$LOG/smoke.log"

echo "=== Smoke Baseline 1 COMPLETE: $(date) ===" | tee -a "$LOG/smoke.log"

# Verify resume checkpoint
echo "Checking resume checkpoint..."
CKPT=$(find "$PROJ/checkpoints/phase2/single_generalist_async/resume" -name "resume_state.pt" 2>/dev/null | head -1)
if [ -n "$CKPT" ]; then
    echo "Resume checkpoint found: $CKPT"
else
    echo "WARNING: No resume checkpoint found!"
fi
