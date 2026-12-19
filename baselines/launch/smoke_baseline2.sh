#!/bin/bash
# Smoke test for Baseline 2: 64 prompts only
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
LOG=$PROJ/baseline2/logs

mkdir -p "$LOG"
cd "$PROJ"

export BIG="$PROJ"
export PROJ="$PROJ"
export OPD_DATA_DIR="$PROJ/data/student_train"
export SMOKE_MAX_PROMPTS=64

echo "=== Smoke Baseline 2: hard_routing_competence (64 prompts) ===" | tee "$LOG/smoke.log"
echo "Started: $(date)" | tee -a "$LOG/smoke.log"

CUDA_VISIBLE_DEVICES=1,6 $PY scripts/opd_train_async.py \
    --exp hard_routing_competence \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init "$PROJ/baseline2/models/student_init" \
    --student-max-mem 100GiB \
    --teachers-per-gpu 6 \
    --gen-batch 4 \
    --max-gen 1024 \
    --lr 5e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --ckpt-every-prompts 32 \
    2>&1 | tee -a "$LOG/smoke.log"

echo "=== Smoke Baseline 2 COMPLETE: $(date) ===" | tee -a "$LOG/smoke.log"

# Verify resume checkpoint was created
echo "Checking resume checkpoint..."
CKPT=$(find "$PROJ/checkpoints/phase2/hard_routing_competence_async/resume" -name "resume_state.pt" 2>/dev/null | head -1)
if [ -n "$CKPT" ]; then
    echo "Resume checkpoint found: $CKPT"
else
    echo "WARNING: No resume checkpoint found!"
fi
