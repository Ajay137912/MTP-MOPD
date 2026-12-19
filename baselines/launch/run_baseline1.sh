#!/bin/bash
# Baseline 1: single_generalist (T_gen only) on GPUs 1+6
# GPU 1 (cuda:0): student (train)
# GPU 6 (cuda:1): T_gen + replica
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
LOG=$PROJ/baseline1/logs

mkdir -p "$LOG"
cd "$PROJ"

export BIG="$PROJ"
export PROJ="$PROJ"
export OPD_DATA_DIR="$PROJ/data/student_train"

echo "=== Baseline 1: single_generalist ===" | tee "$LOG/train.log"
echo "Started: $(date)" | tee -a "$LOG/train.log"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | grep -E '^[16],' | tee -a "$LOG/train.log"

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
    --ckpt-every-prompts 500 \
    --milestone-every-prompts 4000 \
    --rolling-ckpt-hours 2.0 \
    2>&1 | tee -a "$LOG/train.log"

echo "=== Baseline 1 COMPLETE: $(date) ===" | tee -a "$LOG/train.log"
