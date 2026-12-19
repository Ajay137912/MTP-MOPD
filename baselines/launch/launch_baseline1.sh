#!/bin/bash
# Baseline 1: single_generalist (T_gen only) on GPUs 1+6
# GPU 1: student (train) — single GPU, 100 GiB max
# GPU 6: T_gen (inference) + replica
#
# Run inside tmux AFTER baseline 2 finishes:
#   tmux new -s baseline1
#   bash launch_baseline1.sh
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
export BIG=$PROJ
export PROJ=$PROJ
export OPD_DATA_DIR=$PROJ/data/student_train

# Only see GPUs 1 and 6
export CUDA_VISIBLE_DEVICES=1,6

echo "=== Baseline 1: single_generalist ==="
echo "GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

# Verify models exist
if [ ! -f "$PROJ/models/teachers/T_gen/config.json" ]; then
    echo "ERROR: T_gen not found"
    exit 1
fi
if [ ! -f "$PROJ/baseline1/models/student_init/config.json" ]; then
    echo "ERROR: SFT warmup not found at baseline1/models/student_init/"
    exit 1
fi
echo "All models verified."

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 1,6

# With CUDA_VISIBLE_DEVICES=1,6:
#   visible GPU 0 = physical GPU 1 (student)
#   visible GPU 1 = physical GPU 6 (T_gen + replica)
$PY scripts/opd_train_async.py \
    --exp single_generalist \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init $PROJ/baseline1/models/student_init \
    --student-max-mem 100GiB \
    --teachers-per-gpu 1 \
    --gen-batch 8 \
    --max-gen 1024 \
    --lr 3e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --ckpt-every-prompts 500 \
    --milestone-every-prompts 4000 \
    --rolling-ckpt-hours 2.0 \
    2>&1 | tee $PROJ/baseline1/logs/train.log

echo "=== Baseline 1 FINISHED: $(date) ==="
