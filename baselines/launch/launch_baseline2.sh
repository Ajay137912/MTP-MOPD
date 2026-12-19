#!/bin/bash
# Baseline 2: hard_routing_competence (6 teachers) on GPUs 1+6
# GPU 1: student (train) — single GPU, 120 GiB max
# GPU 6: 6 teachers (all on one GPU, teachers_per_gpu=6) + replica
#
# Run inside tmux:
#   tmux new -s baseline2
#   bash launch_baseline2.sh
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
export BIG=$PROJ
export PROJ=$PROJ
export OPD_DATA_DIR=$PROJ/data/student_train

# Only see GPUs 1 and 6
export CUDA_VISIBLE_DEVICES=1,6

echo "=== Baseline 2: hard_routing_competence ==="
echo "GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

# Verify models exist
for t in T_gen T_IF T_language T_evidence T_math T_code; do
    dir=$PROJ/models/teachers/$t
    if [ ! -f "$dir/config.json" ]; then
        echo "ERROR: teacher $t not found at $dir"
        exit 1
    fi
done
if [ ! -f "$PROJ/baseline2/models/student_init/config.json" ]; then
    echo "ERROR: SFT warmup not found at baseline2/models/student_init/"
    exit 1
fi
echo "All models verified."

# Verify GPU availability
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 1,6

# With CUDA_VISIBLE_DEVICES=1,6:
#   visible GPU 0 = physical GPU 1 (student)
#   visible GPU 1 = physical GPU 6 (teachers + replica)
$PY scripts/opd_train_async.py \
    --exp hard_routing_competence \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init $PROJ/baseline2/models/student_init \
    --student-max-mem 100GiB \
    --teachers-per-gpu 6 \
    --gen-batch 4 \
    --max-gen 1024 \
    --lr 3e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --ckpt-every-prompts 500 \
    --milestone-every-prompts 4000 \
    --rolling-ckpt-hours 2.0 \
    2>&1 | tee $PROJ/baseline2/logs/train.log

echo "=== Baseline 2 FINISHED: $(date) ==="
