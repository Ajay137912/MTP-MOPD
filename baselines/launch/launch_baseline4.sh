#!/bin/bash
# Baseline 4: uniform, six fixed teacher weights of 1/6, candidate GPUs 0+7
# First visible GPU: student training + frozen generation replica
# Second visible GPU: all six teachers (teachers_per_gpu=6)
#
# Run inside tmux AFTER smoke test passes:
#   tmux new -s baseline4
#   bash launch_baseline4.sh
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
export BIG=$PROJ
export PROJ=$PROJ
export OPD_OUTPUT_ROOT="$PROJ/baseline4"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPD_DATA_DIR=$PROJ/data/student_train

# Defaults match the recorded allocation; override only with the selected allocation.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,7}"
cd "$PROJ"
unset SMOKE_MAX_PROMPTS OPD_RUN_SUFFIX
mkdir -p "$PROJ/baseline4/logs"
"$PY" scripts/baseline4_control.py check-smoke
"$PY" scripts/baseline4_control.py preflight full
"$PY" scripts/baseline4_control.py status TRAINING_RUNNING "Full epoch from SFT-warmup; no smoke resume; lr=5e-6 and watchdog_streak=100."
"$PY" -c 'import datetime,json,pathlib; pathlib.Path("baseline4/full_launch_attempted.json").write_text(json.dumps({"started_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}))'

echo "=== Baseline 4: uniform ==="
echo "GPUs: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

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
echo "All models verified."

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"

# With CUDA_VISIBLE_DEVICES=0,7:
#   visible GPU 0 = physical GPU 0 (student + replica)
#   visible GPU 1 = physical GPU 7 (six teachers)
$PY scripts/baseline4_train.py \
    --exp uniform \
    --lag 1 \
    --epochs 1 \
    --student-gpus 0 \
    --student-init $PROJ/baseline4/models/student_init \
    --student-max-mem 100GiB \
    --teachers-per-gpu 6 \
    --gen-batch 4 \
    --max-gen 1024 \
    --lr 5e-6 \
    --adv-clip 5.0 \
    --grad-clip 0.5 \
    --watchdog-streak 100 \
    --ckpt-every-prompts 500 \
    --milestone-every-prompts 1000000000 \
    --rolling-ckpt-hours 1000000000 \
    2>&1 | tee $PROJ/baseline4/logs/train.log

echo "=== Baseline 4 FINISHED: $(date) ==="
