#!/bin/bash
# Full pipeline: B2 eval → sanity check → B1 train → B1 eval → sanity check
# Finds available GPUs dynamically. Handles errors without dying.
set -uo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
LOG=$PROJ/logs/pipeline
RESULTS=$PROJ/logs/eval_results

export BIG="$PROJ"
export PROJ="$PROJ"
export OPD_DATA_DIR="$PROJ/data/student_train"

mkdir -p "$LOG" "$RESULTS"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG/full_pipeline.log"; }

# ── Find GPUs with most free memory ──
find_free_gpus() {
    local N=${1:-2}
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | \
        sort -t',' -k2 -nr | head -$N | awk -F',' '{print $1}' | tr -d ' ' | \
        paste -sd',' -
}
# Single best GPU for eval (7B model fits on 1 GPU)
find_best_gpu() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | \
        sort -t',' -k2 -nr | head -1 | awk -F',' '{print $1}' | tr -d ' '
}

# ── Run all 5 benchmarks on a model ──
run_all_benchmarks() {
    local MODEL_PATH="$1"
    local LABEL="$2"
    local GPUS="$3"

    log "Evaluating $LABEL on GPUs $GPUS → $MODEL_PATH"

    local BENCHMARKS=("mathif" "indicqa" "xhotpotqa" "mhumaneval" "constructed")
    local DATA_DIRS=(
        "$PROJ/data/student_eval/mathif"
        "$PROJ/data/student_eval/indicqa"
        "$PROJ/data/student_eval/xhotpotqa"
        "$PROJ/data/student_eval/mhumaneval_expert"
        "$PROJ/data/student_eval/constructed_4k"
    )
    local MAX_TOKENS=(512 256 256 512 512)

    for i in "${!BENCHMARKS[@]}"; do
        local bm="${BENCHMARKS[$i]}"
        local data="${DATA_DIRS[$i]}"
        local tok="${MAX_TOKENS[$i]}"

        if [ ! -d "$data" ] || [ -z "$(ls "$data"/*.jsonl 2>/dev/null)" ]; then
            log "  SKIP $bm — no data at $data"
            continue
        fi

        log "  [$bm] starting..."

        local SCRIPT="scripts/eval_all_benchmarks.py"
        if [ "$bm" = "mathif" ]; then
            SCRIPT="scripts/eval_benchmark.py"
        fi

        CUDA_VISIBLE_DEVICES=$GPUS $PY $SCRIPT \
            --benchmark "$bm" \
            --model "$MODEL_PATH" \
            --base-model "Qwen/Qwen2.5-7B" \
            --data-dir "$data" \
            --output "$RESULTS/${bm}_${LABEL}.json" \
            --gpus 0 \
            --max-new-tokens "$tok" \
            2>&1 | tee "$LOG/eval_${bm}_${LABEL}.log"

        if [ $? -eq 0 ]; then
            log "  [$bm] done ✓"
        else
            log "  [$bm] FAILED ✗"
        fi
    done
}

# ── Sanity check results ──
sanity_check() {
    local LABEL="$1"
    log "Sanity checking $LABEL..."
    $PY -c "
import json, sys, pathlib
RESULTS = pathlib.Path('$RESULTS')
label = '$LABEL'
benchmarks = {
    'mathif': ('joint_success_rate', 5.0),
    'indicqa': ('accuracy', 5.0),
    'xhotpotqa': ('accuracy', 5.0),
    'mhumaneval': ('joint_success_rate', 5.0),
    'constructed': ('joint_success_rate', 5.0),
}
for bm, (metric, min_val) in benchmarks.items():
    fp = RESULTS / f'{bm}_{label}.json'
    if not fp.exists():
        print(f'  {bm:20s} — MISSING')
        continue
    data = json.loads(fp.read_text())
    trained = data.get('trained', data)
    val = trained.get(metric, 0)
    status = 'OK' if val >= min_val else 'LOW'
    print(f'  {bm:20s} {metric}: {val:6.1f}%  [{status}]')
print(f'  Sanity check for {label} complete.')
" 2>&1 | tee -a "$LOG/full_pipeline.log"
}

# ── Find best checkpoint in a dir ──
find_checkpoint() {
    local CKPT_DIR="$1"
    local FOUND=""
    # Priority: final > latest resume sub-dir > latest milestone
    if [ -d "$CKPT_DIR/final" ] && ls "$CKPT_DIR/final"/model*.safetensors &>/dev/null; then
        FOUND="$CKPT_DIR/final"
    fi
    if [ -z "$FOUND" ]; then
        for d in $(ls -d "$CKPT_DIR"/resume/e1_p* 2>/dev/null | sort -V); do
            if ls "$d"/model*.safetensors &>/dev/null; then FOUND="$d"; fi
        done
    fi
    if [ -z "$FOUND" ]; then
        for d in $(ls -d "$CKPT_DIR"/milestone_* 2>/dev/null | sort -V); do
            if ls "$d"/model*.safetensors &>/dev/null; then FOUND="$d"; fi
        done
    fi
    echo "$FOUND"
}

# ══════════════════════════════════════════════════════════
log "═══════════════════════════════════════════════════"
log "  FULL PIPELINE START"
log "═══════════════════════════════════════════════════"

# ── PHASE 1: Evaluate Baseline 2 ──
log ""
log "═══ PHASE 1: Baseline 2 Evaluation ═══"

B2_CKPT=$(find_checkpoint "$PROJ/checkpoints/phase2/hard_routing_competence_async")
if [ -z "$B2_CKPT" ]; then
    log "ERROR: No baseline 2 checkpoint found!"
    exit 1
fi
log "B2 checkpoint: $B2_CKPT"

EVAL_GPU=$(find_best_gpu)
log "Using GPU: $EVAL_GPU"
run_all_benchmarks "$B2_CKPT" "baseline2" "$EVAL_GPU"
sanity_check "baseline2"

# ── PHASE 2: Train Baseline 1 ──
log ""
log "═══ PHASE 2: Baseline 1 Training ═══"

# Find 2 GPUs for training (need ~100GB + ~40GB)
TRAIN_GPUS=$(find_free_gpus)
log "Training B1 on GPUs: $TRAIN_GPUS"

# Extract the two GPU indices
GPU_A=$(echo "$TRAIN_GPUS" | cut -d',' -f1)
GPU_B=$(echo "$TRAIN_GPUS" | cut -d',' -f2)

log "Starting baseline 1 training (GPU $GPU_A=student, GPU $GPU_B=teacher+replica)..."

CUDA_VISIBLE_DEVICES=$TRAIN_GPUS $PY scripts/opd_train_async.py \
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
    2>&1 | tee "$PROJ/baseline1/logs/train.log"

if [ $? -eq 0 ]; then
    log "Baseline 1 training COMPLETE ✓"
else
    log "WARNING: Baseline 1 training exited with error — will evaluate last checkpoint"
fi

# ── PHASE 3: Evaluate Baseline 1 ──
log ""
log "═══ PHASE 3: Baseline 1 Evaluation ═══"

B1_CKPT=$(find_checkpoint "$PROJ/checkpoints/phase2/single_generalist_async")
if [ -z "$B1_CKPT" ]; then
    log "ERROR: No baseline 1 checkpoint found!"
    exit 1
fi
log "B1 checkpoint: $B1_CKPT"

EVAL_GPU=$(find_best_gpu)
log "Using GPU: $EVAL_GPU"
run_all_benchmarks "$B1_CKPT" "baseline1" "$EVAL_GPU"
sanity_check "baseline1"

# ── Done ──
log ""
log "═══════════════════════════════════════════════════"
log "  FULL PIPELINE COMPLETE"
log "  Results: $RESULTS/"
log "═══════════════════════════════════════════════════"
