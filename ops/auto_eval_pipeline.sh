#!/bin/bash
# Auto-Eval Pipeline: baseline 2 → eval → sanity check → baseline 1 → eval → sanity check
#
# Run this AFTER baseline 2 finishes (or it waits for the checkpoint).
# Usage: bash auto_eval_pipeline.sh [--skip-baseline2-eval] [--skip-baseline1]
set -euo pipefail

PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
EVAL_GPUS="1,6"  # same GPUs freed after training
LOG=$PROJ/logs/auto_eval
RESULTS=$PROJ/logs/eval_results

export BIG="$PROJ"
export PROJ="$PROJ"

mkdir -p "$LOG" "$RESULTS"

echo "============================================================" | tee "$LOG/pipeline.log"
echo "  Auto-Eval Pipeline — $(date)" | tee -a "$LOG/pipeline.log"
echo "============================================================" | tee -a "$LOG/pipeline.log"

# ── Locate baseline 2 final checkpoint ──
B2_CKPT_DIR="$PROJ/checkpoints/phase2/hard_routing_competence_async"
echo "Looking for baseline 2 checkpoint in $B2_CKPT_DIR..." | tee -a "$LOG/pipeline.log"

B2_FINAL=""
# Priority: final > latest resume sub-dir > latest milestone
# 1. Check for final/ (normal completion)
if [ -d "$B2_CKPT_DIR/final" ] && ls "$B2_CKPT_DIR/final"/model*.safetensors &>/dev/null; then
    B2_FINAL="$B2_CKPT_DIR/final"
fi
# 2. Check resume sub-dirs (e.g. resume/e1_p0007000/) — pick latest by name
if [ -z "$B2_FINAL" ]; then
    for d in $(ls -d "$B2_CKPT_DIR"/resume/e1_p* 2>/dev/null | sort -V); do
        if ls "$d"/model*.safetensors &>/dev/null; then
            B2_FINAL="$d"
        fi
    done
fi
# 3. Check milestone dirs
if [ -z "$B2_FINAL" ]; then
    for d in $(ls -d "$B2_CKPT_DIR"/milestone_* 2>/dev/null | sort -V); do
        if ls "$d"/model*.safetensors &>/dev/null; then
            B2_FINAL="$d"
        fi
    done
fi

if [ -z "$B2_FINAL" ]; then
    echo "ERROR: No baseline 2 checkpoint found in $B2_CKPT_DIR" | tee -a "$LOG/pipeline.log"
    exit 1
fi
echo "Baseline 2 checkpoint: $B2_FINAL" | tee -a "$LOG/pipeline.log"

# ── Eval data directories ──
MATHIF_DATA="$PROJ/data/student_eval/mathif"
INDICQA_DATA="$PROJ/data/student_eval/indicqa"
XHOTPOTQA_DATA="$PROJ/data/student_eval/xhotpotqa"
MHUMANEVAL_DATA="$PROJ/data/student_eval/mhumaneval_expert"
CONSTRUCTED_DATA="$PROJ/data/student_eval/constructed_4k"

# Verify data exists
for dir_name in "$MATHIF_DATA" "$INDICQA_DATA" "$XHOTPOTQA_DATA" "$MHUMANEVAL_DATA"; do
    if [ ! -d "$dir_name" ] || [ -z "$(ls "$dir_name"/*.jsonl 2>/dev/null)" ]; then
        echo "WARNING: Missing eval data: $dir_name" | tee -a "$LOG/pipeline.log"
    fi
done

# Use constructed_4k if it exists, else fallback to constructed_1k
if [ ! -d "$CONSTRUCTED_DATA" ] || [ -z "$(ls "$CONSTRUCTED_DATA"/*.jsonl 2>/dev/null)" ]; then
    CONSTRUCTED_DATA="$PROJ/data/student_eval/constructed_1k"
    echo "Using fallback constructed data: $CONSTRUCTED_DATA" | tee -a "$LOG/pipeline.log"
fi

# ── Function: run all 5 benchmarks ──
run_all_benchmarks() {
    local MODEL_PATH="$1"
    local LABEL="$2"  # e.g., "baseline2" or "baseline1"
    local BASE_MODEL="Qwen/Qwen2.5-7B"

    echo "" | tee -a "$LOG/pipeline.log"
    echo "────────────────────────────────────────────────────────" | tee -a "$LOG/pipeline.log"
    echo "  Evaluating: $LABEL → $MODEL_PATH" | tee -a "$LOG/pipeline.log"
    echo "────────────────────────────────────────────────────────" | tee -a "$LOG/pipeline.log"

    # 1. MathIF
    echo "[$(date +%H:%M)] Running MathIF eval..." | tee -a "$LOG/pipeline.log"
    CUDA_VISIBLE_DEVICES=$EVAL_GPUS $PY scripts/eval_benchmark.py \
        --benchmark mathif \
        --model "$MODEL_PATH" \
        --base-model "$BASE_MODEL" \
        --data-dir "$MATHIF_DATA" \
        --output "$RESULTS/mathif_${LABEL}.json" \
        --gpus 0,1 \
        --max-new-tokens 512 \
        2>&1 | tee "$LOG/eval_mathif_${LABEL}.log"

    # 2. IndicQA
    echo "[$(date +%H:%M)] Running IndicQA eval..." | tee -a "$LOG/pipeline.log"
    CUDA_VISIBLE_DEVICES=$EVAL_GPUS $PY scripts/eval_all_benchmarks.py \
        --benchmark indicqa \
        --model "$MODEL_PATH" \
        --base-model "$BASE_MODEL" \
        --data-dir "$INDICQA_DATA" \
        --output "$RESULTS/indicqa_${LABEL}.json" \
        --gpus 0,1 \
        --max-new-tokens 256 \
        2>&1 | tee "$LOG/eval_indicqa_${LABEL}.log"

    # 3. XHotpotQA
    echo "[$(date +%H:%M)] Running XHotpotQA eval..." | tee -a "$LOG/pipeline.log"
    CUDA_VISIBLE_DEVICES=$EVAL_GPUS $PY scripts/eval_all_benchmarks.py \
        --benchmark xhotpotqa \
        --model "$MODEL_PATH" \
        --base-model "$BASE_MODEL" \
        --data-dir "$XHOTPOTQA_DATA" \
        --output "$RESULTS/xhotpotqa_${LABEL}.json" \
        --gpus 0,1 \
        --max-new-tokens 256 \
        2>&1 | tee "$LOG/eval_xhotpotqa_${LABEL}.log"

    # 4. mHumanEval-Expert
    echo "[$(date +%H:%M)] Running mHumanEval-Expert eval..." | tee -a "$LOG/pipeline.log"
    CUDA_VISIBLE_DEVICES=$EVAL_GPUS $PY scripts/eval_all_benchmarks.py \
        --benchmark mhumaneval \
        --model "$MODEL_PATH" \
        --base-model "$BASE_MODEL" \
        --data-dir "$MHUMANEVAL_DATA" \
        --output "$RESULTS/mhumaneval_${LABEL}.json" \
        --gpus 0,1 \
        --max-new-tokens 512 \
        2>&1 | tee "$LOG/eval_mhumaneval_${LABEL}.log"

    # 5. Constructed
    echo "[$(date +%H:%M)] Running Constructed eval..." | tee -a "$LOG/pipeline.log"
    CUDA_VISIBLE_DEVICES=$EVAL_GPUS $PY scripts/eval_all_benchmarks.py \
        --benchmark constructed \
        --model "$MODEL_PATH" \
        --base-model "$BASE_MODEL" \
        --data-dir "$CONSTRUCTED_DATA" \
        --output "$RESULTS/constructed_${LABEL}.json" \
        --gpus 0,1 \
        --max-new-tokens 512 \
        2>&1 | tee "$LOG/eval_constructed_${LABEL}.log"

    echo "[$(date +%H:%M)] All benchmarks complete for $LABEL" | tee -a "$LOG/pipeline.log"
}

# ── Function: sanity check results ──
sanity_check() {
    local LABEL="$1"
    echo "" | tee -a "$LOG/pipeline.log"
    echo "Sanity checking $LABEL results..." | tee -a "$LOG/pipeline.log"

    $PY -c "
import json, sys, pathlib

RESULTS = pathlib.Path('$RESULTS')
label = '$LABEL'
ok = True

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
        print(f'  WARN: {bm} results missing')
        continue
    data = json.loads(fp.read_text())
    trained = data.get('trained', data)
    val = trained.get(metric, 0)
    status = 'OK' if val >= min_val else 'LOW'
    if status == 'LOW':
        ok = False
    print(f'  {bm:20s} {metric}: {val:6.1f}%  [{status}]')

if ok:
    print(f'\n  SANITY CHECK PASSED for {label}')
    sys.exit(0)
else:
    print(f'\n  WARNING: Some metrics below threshold for {label}')
    sys.exit(0)  # Don't block pipeline
" 2>&1 | tee -a "$LOG/pipeline.log"
}

# ══════════════════════════════════════════════════
#  BASELINE 2 EVAL
# ══════════════════════════════════════════════════
echo "" | tee -a "$LOG/pipeline.log"
echo "═══ PHASE 1: Baseline 2 Evaluation ═══" | tee -a "$LOG/pipeline.log"
run_all_benchmarks "$B2_FINAL" "baseline2"
sanity_check "baseline2"

# ══════════════════════════════════════════════════
#  BASELINE 1 TRAINING + EVAL
# ══════════════════════════════════════════════════
echo "" | tee -a "$LOG/pipeline.log"
echo "═══ PHASE 2: Launching Baseline 1 Training ═══" | tee -a "$LOG/pipeline.log"
echo "Starting baseline 1 training at $(date)..." | tee -a "$LOG/pipeline.log"

bash "$PROJ/launch_baseline1.sh" 2>&1 | tee "$LOG/baseline1_train.log"

echo "Baseline 1 training complete at $(date)" | tee -a "$LOG/pipeline.log"

# Find baseline 1 checkpoint
B1_CKPT_DIR="$PROJ/checkpoints/phase2/single_generalist_async"
B1_FINAL=""
if [ -d "$B1_CKPT_DIR/final" ] && ls "$B1_CKPT_DIR/final"/model*.safetensors &>/dev/null; then
    B1_FINAL="$B1_CKPT_DIR/final"
fi
if [ -z "$B1_FINAL" ]; then
    for d in $(ls -d "$B1_CKPT_DIR"/resume/e1_p* 2>/dev/null | sort -V); do
        if ls "$d"/model*.safetensors &>/dev/null; then
            B1_FINAL="$d"
        fi
    done
fi
if [ -z "$B1_FINAL" ]; then
    for d in $(ls -d "$B1_CKPT_DIR"/milestone_* 2>/dev/null | sort -V); do
        if ls "$d"/model*.safetensors &>/dev/null; then
            B1_FINAL="$d"
        fi
    done
fi

if [ -z "$B1_FINAL" ]; then
    echo "ERROR: No baseline 1 checkpoint found in $B1_CKPT_DIR" | tee -a "$LOG/pipeline.log"
    exit 1
fi

echo "" | tee -a "$LOG/pipeline.log"
echo "═══ PHASE 3: Baseline 1 Evaluation ═══" | tee -a "$LOG/pipeline.log"
run_all_benchmarks "$B1_FINAL" "baseline1"
sanity_check "baseline1"

echo "" | tee -a "$LOG/pipeline.log"
echo "============================================================" | tee -a "$LOG/pipeline.log"
echo "  AUTO-EVAL PIPELINE COMPLETE — $(date)" | tee -a "$LOG/pipeline.log"
echo "============================================================" | tee -a "$LOG/pipeline.log"
