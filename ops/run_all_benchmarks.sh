#!/bin/bash
# Master script: download datasets, then run ALL benchmarks on both models.
# MathIF is already running on GPU 3 via run_eval.sh.
# This script runs: IndicQA (GPU 1), XHotpotQA (GPU 2), mHumanEval-Expert (GPU 4).
#
# Usage: nohup bash run_all_benchmarks.sh > logs/all_benchmarks.log 2>&1 &
set -euo pipefail

PYTHON=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
OUTDIR=$PROJ/logs/eval_results
LOGDIR=$PROJ/logs
mkdir -p "$OUTDIR" "$LOGDIR"

cd "$PROJ"

BASE_MODEL="Qwen/Qwen2.5-7B"
TRAINED_MODEL="AjayRangoji/single-generalist-opd"

echo "=========================================="
echo "  Multi-Benchmark Evaluation Pipeline"
echo "  Started: $(date)"
echo "=========================================="

# ── Step 1: Download all datasets ──
echo ""
echo "[STEP 1] Downloading benchmark datasets..."
echo "$(date)"
$PYTHON -I scripts/download_benchmarks.py 2>&1 | tee "$LOGDIR/download.log"
echo "[STEP 1 DONE] Downloads complete at $(date)"

# ── Step 2: Launch benchmarks in parallel on different GPUs ──
echo ""
echo "[STEP 2] Launching benchmark evaluations in parallel..."
echo "$(date)"

# Function to run one benchmark (both models) on a specific GPU
run_benchmark() {
    local bench=$1
    local gpu=$2
    local data_dir=$3
    local log_file="$LOGDIR/eval_${bench}.log"

    echo "[${bench}] Starting on GPU ${gpu}..."

    # Run trained model
    echo "[${bench}] Evaluating TRAINED model..." >> "$log_file"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -I scripts/eval_all_benchmarks.py \
        --benchmark "$bench" \
        --model "$TRAINED_MODEL" \
        --data-dir "$data_dir" \
        --output "$OUTDIR/${bench}_trained.json" \
        --gpus 0 \
        --skip-base \
        >> "$log_file" 2>&1

    echo "[${bench}] Trained model done." >> "$log_file"

    # Run base model
    echo "[${bench}] Evaluating BASE model..." >> "$log_file"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -I scripts/eval_all_benchmarks.py \
        --benchmark "$bench" \
        --model "$BASE_MODEL" \
        --data-dir "$data_dir" \
        --output "$OUTDIR/${bench}_base.json" \
        --gpus 0 \
        --skip-base \
        >> "$log_file" 2>&1

    echo "[${bench}] BASE model done." >> "$log_file"
    echo "[${bench}] ALL DONE at $(date)" >> "$log_file"
    echo "[${bench}] COMPLETED on GPU ${gpu} at $(date)"
}

# Check data directories exist
INDICQA_DIR="$PROJ/data/student_eval/indicqa"
XHOTPOTQA_DIR="$PROJ/data/student_eval/xhotpotqa"
MHUMANEVAL_DIR="$PROJ/data/student_eval/mhumaneval_expert"

# Launch benchmarks in parallel
if [ -d "$INDICQA_DIR" ] && [ "$(ls -A $INDICQA_DIR 2>/dev/null)" ]; then
    run_benchmark "indicqa" 1 "$INDICQA_DIR" &
    PID_INDICQA=$!
    echo "  IndicQA: PID=$PID_INDICQA, GPU=1"
else
    echo "  WARNING: IndicQA data not found at $INDICQA_DIR"
    PID_INDICQA=""
fi

if [ -d "$XHOTPOTQA_DIR" ] && [ "$(ls -A $XHOTPOTQA_DIR 2>/dev/null)" ]; then
    run_benchmark "xhotpotqa" 2 "$XHOTPOTQA_DIR" &
    PID_XHOTPOTQA=$!
    echo "  XHotpotQA: PID=$PID_XHOTPOTQA, GPU=2"
else
    echo "  WARNING: XHotpotQA data not found at $XHOTPOTQA_DIR"
    PID_XHOTPOTQA=""
fi

if [ -d "$MHUMANEVAL_DIR" ] && [ "$(ls -A $MHUMANEVAL_DIR 2>/dev/null)" ]; then
    run_benchmark "mhumaneval" 4 "$MHUMANEVAL_DIR" &
    PID_MHUMANEVAL=$!
    echo "  mHumanEval: PID=$PID_MHUMANEVAL, GPU=4"
else
    echo "  WARNING: mHumanEval data not found at $MHUMANEVAL_DIR"
    PID_MHUMANEVAL=""
fi

echo ""
echo "  Waiting for all benchmarks to complete..."

# Wait for all
FAILED=0
for PID_VAR in PID_INDICQA PID_XHOTPOTQA PID_MHUMANEVAL; do
    PID=${!PID_VAR}
    if [ -n "$PID" ]; then
        if wait $PID; then
            echo "  $PID_VAR ($PID) completed successfully"
        else
            echo "  $PID_VAR ($PID) FAILED"
            FAILED=1
        fi
    fi
done

echo ""
echo "=========================================="
echo "[STEP 2 DONE] All benchmarks finished at $(date)"
echo "=========================================="

# ── Step 3: Print combined results ──
echo ""
echo "[STEP 3] Combined Results Summary"
echo "=========================================="

$PYTHON -I -c "
import json, os, sys

outdir = '$OUTDIR'
benchmarks = ['indicqa', 'xhotpotqa', 'mhumaneval']

print()
print('='*80)
print('  MULTI-BENCHMARK RESULTS: Base (Qwen2.5-7B) vs Trained (single-generalist-opd)')
print('='*80)

# Also check for MathIF results
mathif_base = os.path.join(outdir, 'mathif_full_base.json')
mathif_trained = os.path.join(outdir, 'mathif_full_trained.json')
has_mathif = os.path.exists(mathif_base) and os.path.exists(mathif_trained)

if has_mathif:
    b = json.load(open(mathif_base))
    t = json.load(open(mathif_trained))
    bt = b.get('trained', b)
    tt = t.get('trained', t)
    print(f\"\"\"
  MathIF (420 samples)
    {'Metric':<30s} {'Base':>8s}  {'Trained':>8s}  {'Delta':>8s}
    {'-'*30} {'-'*8}  {'-'*8}  {'-'*8}
    {'Math Accuracy (%)':<30s} {bt.get('math_accuracy',0):>8.1f}  {tt.get('math_accuracy',0):>8.1f}  {tt.get('math_accuracy',0)-bt.get('math_accuracy',0):>+8.1f}
    {'IF Satisfaction (%)':<30s} {bt.get('if_accuracy',0):>8.1f}  {tt.get('if_accuracy',0):>8.1f}  {tt.get('if_accuracy',0)-bt.get('if_accuracy',0):>+8.1f}
    {'JOINT SUCCESS (%)':<30s} {bt.get('joint_success_rate',0):>8.1f}  {tt.get('joint_success_rate',0):>8.1f}  {tt.get('joint_success_rate',0)-bt.get('joint_success_rate',0):>+8.1f}
\"\"\")

for bench in benchmarks:
    trained_f = os.path.join(outdir, f'{bench}_trained.json')
    base_f = os.path.join(outdir, f'{bench}_base.json')

    if not os.path.exists(trained_f):
        print(f'  {bench}: NO RESULTS (trained file missing)')
        continue

    t = json.load(open(trained_f))
    tr = t.get('trained', t)

    if os.path.exists(base_f):
        b = json.load(open(base_f))
        br = b.get('trained', b)
    else:
        br = None

    n = tr.get('n_samples', 0)
    print(f'  {tr.get(\"benchmark\", bench)} ({n} samples)')

    if bench in ('indicqa', 'xhotpotqa'):
        ta = tr.get('accuracy', 0)
        tf1 = tr.get('mean_f1', 0)
        if br:
            ba = br.get('accuracy', 0)
            bf1 = br.get('mean_f1', 0)
            print(f\"    {'Metric':<30s} {'Base':>8s}  {'Trained':>8s}  {'Delta':>8s}\")
            print(f\"    {'-'*30} {'-'*8}  {'-'*8}  {'-'*8}\")
            print(f\"    {'Answer Accuracy (%)':<30s} {ba:>8.1f}  {ta:>8.1f}  {ta-ba:>+8.1f}\")
            print(f\"    {'Mean F1 (%)':<30s} {bf1:>8.1f}  {tf1:>8.1f}  {tf1-bf1:>+8.1f}\")
        else:
            print(f'    Accuracy: {ta:.1f}%  |  Mean F1: {tf1:.1f}%')

    elif bench == 'mhumaneval':
        tc = tr.get('code_accuracy', 0)
        tl = tr.get('lang_accuracy', 0)
        tj = tr.get('joint_success_rate', 0)
        if br:
            bc = br.get('code_accuracy', 0)
            bl = br.get('lang_accuracy', 0)
            bj = br.get('joint_success_rate', 0)
            print(f\"    {'Metric':<30s} {'Base':>8s}  {'Trained':>8s}  {'Delta':>8s}\")
            print(f\"    {'-'*30} {'-'*8}  {'-'*8}  {'-'*8}\")
            print(f\"    {'Code Correct (%)':<30s} {bc:>8.1f}  {tc:>8.1f}  {tc-bc:>+8.1f}\")
            print(f\"    {'Language Correct (%)':<30s} {bl:>8.1f}  {tl:>8.1f}  {tl-bl:>+8.1f}\")
            print(f\"    {'JOINT SUCCESS (%)':<30s} {bj:>8.1f}  {tj:>8.1f}  {tj-bj:>+8.1f}\")
        else:
            print(f'    Code: {tc:.1f}%  |  Lang: {tl:.1f}%  |  Joint: {tj:.1f}%')

    print()

print('='*80)
print('  Results saved in: $OUTDIR/')
print('='*80)
" 2>&1

echo ""
echo "=========================================="
echo "ALL DONE at $(date)"
echo "Results in: $OUTDIR/"
echo "=========================================="
