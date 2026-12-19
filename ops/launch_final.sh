#!/bin/bash
# Final master launcher: setup data + eval all benchmarks on separate GPUs.
# MathIF already running on GPU 3. This handles the rest on GPUs 1, 2, 4.
# Usage: nohup bash launch_final.sh > logs/final.log 2>&1 &
set -uo pipefail

PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
PY_DL=/mnt/md0/karthika/anaconda3/bin/python
P=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
O=$P/logs/eval_results
mkdir -p "$O" "$P/logs"
cd "$P"

BM="Qwen/Qwen2.5-7B"
TM="AjayRangoji/single-generalist-opd"

echo "=== FINAL Pipeline Started: $(date) ==="

# Step 1: Quick dataset setup
echo "[setup] Preparing datasets..."
$PY_DL scripts/quick_setup.py 2>&1
echo "[setup] Done at $(date)"

# Step 2: Run eval benchmarks in parallel
echo ""
echo "[eval] Launching evaluations..."

run_bench() {
    local bench=$1 gpu=$2 ddir=$3 log=$P/logs/eval_${bench}.log

    if [ ! -d "$ddir" ] || [ -z "$(ls -A "$ddir" 2>/dev/null)" ]; then
        echo "[${bench}] SKIP: no data at $ddir" | tee -a "$log"
        return 1
    fi

    echo "[${bench}] GPU=${gpu} started $(date)" | tee -a "$log"

    # Trained model
    if [ ! -f "$O/${bench}_trained.json" ]; then
        echo "[${bench}] Running trained model..." | tee -a "$log"
        CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$P/scripts $PY scripts/eval_all_benchmarks.py \
            --benchmark "$bench" --model "$TM" --data-dir "$ddir" \
            --output "$O/${bench}_trained.json" --gpus 0 --skip-base >> "$log" 2>&1
        echo "[${bench}] trained DONE $(date)" | tee -a "$log"
    else
        echo "[${bench}] trained already exists, skipping" | tee -a "$log"
    fi

    # Base model
    if [ ! -f "$O/${bench}_base.json" ]; then
        echo "[${bench}] Running base model..." | tee -a "$log"
        CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$P/scripts $PY scripts/eval_all_benchmarks.py \
            --benchmark "$bench" --model "$BM" --data-dir "$ddir" \
            --output "$O/${bench}_base.json" --gpus 0 --skip-base >> "$log" 2>&1
        echo "[${bench}] base DONE $(date)" | tee -a "$log"
    else
        echo "[${bench}] base already exists, skipping" | tee -a "$log"
    fi

    echo "[${bench}] ALL DONE at $(date)" | tee -a "$log"
}

# Launch in parallel on separate GPUs
run_bench indicqa 1 "$P/data/student_eval/indicqa" &
PID1=$!
run_bench xhotpotqa 2 "$P/data/student_eval/xhotpotqa" &
PID2=$!
run_bench mhumaneval 4 "$P/data/student_eval/mhumaneval_expert" &
PID3=$!

echo "  IndicQA PID=$PID1 (GPU 1)"
echo "  XHotpotQA PID=$PID2 (GPU 2)"
echo "  mHumanEval PID=$PID3 (GPU 4)"

# Wait for all to finish
FAIL=0
wait $PID1 || FAIL=1
wait $PID2 || FAIL=1
wait $PID3 || FAIL=1

echo ""
echo "=== All evaluations finished at $(date) ==="

# Print results summary
echo ""
echo "=== RESULTS ==="
for f in "$O"/*.json; do
    if [ -f "$f" ]; then
        echo "  $(basename $f): $(wc -c < "$f") bytes"
    fi
done

echo ""
echo "=== FINAL Pipeline Complete: $(date) ==="
[ $FAIL -eq 0 ] && echo "STATUS: ALL SUCCESS" || echo "STATUS: SOME FAILURES (check individual logs)"
