#!/bin/bash
# Fix mHumanEval + launch all remaining benchmarks.
# Run after launch_all.sh completes or while it's waiting for data.
# Usage: nohup bash launch_remaining.sh > logs/remaining.log 2>&1 &
set -uo pipefail

PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
PY_DL=/mnt/md0/karthika/anaconda3/bin/python
P=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
O=$P/logs/eval_results
mkdir -p "$O" "$P/logs"
cd "$P"

BM="Qwen/Qwen2.5-7B"
TM="AjayRangoji/single-generalist-opd"

echo "=== Remaining Benchmarks Pipeline Started: $(date) ==="

# Step 1: Fix mHumanEval + XHotpotQA downloads (uses base env with datasets lib)
echo "[step1] Fixing mHumanEval download..."
$PY_DL -I scripts/fix_mhumaneval.py 2>&1
echo "[step1a] mHumanEval done at $(date)"

# Fix XHotpotQA if not downloaded yet
XH_RAW=$P/data/student_eval/xhotpotqa/raw.jsonl
if [ ! -f "$XH_RAW" ] || [ ! -s "$XH_RAW" ]; then
    echo "[step1b] Fixing XHotpotQA download..."
    $PY_DL -I scripts/download_xhotpotqa.py 2>&1
    echo "[step1b] XHotpotQA done at $(date)"
fi

# Step 2: Wait for initial launch_all.sh to finish downloads
echo "[step2] Checking data directories..."
for dir in indicqa xhotpotqa mhumaneval_expert; do
    d=$P/data/student_eval/$dir
    if [ -d "$d" ]; then
        n=$(find "$d" -name "*.jsonl" | wc -l)
        echo "  $dir: $n jsonl files"
    else
        echo "  $dir: NOT FOUND"
    fi
done

# Step 3: Launch benchmarks that haven't been started yet
# Check which ones already have results
run_if_needed() {
    local bench=$1 gpu=$2 ddir=$3 log=$P/logs/eval_${bench}.log

    trained_out="$O/${bench}_trained.json"
    base_out="$O/${bench}_base.json"

    if [ -f "$trained_out" ] && [ -f "$base_out" ]; then
        echo "[${bench}] Already completed, skipping"
        return 0
    fi

    if [ ! -d "$ddir" ] || [ -z "$(ls -A "$ddir" 2>/dev/null)" ]; then
        echo "[${bench}] No data at $ddir, skipping"
        return 1
    fi

    echo "[${bench}] Starting on GPU=${gpu} at $(date)" | tee -a "$log"

    if [ ! -f "$trained_out" ]; then
        echo "[${bench}] Evaluating TRAINED model..." | tee -a "$log"
        CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$P/scripts:${PYTHONPATH:-} $PY scripts/eval_all_benchmarks.py \
            --benchmark "$bench" --model "$TM" --data-dir "$ddir" \
            --output "$trained_out" --gpus 0 --skip-base >> "$log" 2>&1
        echo "[${bench}] Trained model done at $(date)" | tee -a "$log"
    fi

    if [ ! -f "$base_out" ]; then
        echo "[${bench}] Evaluating BASE model..." | tee -a "$log"
        CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$P/scripts:${PYTHONPATH:-} $PY scripts/eval_all_benchmarks.py \
            --benchmark "$bench" --model "$BM" --data-dir "$ddir" \
            --output "$base_out" --gpus 0 --skip-base >> "$log" 2>&1
        echo "[${bench}] Base model done at $(date)" | tee -a "$log"
    fi

    echo "[${bench}] ALL DONE at $(date)" | tee -a "$log"
}

IQ=$P/data/student_eval/indicqa
XH=$P/data/student_eval/xhotpotqa
MH=$P/data/student_eval/mhumaneval_expert

# Launch in parallel on different GPUs
run_if_needed indicqa 1 "$IQ" &
PID1=$!
run_if_needed xhotpotqa 2 "$XH" &
PID2=$!
run_if_needed mhumaneval 4 "$MH" &
PID3=$!

echo "Launched: IndicQA=$PID1 XHotpotQA=$PID2 mHumanEval=$PID3"
wait
echo "=== All remaining benchmarks finished: $(date) ==="

# Print summary
echo ""
echo "=== RESULTS SUMMARY ==="
ls -la "$O/"
echo ""
for f in "$O"/*.json; do
    if [ -f "$f" ]; then
        bench=$(basename "$f" .json)
        n=$($PY -c "import json; d=json.load(open('$f')); t=d.get('trained',d); print(t.get('n_samples',0))" 2>/dev/null || echo "?")
        acc=$($PY -c "import json; d=json.load(open('$f')); t=d.get('trained',d); print(round(t.get('accuracy', t.get('joint_success_rate', t.get('math_accuracy',0))),1))" 2>/dev/null || echo "?")
        echo "  $bench: n=$n, accuracy=$acc%"
    fi
done
