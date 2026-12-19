#!/bin/bash
# Self-contained launcher: downloads data + runs all benchmarks on separate GPUs.
# MathIF already running on GPU 3. This handles: IndicQA (GPU 1), XHotpotQA (GPU 2), mHumanEval (GPU 4).
# Run: nohup bash launch_all.sh > logs/all_benchmarks.log 2>&1 &
set -uo pipefail

PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
PY_DL=/mnt/md0/karthika/anaconda3/bin/python
P=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
O=$P/logs/eval_results
mkdir -p "$O" "$P/logs"
cd "$P"

BM="Qwen/Qwen2.5-7B"
TM="AjayRangoji/single-generalist-opd"

echo "=== Multi-Benchmark Pipeline Started: $(date) ==="

# Step 1: Download datasets (use base env which has 'datasets' library)
echo "[download] Starting dataset downloads..."
$PY_DL -I scripts/download_benchmarks.py 2>&1
echo "[download] Done at $(date)"

# Step 2: Run each benchmark on its own GPU, both models sequentially per GPU
# IndicQA on GPU 1
run_bench() {
  local bench=$1 gpu=$2 ddir=$3 log=$P/logs/eval_${bench}.log
  echo "[${bench}] GPU=${gpu} started $(date)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/eval_all_benchmarks.py \
    --benchmark "$bench" --model "$TM" --data-dir "$ddir" \
    --output "$O/${bench}_trained.json" --gpus 0 --skip-base >> "$log" 2>&1
  echo "[${bench}] trained done $(date)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/eval_all_benchmarks.py \
    --benchmark "$bench" --model "$BM" --data-dir "$ddir" \
    --output "$O/${bench}_base.json" --gpus 0 --skip-base >> "$log" 2>&1
  echo "[${bench}] base done $(date)" | tee -a "$log"
}

IQ=$P/data/student_eval/indicqa
XH=$P/data/student_eval/xhotpotqa
MH=$P/data/student_eval/mhumaneval_expert

[ -d "$IQ" ] && run_bench indicqa 1 "$IQ" &
[ -d "$XH" ] && run_bench xhotpotqa 2 "$XH" &
[ -d "$MH" ] && run_bench mhumaneval 4 "$MH" &

wait
echo "=== All benchmarks finished: $(date) ==="
echo "Results in $O/"
ls -la "$O/"
