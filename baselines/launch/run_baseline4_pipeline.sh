#!/bin/bash
# Only baseline 3: verified smoke -> full training -> five paired evals -> report -> stop.
set -euo pipefail
PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PY=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
cd "$PROJ"
export BIG="$PROJ" PROJ
export OPD_OUTPUT_ROOT="$PROJ/baseline4"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,7}"
LOG="$PROJ/baseline4/logs"
RESULTS="$PROJ/baseline4/eval_results"
CONTROL="$PROJ/scripts/baseline4_control.py"
mkdir -p "$LOG" "$RESULTS"
exec 9>"$PROJ/baseline4/.pipeline.lock"
flock -n 9 || { echo 'Another baseline4 pipeline holds the lock'; exit 1; }
exec > >(tee -a "$LOG/pipeline.log") 2>&1
stage=PRELAUNCH
on_error() {
    local code=$?
    trap - ERR
    "$PY" "$CONTROL" status "${stage}_FAILED" "Pipeline exit $code at $stage. Stopped; no automatic retry or further launches. See baseline4/logs/pipeline.log."
    exit "$code"
}
trap on_error ERR
"$PY" "$PROJ/scripts/baseline4_monitor.py" "$$" &
monitor_pid=$!
stop_monitor() { kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; }
trap stop_monitor EXIT
"$PY" "$CONTROL" check-smoke
"$PY" "$CONTROL" release-smoke
stage=TRAINING
bash "$PROJ/launch_baseline4.sh" 2>&1 | tee "$LOG/train_full.log"
"$PY" "$CONTROL" verify full
"$PY" "$CONTROL" status TRAINING_COMPLETED 'Full epoch and final model verified; beginning all five composite benchmarks with paired base evaluations.'
CKPT="$PROJ/baseline4/checkpoints/phase2/uniform_async/final"
BASE="$PROJ/models/student_base"

# Select again for every evaluation; all inference workers exit between models.
find_best_gpu() {
    "$PY" - <<'PY'
import os, subprocess
allowed = set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.total', '--format=csv,noheader,nounits'], text=True)
rows = [tuple(int(x.strip()) for x in line.split(',')) for line in raw.splitlines()]
eligible = [r for r in rows if str(r[0]) in allowed and r[1] > 0.70 * r[2] + 2048]
if not eligible:
    raise SystemExit('No GPU has sufficient free memory for evaluation; stop without relaunching.')
print(max(eligible, key=lambda r: r[1])[0])
PY
}
stage=EVALUATION
benchmarks=(mathif indicqa xhotpotqa mhumaneval constructed)
data_dirs=(mathif indicqa xhotpotqa mhumaneval_expert constructed_4k)
tokens=(512 256 256 512 512)
for i in "${!benchmarks[@]}"; do
    bm="${benchmarks[$i]}"
    script="$PROJ/scripts/eval_all_benchmarks.py"
    if [ "$bm" = mathif ]; then script="$PROJ/scripts/eval_benchmark.py"; fi
    "$PY" "$CONTROL" status EVALUATING "Starting $bm: trained and base, existing data only."
    complete=1
    for variant in trained base; do
        model="$CKPT"
        if [ "$variant" = base ]; then model="$BASE"; fi
        gpu=$(find_best_gpu)
        if CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$script" \
            --benchmark "$bm" --model "$model" --base-model "$BASE" \
            --data-dir "$PROJ/data/student_eval/${data_dirs[$i]}" \
            --output "$RESULTS/${bm}_${variant}.json" --skip-base \
            --gpus 0 --max-new-tokens "${tokens[$i]}" \
            2>&1 | tee "$LOG/eval_${bm}_${variant}.log"; then
            echo "Completed $bm $variant on GPU $gpu"
        else
            complete=0
            "$PY" "$CONTROL" status EVALUATION_ERROR "$bm $variant failed; continuing remaining benchmarks, no retry."
        fi
    done
    if [ "$complete" -eq 1 ]; then
        "$PY" - "$bm" <<'PY'
import json, pathlib, sys
bm=sys.argv[1]
root=pathlib.Path('baseline4/eval_results')
t=json.loads((root/f'{bm}_trained.json').read_text())
b=json.loads((root/f'{bm}_base.json').read_text())
output={'benchmark':bm,'trained':t['trained'],'base':b['trained']}
for source, key in [(t,'trained_per_sample'),(b,'base_per_sample')]:
    if 'trained_per_sample' in source: output[key]=source['trained_per_sample']
(root/f'{bm}_baseline4.json').write_text(json.dumps(output,indent=2)+'\n')
PY
        "$PY" "$CONTROL" status EVALUATED "$bm trained and base completed; paired result saved."
    fi
done
stage=SANITY_AND_RESULTS
"$PY" "$CONTROL" status SANITY_CHECK 'Comparing trained >= actual base on all five primary composite metrics; all five must be complete and >=2 must pass.'
# report writes both result artifacts and final progress even when sanity fails.
trap - ERR
if "$PY" "$CONTROL" report; then code=0; else code=$?; fi
echo "Baseline 4 stopped with exit $code. No further launches."
exit "$code"
