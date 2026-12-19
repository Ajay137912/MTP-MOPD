#!/bin/bash
# Full MathIF evaluation: smoke test, then base vs trained (single_generalist OPD)
# Run with: nohup bash run_eval.sh > logs/eval_run.log 2>&1 &
set -euo pipefail

PYTHON=/mnt/md0/karthika/anaconda3/envs/repro/bin/python
PROJ=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
OUTDIR=$PROJ/logs/eval_results
mkdir -p "$OUTDIR"

export CUDA_VISIBLE_DEVICES=3
cd "$PROJ"

echo "=========================================="
echo "MathIF Evaluation Pipeline"
echo "Started: $(date)"
echo "GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "=========================================="

# ── Step 1: Smoke test (20 samples, base model only) ──
echo ""
echo "[STEP 1] Smoke test — 20 samples on base model"
echo "$(date)"
$PYTHON -I scripts/eval_benchmark.py \
    --model Qwen/Qwen2.5-7B \
    --benchmark mathif \
    --data-dir data/student_eval/mathif_raw \
    --output "$OUTDIR/mathif_smoke_base.json" \
    --gpus 0 \
    --smoke \
    --skip-base

echo ""
echo "[STEP 1] Smoke test — 20 samples on trained model"
echo "$(date)"
$PYTHON -I scripts/eval_benchmark.py \
    --model AjayRangoji/single-generalist-opd \
    --benchmark mathif \
    --data-dir data/student_eval/mathif_raw \
    --output "$OUTDIR/mathif_smoke_trained.json" \
    --gpus 0 \
    --smoke \
    --skip-base

echo ""
echo "=========================================="
echo "[STEP 1 DONE] Smoke tests complete at $(date)"
echo "=========================================="
echo ""

# ── Step 2: Full MathIF run — base model (420 samples) ──
echo "[STEP 2] Full MathIF — base model (Qwen2.5-7B), 420 samples"
echo "$(date)"
$PYTHON -I scripts/eval_benchmark.py \
    --model Qwen/Qwen2.5-7B \
    --benchmark mathif \
    --data-dir data/student_eval/mathif_raw \
    --output "$OUTDIR/mathif_full_base.json" \
    --gpus 0 \
    --skip-base

echo ""
echo "[STEP 2 DONE] Base model done at $(date)"
echo ""

# ── Step 3: Full MathIF run — trained model (420 samples) ──
echo "[STEP 3] Full MathIF — trained model (single-generalist-opd), 420 samples"
echo "$(date)"
$PYTHON -I scripts/eval_benchmark.py \
    --model AjayRangoji/single-generalist-opd \
    --benchmark mathif \
    --data-dir data/student_eval/mathif_raw \
    --output "$OUTDIR/mathif_full_trained.json" \
    --gpus 0 \
    --skip-base

echo ""
echo "[STEP 3 DONE] Trained model done at $(date)"
echo ""

# ── Step 4: Print comparison table ──
echo "=========================================="
echo "[STEP 4] Comparison Table"
echo "=========================================="
$PYTHON -I -c "
import json, sys
base = json.load(open('$OUTDIR/mathif_full_base.json'))
trn = json.load(open('$OUTDIR/mathif_full_trained.json'))

# Extract trained results from the 'trained' key
b = base.get('trained', base)
t = trn.get('trained', trn)

print()
print('='*72)
print('  MathIF — Qwen2.5-7B (base) vs single-generalist-opd (trained)')
print('='*72)
print(f\"  {'Metric':<30s} {'Base':>8s}  {'Trained':>8s}  {'Delta':>8s}\")
print(f\"  {'-'*30} {'-'*8}  {'-'*8}  {'-'*8}\")

for m in ['math_accuracy', 'if_accuracy', 'joint_success_rate']:
    bv = b.get(m, 0)
    tv = t.get(m, 0)
    label = m.replace('_', ' ').title()
    print(f'  {label:<30s} {bv:>8.1f}  {tv:>8.1f}  {tv-bv:>+8.1f}')

print()
print('  Per Source:')
print(f\"  {'Source':<20s} {'n':>4s}  {'Base J%':>8s}  {'Trn J%':>8s}  {'Delta':>8s}\")
print(f\"  {'-'*20} {'-'*4}  {'-'*8}  {'-'*8}  {'-'*8}\")
all_src = sorted(set(list(b.get('by_source',{}).keys()) + list(t.get('by_source',{}).keys())))
for src in all_src:
    bs = b.get('by_source',{}).get(src,{})
    ts = t.get('by_source',{}).get(src,{})
    bn = bs.get('n',0); bj = bs.get('joint_pct',0)
    tn = ts.get('n',0); tj = ts.get('joint_pct',0)
    print(f'  {src:<20s} {max(bn,tn):>4d}  {bj:>8.1f}  {tj:>8.1f}  {tj-bj:>+8.1f}')

print()
print('  Per Constraint Type:')
print(f\"  {'Constraint':<45s} {'Base%':>6s} {'Trn%':>6s} {'Delta':>6s}\")
print(f\"  {'-'*45} {'-'*6} {'-'*6} {'-'*6}\")
all_ct = sorted(set(list(b.get('by_constraint_type',{}).keys()) + list(t.get('by_constraint_type',{}).keys())))
for ct in all_ct:
    bc = b.get('by_constraint_type',{}).get(ct,{})
    tc = t.get('by_constraint_type',{}).get(ct,{})
    bp = bc.get('pct',0); tp = tc.get('pct',0)
    print(f'  {ct:<45s} {bp:>6.1f} {tp:>6.1f} {tp-bp:>+6.1f}')

print('='*72)
"

echo ""
echo "=========================================="
echo "ALL DONE at $(date)"
echo "Results in: $OUTDIR/"
echo "  mathif_smoke_base.json"
echo "  mathif_smoke_trained.json"
echo "  mathif_full_base.json"
echo "  mathif_full_trained.json"
echo "=========================================="
