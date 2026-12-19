# Evaluation Progress — Multi-Domain Composite Benchmarks

**Date started**: November 4, 2026  
**Last updated**: November 4, 2026 ~11:40 AM  
**Workspace**: `/mnt/md0/ajay/MTP1_experiment/mtp-experiments`

---

## Results Summary (Trained = AjayRangoji/single-generalist-opd vs Base = Qwen/Qwen2.5-7B)

| Benchmark | Metric | Trained | Base | Delta |
|-----------|--------|---------|------|-------|
| MathIF (420) | Joint success | 8.1% | 2.9% | **+5.2pp** |
| MathIF (420) | Math accuracy | 33.6% | 25.2% | **+8.3pp** |
| MathIF (420) | IF all-satisfied | 24.8% | 18.1% | **+6.7pp** |
| IndicQA (4990) | Accuracy (F1≥0.6) | 60.3% | 26.0% | **+34.3pp** |
| IndicQA (4990) | Mean F1 | 53.1 | 5.5 | **+47.5pp** |
| XHotpotQA (10K/7.4K*) | Accuracy | 10.9% | 6.9% | **+4.0pp** |
| XHotpotQA (10K/7.4K*) | Mean F1 | 12.6 | 2.5 | **+10.1pp** |
| mHumanEval (656) | Code pass@1 | 64.0% | 67.1% | -3.0pp |
| mHumanEval (656) | Language (script) | 0% | 0% | 0 |
| Constructed (279) | Joint success | 23.3% | 21.1% | **+2.2pp** |
| Constructed (279) | Language (script) | 94.4% | 74.4% | **+20.0pp** |
| Constructed (279) | IF all-pass | 34.2% | 31.5% | +2.7pp |

**Note**: XHotpotQA base/trained had sample count mismatch (7405 vs 10000) — numbers approximate.

---

## Current Status

| Benchmark | Status | GPU | Notes |
|-----------|--------|-----|-------|
| MathIF | **DONE** | 3 | 420 samples, full results in |
| IndicQA | **DONE** | 1 | 4990 samples, both models complete |
| XHotpotQA | **DONE** | 2 | Results available but sample count mismatch |
| mHumanEval-Expert | **DONE** | 4 | 656 samples, code works, language 0% (expected) |
| Constructed (279) | **DONE** | 1 | 279 composite samples, both models complete |

---

## Timeline

- **03:30** — MathIF smoke tests complete (base + trained)
- **03:50** — MathIF full eval complete
- **03:51** — mHumanEval + XHotpotQA complete
- **~10:30** — IndicQA crashed (prompts too long for 4096 context)
- **~11:00** — IndicQA rerun with context truncation fix
- **~11:14** — IndicQA complete (both models)
- **~11:35** — Built Constructed 300 test set (279 samples after dedup)
- **~11:40** — Launched Constructed eval on GPU 1
- **~11:45** — Constructed eval complete (both models, 279 samples, ~33s each)

---

## Key Files

| File | Purpose |
|------|---------|
| `scripts/eval_benchmark.py` | MathIF eval |
| `scripts/eval_all_benchmarks.py` | IndicQA, XHotpotQA, mHumanEval eval |
| `scripts/eval_constructed.py` | Constructed composite eval |
| `scripts/build_constructed_1k.py` | Constructed test set builder |
| `run_constructed.sh` | Background runner for Constructed (GPU 1) |
| `logs/eval_results/*.json` | All result JSONs |
| `data/student_eval/constructed_1k/test.jsonl` | 279 composite test samples |

---

## Scoring Methodology

| Benchmark | Metric | How It's Computed |
|-----------|--------|-------------------|
| MathIF | Math accuracy | `\boxed{}` extraction → numeric normalization → string match (math_verify unavailable on this machine, using string fallback) |
| MathIF | IF satisfaction | Per-constraint checker from RLVR-IFeval verifier args (keywords, format, length, case, etc.) |
| MathIF | Joint success | Math correct AND all IF constraints satisfied |
| IndicQA | Accuracy | Answer F1 ≥ 0.6 (SQuAD-style token overlap) OR gold span contained in response |
| IndicQA | Mean F1 | Token-overlap F1 of first line of response vs gold answer |
| XHotpotQA | Same as IndicQA | Same F1-based scoring |
| mHumanEval | Code pass@1 | Function extracted → appended to test cases → subprocess execution with 10s timeout |
| mHumanEval | Language | Unicode script fraction ≥ 0.60 for target Indic script (no fasttext on this machine) |
| Constructed | Joint success | All applicable skills pass: task (math/evidence) + IF constraints + language |
| Constructed | Language | Same script-fraction check as above |

**Generation**: vLLM batched inference, temperature=0.0, max_tokens=2048, ChatML template, stop tokens [151645, 151643], max_model_len=4096, enforce_eager=True, gpu_memory_utilization=0.80.

---

## Data Notes

- **MathIF (420)**: Project's own test set — 5 math sources × IF constraints from RLVR-IFeval. Full set used.
- **IndicQA (4,990)**: `ai4bharat/IndicQA` from HuggingFace, 4 languages. Full set. Context truncated to fit 4096 token limit.
- **XHotpotQA (10K)**: `Iman998/XhotpotQA` from HuggingFace. Sample count mismatch between models (10K vs 7.4K) due to a data-loading bug fix mid-run.
- **mHumanEval (656)**: 164 HumanEval × 4 Indic langs. English problems + language instruction (native Indic docstrings unavailable — source repo too large to download).
- **Constructed (279 of 4,000 target)**: Built from probe/competence seeds, 20/40/40 single/dual/triple mix, deduped against 28.6K training hashes. Reduced from 4K target because full pipeline needs IndicTrans2 + external data paths unavailable on this machine.

---

## Environment Notes

- **GPUs**: GPUs 3,4 busy (others' jobs); GPU 1,6 free
- **Two Python envs**: Base anaconda for downloads; `repro` env for vLLM eval
- **Missing packages**: `math_verify` (math scoring uses string fallback), `fasttext` (language check uses script-fraction-only), `sacrebleu` (chrF++ unavailable)
- **enforce_eager=True**: Required to avoid CUDA graph compilation hang
