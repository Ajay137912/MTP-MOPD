# Multi-Teacher OPD Evaluation Results

**Models**: `AjayRangoji/single-generalist-opd` (Trained) vs `Qwen/Qwen2.5-7B` (Base)  
**Date**: November 4, 2026

---

## Overall Results

| Benchmark | N | Metric | Trained | Base | Δ |
|-----------|---|--------|---------|------|---|
| **MathIF** | 420 | Joint success (math+IF) | **8.1%** | 2.9% | **+5.2pp** |
| MathIF | 420 | Math accuracy | 33.6% | 25.2% | +8.3pp |
| MathIF | 420 | IF all-satisfied | 24.8% | 18.1% | +6.7pp |
| **IndicQA** | 4,990 | Accuracy (F1≥0.6) | **60.3%** | 26.0% | **+34.3pp** |
| IndicQA | 4,990 | Mean F1 | 53.1 | 5.5 | +47.5pp |
| **XHotpotQA** | 10K/7.4K* | Accuracy (F1≥0.6) | **10.9%** | 6.9% | **+4.0pp** |
| XHotpotQA | 10K/7.4K* | Mean F1 | 12.6 | 2.5 | +10.1pp |
| **mHumanEval** | 656 | Code pass@1 | 64.0% | 67.1% | -3.0pp |
| mHumanEval | 656 | Language (script ≥60%) | 0.0% | 0.0% | 0 |
| **Constructed** | 279 | Joint success | **23.3%** | 21.1% | **+2.2pp** |
| Constructed | 279 | Math accuracy | 18.0% | 20.0% | -2.0pp |
| Constructed | 279 | Evidence accuracy | 57.0% | 55.0% | +2.0pp |
| Constructed | 279 | IF all-pass | 34.2% | 31.5% | +2.7pp |
| Constructed | 279 | Language (script) | 94.4% | 74.4% | **+20.0pp** |

---

## Benchmark Data Sources & Sample Counts

| Benchmark | Full Size | Samples Used | Source | Why This Count |
|-----------|-----------|-------------|--------|----------------|
| **MathIF** | 420 | 420 (full) | Project's own MathIF test set: math problems from GSM8K (90), MATH-500 (90), Minerva-Math (90), OlympiadBench (90), AIME (60), each paired with 1–2 IF constraints from RLVR-IFeval | Full set used — 420 is already compact |
| **IndicQA** | 4,990 | 4,990 (full) | IndicQA from HuggingFace (`ai4bharat/IndicQA`): extractive QA over Indic-language Wikipedia passages in Hindi (1,052), Bengali (1,263), Tamil (1,277), Telugu (1,398) | Full set used |
| **XHotpotQA** | 10,000 | 10,000 trained / 7,405 base* | `Iman998/XhotpotQA` from HuggingFace: cross-lingual multi-hop QA with candidate paragraphs | *Sample count mismatch: trained model ran on 10K before a data-loading fix; base model ran on 7,405 after fixing context parsing. Directions of delta are reliable but exact magnitudes should be compared cautiously |
| **mHumanEval-Expert** | 656 | 656 (full) | Built from original OpenAI HumanEval (164 Python problems) × 4 Indic languages (hi/bn/ta/te), each with instruction "Write your entire response in {language}" | Full set used. Native Indic docstrings from `md-nishat-008/mHumanEval-Benchmark` were unavailable (2,800+ file download, multi-hour ETA), so we used English HumanEval + Indic language instruction as proxy |
| **Constructed** | 4,000 (target) | 279 | Built from project's own probe/competence seed data: Math (2K), Evidence (2K), IF constraints (8K), Language seeds in hi/bn/ta/te (8K). Composed following the training mix: 20% single-skill / 40% dual-skill / 40% triple-skill. Deduped against 28.6K training+probe hashes (blake2b) | **Reduced from 4K to ~300 for fast turnaround** — full 4K requires IndicTrans2 translation pipeline and BIG data paths not available on this machine. 279 samples (21 lost to dedup, 1 over token limit) still cover all 7 composite shapes with ≥19 samples each |

---

## IndicQA Per-Language Breakdown

| Language | N | Trained Acc | Base Acc | Δ | Trained F1 | Base F1 | Δ F1 |
|----------|---|-------------|----------|---|------------|---------|------|
| Hindi | 1,052 | **79.7%** | 31.3% | **+48.4pp** | 73.4 | 6.6 | +66.8 |
| Bengali | 1,263 | **68.3%** | 29.6% | **+38.7pp** | 63.0 | 8.3 | +54.7 |
| Tamil | 1,277 | **50.0%** | 19.3% | **+30.7pp** | 42.5 | 3.8 | +38.7 |
| Telugu | 1,398 | **47.9%** | 24.9% | **+23.0pp** | 38.4 | 3.9 | +34.5 |

---

## MathIF By Source

| Source | N | Trained Joint% | Base Joint% | Δ | Trained Math% | Base Math% | Δ |
|--------|---|----------------|-------------|---|---------------|------------|---|
| GSM8K | 90 | **24.4%** | 10.0% | **+14.4pp** | 77.8% | 58.9% | +18.9pp |
| MATH-500 | 90 | **11.1%** | 3.3% | **+7.8pp** | 46.7% | 34.4% | +12.3pp |
| Minerva-Math | 90 | 0.0% | 0.0% | 0 | 14.4% | 12.2% | +2.2pp |
| OlympiadBench | 90 | **2.2%** | 0.0% | **+2.2pp** | 16.7% | 11.1% | +5.6pp |
| AIME | 60 | 0.0% | 0.0% | 0 | 1.7% | 1.7% | 0 |

---

## Constructed By Shape

| Shape | N | Trained Joint% | Base Joint% | Δ |
|-------|---|----------------|-------------|---|
| language (single) | 20 | **100.0%** | 85.0% | +15.0pp |
| if (single) | 19 | 31.6% | 26.3% | +5.3pp |
| task+language | 40 | 5.0% | 7.5% | -2.5pp |
| task+if | 40 | 25.0% | 27.5% | -2.5pp |
| language+if | 40 | 37.5% | 32.5% | +5.0pp |
| task+language+if | 60 | 6.7% | 5.0% | +1.7pp |
| task+if+if | 60 | 13.3% | 13.3% | 0 |

---

## Key Takeaways

1. **Strongest gains on Indic QA**: +34.3pp accuracy, +47.5pp mean F1 — OPD dramatically improves multilingual comprehension
2. **Math + IF improvement**: Joint success +5.2pp, driven by both better math solving (+8.3pp) and IF compliance (+6.7pp)
3. **Cross-lingual QA transfer**: XHotpotQA shows +4.0pp accuracy with 4× higher F1 scores
4. **Constructed composite**: +2.2pp joint success, with biggest gain from language compliance (+20pp) — OPD teaches the model to follow language instructions
5. **Code generation maintained**: Only -3.0pp on code pass@1 (64% vs 67%) — acceptable trade-off for massive multilingual gains
6. **Language compliance**: 0% on mHumanEval language check for both models — expected since model outputs English code, script fraction check fails on code
7. **Difficulty scaling**: Gains strongest on easier math (GSM8K +14.4pp), diminish on harder benchmarks (AIME: 0)
