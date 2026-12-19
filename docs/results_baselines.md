# Baseline results measured so far

Percentages are the stored evaluation values; improvement is trained minus base in percentage points.

| Benchmark | Baseline | Base | Trained | Improvement |
|---|---:|---:|---:|---:|
| MathIF — joint success | 1 | 4.29% | 9.29% | +5.00 pp |
| MathIF — joint success | 2 | 4.29% | 6.67% | +2.38 pp |
| IndicQA — accuracy | 1 | 26.03% | 59.28% | +33.25 pp |
| IndicQA — accuracy | 2 | 26.03% | 53.37% | +27.34 pp |
| XHotpotQA — accuracy | 1 | 6.86% | 11.50% | +4.64 pp |
| XHotpotQA — accuracy | 2 | 6.86% | 8.99% | +2.13 pp |
| mHumanEval-Expert — joint success | 1 | 6.10% | 9.45% | +3.35 pp |
| mHumanEval-Expert — joint success | 2 | 6.10% | 8.69% | +2.59 pp |
| Constructed-4K — joint success | 1 | 15.60% | 20.12% | +4.52 pp |
| Constructed-4K — joint success | 2 | 15.60% | 15.57% | −0.03 pp |
| MathIF — joint success | 3 | 4.29% | 5.00% | +0.71 pp |
| IndicQA — accuracy | 3 | 25.95% | 45.99% | +20.04 pp |
| XHotpotQA — accuracy | 3 | 10.65% | 17.31% | +6.66 pp |
| mHumanEval-Expert — joint success | 3 | 6.25% | 7.47% | +1.22 pp |
| Constructed-4K — joint success | 3 | 15.60% | 13.70% | −1.90 pp |
| MathIF — joint success | 4 | 4.29% | 6.90% | +2.61 pp |
| IndicQA — accuracy | 4 | 26.03% | 30.84% | +4.81 pp |
| XHotpotQA — accuracy | 4 | 10.65% | 11.91% | +1.26 pp |
| mHumanEval-Expert — joint success | 4 | 6.10% | 7.77% | +1.67 pp |
| Constructed-4K — joint success | 4 | 15.60% | 14.52% | −1.08 pp |

## Baseline 3 and 4 evaluation status

All five benchmark evaluations completed for Baselines 3 and 4. Their result files are under `baseline3/eval_results/` and `baseline4/eval_results/`.

The Baseline 3 and 4 XHotpotQA results use 7,405 evaluation rows. The older Baseline 1/2 archive reports 14,810 duplicated raw-plus-test rows and is not directly comparable.

The utility queue attempted Tier 0 after both baseline evaluations. Tier 0 stopped with `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`; Tier 1 was not launched.
