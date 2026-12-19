# 13-gram diagnostic — boilerplate-inflated, NOT a gate

## Status

**Diagnostic only. NOT a Check 3 gate.** Retained under user direction (2026-12-13 sign-off) so the raw shingle-overlap numbers remain visible and the decision trail is intact.

The true Check 3 gate is paper § 2.2's **source-problem-ID criterion** — see `/mnt/md0/ajay/MTP1_experiment/mtp-experiments/scar_phase0/progress.md` "Check 3 — REDEFINED" section.

## Raw shingle numbers (reproduced from `leak_check.json`)

| (D5, T) pair                      | SHA-256 exact-prompt overlap | 13-gram shingle overlap | Test rows ≥1 shingle | D5 rows ≥1 shingle |
|---|---|---|---|---|
| D5 (16,054) × MathIF (420)        | 0 | 82    | 28 / 420 (6.7%)           | 48 / 16,054 (0.3%) |
| D5 (16,054) × GSM8K-Hi (1,319)    | 0 | 5,973 | 1,189 / 1,319 (90.1%)     | 1,551 / 16,054 (9.7%) |
| D5 (16,054) × IFEval-Hi (848)     | 0 | 2,750 | 710 / 848 (83.7%)         | 1,287 / 16,054 (8.0%) |

## Why these numbers are boilerplate-inflated, not leakage

Hand inspection of 30 offenders (10 per pair) found **zero shared source problems**. All matches were on:

- **MathIF 13-gram offenders**: canonical AMC/AIME phrasing — `where $m$ and $n$ are relatively prime positive integers`, `and $b$ is not divisible by the square of any prime`, generic Asymptote figure code (`b, c, d; a = (0,0);`), generic sequence indices (`a_{1}, a_{2}, \ldots, a`).
- **GSM8K-Hi 13-gram offenders**: generic Hindi word-problem phrasing — `कितनी किताबें ह` ("how many books ha"), `2 घंटे लगते ह` ("2 hours it takes"), `ास 21 किताबें ह` ("…has 21 books"). Different problems happen to share routine phrases.
- **IFEval-Hi 13-gram offenders**: generic Hindi connectives — `बाद उन्होंन` ("after they"), `ों का विश्लेषण` ("analysis of"), `ों का वर्णन कीज` ("describe the ... of").

The 90.1% test-row touch on GSM8K-Hi is a direct consequence of shared Hindi-math-word-problem register, not of shared source problems. The paper's dedup is source-problem-ID based (§ 2.2), which is what Check 3 was redefined to match.

## Decision trail

- 2026-12-13: strict 13-gram criterion declared BEFORE run, per protocol step 1.
- 2026-12-13: strict criterion produced nonzero for all 3 pairs → literal FAIL.
- 2026-12-13: hand-inspection of 30 offenders → zero source-ID collisions visible.
- 2026-12-13: user sign-off to redefine Check 3 to paper § 2.2 source-ID criterion. 13-gram diagnostic persisted here.
- 2026-12-13: redefined Check 3 → PASS (0 shared source-problem IDs in all 3 pairs); NuminaMath residual-risk sub-check also PASS (no GSM8K-test items in D5 via NuminaMath; no MathIF items in D5 via NuminaMath).

Full numeric dumps: `leak_check.json` (this directory), `numina_drilldown.json`, `numinamath_subcheck.json`.
