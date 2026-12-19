# CHECK 11 mini-pilot results — TEMPLATE (to be filled by `check11_mini_pilot.py`)

Fills from:
- `scar_phase0/reports/check11/verdict.json`
- `scar_phase0/reports/check11/mcnemar.json`
- `scar_phase0/reports/check11/arm_pi0/joint_success.json` (baseline π_0)
- `scar_phase0/reports/check11/arm_{A_uniform,B_displacement,C_scar_full,D_scar_nobudget}/joint_success.json`
- `scar_phase0/reports/check11/arm_<ARM>/eval_results.jsonl`  (per-prompt booleans for bootstrap/McNemar)

TBD cells are placeholders. Every cell maps to a specific JSON key — do not
hand-edit; the chain's post-run fill step walks this template and substitutes.

---

## Pre-declared criteria (frozen 2026-12-14, see progress.md)

> PASS iff **ALL** of:
> (i)   `joint(C) - joint(A) >= 2pp` AND McNemar two-sided `p < 0.05`.
> (ii)  retention: no arm's single-skill score drops below π_0 by > 3pp.
> (iii) `joint(C) - joint(D) >= 1pp`.

---

## Headline

| Quantity | Value | Source JSON path |
|---|---|---|
| **Verdict** | `TBD` | `verdict.json : verdict` |
| Dataset size (train / dev) | 1000 / 200 | fixed |
| Optimizer | AdamW8bit, lr=5e-6, bs=16 grad-accum | fixed |
| Dev scorer | `joint_success` (math AND bullets==3 AND Hindi≥0.9) | `check11_mini_pilot.py::joint_success` |
| Arms | A uniform · B displacement · C SCAR full · D SCAR no-budget | fixed |
| Student init | π_0 = `models/student_base` (Qwen2.5-7B base), same across all 4 arms | fixed |

---

## Joint-success and per-skill rates (200 dev prompts each)

| Arm | joint | math | bullets==3 | hindi≥0.9 | source (`joint_success.json`) |
|---|---|---|---|---|---|
| **π_0** (student_init) | `TBD` | `TBD` | `TBD` | `TBD` | `arm_pi0/joint_success.json` |
| **A** uniform          | `TBD` | `TBD` | `TBD` | `TBD` | `arm_A_uniform/joint_success.json` |
| **B** displacement     | `TBD` | `TBD` | `TBD` | `TBD` | `arm_B_displacement/joint_success.json` |
| **C** SCAR full        | `TBD` | `TBD` | `TBD` | `TBD` | `arm_C_scar_full/joint_success.json` |
| **D** SCAR no-budget   | `TBD` | `TBD` | `TBD` | `TBD` | `arm_D_scar_nobudget/joint_success.json` |

---

## Primary comparison — SCAR full vs uniform

| | value | source |
|---|---|---|
| Δjoint(C − A), pp | `TBD` | `verdict.json : joint_success.C - joint_success.A` |
| McNemar `b` (C-wins-only) | `TBD` | `mcnemar.json : b_C_wins_only` |
| McNemar `c` (A-wins-only) | `TBD` | `mcnemar.json : c_A_wins_only` |
| McNemar two-sided p | `TBD` | `mcnemar.json : p_two_sided` |
| 95% bootstrap CI for Δjoint(C − A) | `[TBD, TBD]` | from `statistical_helpers.bootstrap_ci(jlA, jlC, n_resamples=10000, seed=42)` |
| **Criterion (i)** Δ ≥ 2pp AND p < 0.05 | `TBD` | `verdict.json : pass_criteria.i_C_over_A_>=_2pp_and_mcnemar_<_0.05` |

---

## Budget ablation — SCAR full vs SCAR no-budget

| | value | source |
|---|---|---|
| Δjoint(C − D), pp | `TBD` | `verdict.json : joint_success.C - joint_success.D` |
| McNemar `b` (C-wins-only vs D) | `TBD` | re-compute from eval_results.jsonl of C vs D |
| McNemar `c` (D-wins-only) | `TBD` | re-compute |
| McNemar two-sided p (C vs D) | `TBD` | re-compute via `statistical_helpers.mcnemar(jlD, jlC)` |
| 95% bootstrap CI for Δjoint(C − D) | `[TBD, TBD]` | `bootstrap_ci(jlD, jlC, ...)` |
| **Criterion (iii)** Δ ≥ 1pp | `TBD` | `verdict.json : pass_criteria.iii_C_over_D_>=_1pp` |

---

## Retention vs π_0 (per-skill drop, pp — positive = regression)

| Arm | math drop | bullets drop | hindi drop | within 3pp? | source |
|---|---|---|---|---|---|
| A | `TBD` | `TBD` | `TBD` | `TBD` | `verdict.json : retention.A_uniform` |
| B | `TBD` | `TBD` | `TBD` | `TBD` | `verdict.json : retention.B_displacement` |
| C | `TBD` | `TBD` | `TBD` | `TBD` | `verdict.json : retention.C_scar_full` |
| D | `TBD` | `TBD` | `TBD` | `TBD` | `verdict.json : retention.D_scar_nobudget` |
| **Criterion (ii)** all arms within 3pp | `TBD` | — | — | — | `verdict.json : pass_criteria.ii_retention_within_3pp` |

---

## Family-wise correction (Holm-Bonferroni) — informational

Not part of the PASS/FAIL criterion, but reported alongside for the paper:

| Comparison | raw p | Holm-adjusted p | source |
|---|---|---|---|
| C vs A | `TBD` | `TBD` | `statistical_helpers.holm_bonferroni([p_CA, p_CD, p_CB])[0]` |
| C vs D | `TBD` | `TBD` | `… [1]` |
| C vs B | `TBD` | `TBD` | `… [2]` |

---

## Training-loop diagnostics (per arm)

Pulled from `arm_<ARM>/loss.jsonl` and `arm_<ARM>/meta.json`:

| Arm | n_opt_steps | mean pre-clip gnorm | n_skipped (watchdog) | mu_final (math / hindi / format) |
|---|---|---|---|---|
| A | `TBD` | `TBD` | `TBD` | `TBD` |
| B | `TBD` | `TBD` | `TBD` | `TBD` |
| C | `TBD` | `TBD` | `TBD` | `TBD` |
| D | `TBD` | `TBD` | `TBD` | `TBD` |

Student checkpoints under `arm_<ARM>/final/` (safe_serialization=True; ≈ 14 GB bf16);
intermediate checkpoints at `arm_<ARM>/step_{0020,0040,0060}/`.

---

## Template review notes (2026-12-15, pre-run)

- Shape covers every pass-criterion cell: Δjoint for (i) and (iii), retention
  drops for (ii), raw McNemar `b`/`c` and `p` for the paper.
- Bootstrap CIs are **not** part of PASS/FAIL but are included so the paper
  table has an uncertainty interval next to every arm comparison.
- Holm-adjusted p-values are included as a family-wise safeguard (three arm
  comparisons reported together).
- Arm B is the pre-SCAR "displacement router" baseline documented in
  `check11_runner.md` (fixed weights math=0.5, hindi=0.3, format=0.2).
- Nothing in the template requires data that isn't dumped by
  `check11_mini_pilot.py` (as currently written).  Before a real CHECK 11 run,
  the three critical/important findings in
  [reports/scar_impl/runner_audit.md](../scar_impl/runner_audit.md) must be
  resolved first.
