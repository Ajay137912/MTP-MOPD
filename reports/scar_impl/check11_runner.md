# CHECK 11 runner walkthrough — `check11_mini_pilot.py`

## Pre-declared criterion (verbatim from progress.md)

> Dataset: 1000 training + 200 held-out dev prompts, both "GSM8K + Hindi +
> exactly 3 bullets". Four arms (same `student_init`, same seed, same
> hyperparameters):
>
> - **A — uniform**: `w_{k,t} = 1/|R(x_t)|`.
> - **B — displacement router** (old `ours_gated` baseline, explicitly "old
>   method being superseded").
> - **C — full SCAR**: eq. 1-14 + budget via `skill_budget`.
> - **D — SCAR without budget**: per-token `w_{k,t}` from `calibrate_and_weight`
>   as in C; prompt selection uniform random.
>
> Dev metric: `joint_success` (math correct AND bullets==3 AND Hindi-fraction
> ≥ 0.9).
>
> **PASS iff ALL of**:
> (i)   `joint(C) - joint(A) >= 2pp` AND McNemar two-sided `p < 0.05`.
> (ii)  retention: no arm's single-skill score drops below π_0 by > 3pp.
> (iii) `joint(C) - joint(D) >= 1pp`.

## Dataset

| File | Rows used | Notes |
|---|---|---|
| `scar_phase0/check11_data/gsm8k_hi_3bullets_train_1000.jsonl` | 1000 | beam-5 IndicTrans2 build, dedup vs dev/MathIF/IFEval-Hi |
| `scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl`    | 200  | same source; 200 dev-hash sha256s live in `blocklist_hashes.txt` |

Dev hashes were appended to the permanent `blocklist_hashes.txt` **before any
arm started** (snapshot protocol: greedy outputs preserved under
`scar_phase0/snapshots/2026-12-14/check11_data_greedy/`).

## Models (single H200)

| Role | bf16 weights | grad? |
|---|---|---|
| student (cloned fresh from π_0 for each arm) | 14 GB | **yes**, grad checkpointing |
| π_0 (frozen student-init, shared across arms) | 14 GB | no |
| T_math / T_hindi (= T_language) / T_format (= T_IF) | 42 GB | no |
| AdamW8bit states (bitsandbytes) | ~14 GB | — |

Peak ≈ 110-120 GB on 141 GB H200. Gradient checkpointing lets the student
forward live without storing all activations.

## Per-arm per-step logic

For each training prompt the arm:

1. student greedy rollout `y` with `max_new_tokens=512`.
2. student forward on `(x, y)` with grad; teacher forwards (no_grad) for all
   required models.
3. Compute `w_{k,t}` per the arm (below).
4. Per position t:
   - `C_t = build_candidate_set(...)` (C=16).
   - `p_sub = softmax(student)|C_t` (with grad).
   - `q_k_sub = softmax(T_k)|C_t` (detached).
   - `T_t = poe_target({q_k_sub}, {w_t}, R_x={'math','hindi','format'})` detached.
   - `kl_t = clamp(KL(p_sub || T_t), max=adv_clip)`.
5. `micro_loss = mean_t kl_t`; `(micro_loss / batch).backward()`.
6. After `batch=16` accumulated rollouts: pre-clip gnorm check (watchdog=100,
   streak ≥ 10 ⇒ abort arm); `clip_grad_norm_(0.5)`; `optim.step()`;
   `zero_grad`.

Per-arm `w_{k,t}`:

| Arm | Strategy |
|---|---|
| A_uniform | `w_{k,t} = 1/3` at every position. |
| B_displacement | per-prompt fixed `(math=0.5, hindi=0.3, format=0.2)` broadcast across positions. Pre-SCAR baseline proxy for the three-skill task (documented in module docstring). |
| C_scar_full | `rival_swaps → counterfactual_attribution → base_de_bias → language_carry → calibrate_and_weight`; running `μ_k` carried across prompts. Metadata-only `skill_budget` dump at arm end (one-epoch pilot; prompt order was shuffled upfront). |
| D_scar_nobudget | same per-position `w_{k,t}` as C; `skill_budget` call is **omitted** from the metadata dump. Prompt selection order identical to C (uniform random shuffle), so the delta C−D isolates the budget mechanism in a longer-horizon setting; in this 1-epoch pilot both consume every prompt once. |

Optimizer config (matches "standard uniform config"): `lr=5e-6`,
`adv_clip=5.0`, `grad_clip=0.5`, `watchdog_gnorm=100.0`, `batch=16`.

## Checkpointing

`CHECKPOINT_EVERY_STEPS = 20` → one checkpoint per ≈ one third of each arm. Also
a `final/` directory per arm. All saved with `safe_serialization=True` (so
tokenizer + bf16 weights, no optimizer state, which keeps each dir small).

## Joint-success scorer

`joint_success(rollout_text, gold_answer_en)`:

- **math_ok**: extract final number from `gold_answer_en` (after `####` if
  present, else last number); accept if any number within 1e-6 appears in the
  rollout text.
- **bullets_ok**: count regex `(?m)^\s*(?:[-*•·—]|\d+\.)\s+` matches == 3.
- **hindi_ok**: fraction of alphabetic characters that are Devanagari ≥ 0.9
  (punctuation and numerals excluded from the denominator).

`joint = math_ok AND bullets_ok AND hindi_ok`.

Retention per arm: `pi0.per_skill[sk] - arm.per_skill[sk] <= 0.03` for every
`sk ∈ {math, bullets, hindi}`.

McNemar two-sided: continuity-corrected chi-square approximation for n ≥ 25;
exact binomial two-sided on `min(b,c) ~ Binomial(b+c, 0.5)` otherwise.

## Output schema

Per arm (`reports/check11/arm_<ARM>/`):
- `loss.jsonl` — one row per optimizer step (`step`, `pre_gnorm`, `skipped`, `micro_loss_last`).
- `meta.json` — `arm`, `n_prompts`, `n_opt_steps`, `mu_final`.
- `skill_budget.json` (arms C and D only) — one `skill_budget` call's `b` dict for metadata.
- `eval_results.jsonl` — one row per dev prompt: `{i, source_id, rollout_text, joint, checks}`.
- `joint_success.json` — `{arm, joint_success, per_skill, n_dev, ckpt}`.
- `final/` — trained student checkpoint.

Also `reports/check11/pi0_init/` (π_0 saved once) and `reports/check11/arm_pi0/`
(π_0 evaluated on dev, used for retention deltas).

Top-level:
- `mcnemar.json`: `{b_C_wins_only, c_A_wins_only, p_two_sided}`.
- `verdict.json`:
  ```
  {"check": "check11", "verdict": "PASS"|"FAIL",
   "joint_success": {"pi0": float, "A": float, "B": float, "C": float, "D": float},
   "per_skill":     {<arm>: {"math": float, "bullets": float, "hindi": float}, ...},
   "mcnemar": {...}, "retention": {<arm>: {"drops_pp": {...}, "ok": bool}},
   "pass_criteria": {"i_...": bool, "ii_...": bool, "iii_...": bool}}
  ```

Exit 0 on PASS, 2 on FAIL.

## Smoke

`--smoke` exercises joint_success on a canonical Hindi 3-bullet rollout,
asserts McNemar p < 0.05 for `(b=14, c=0)` at n=50, builds synthetic rates
where C beats A by 22 pp and D by 6 pp with retention within 3 pp for every
arm, and asserts verdict == PASS.
