# CHECK 7 runner walkthrough — `check7_routing_vs_label.py`

## Pre-declared criterion (verbatim from progress.md)

> 50 GSM8K-Hi prompts with "answer in exactly 3 bullets" appended. Run SCAR
> forward pass (no backprop). For each rollout position, record (a) auto-label
> and (b) `argmax_k w_{k,t}`.
>
> **PASS iff** overall accuracy ≥ 60% AND per-skill accuracy ≥ 50% for each of
> {math, hindi, format}. Also a "leaked-skill check": for each skill `s`, the
> mean `w_{s,t}` on tokens labelled `s` must be the highest across the three
> skills. Report Cohen's κ regardless.

## Dataset

- Input: `scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl` rows 0..49
  (first 50; the training 1,000 is not touched).
- Field used: `prompt` (Hindi question + "+ answer in exactly 3 bullets" suffix).
- Gold answer and `question_en` carried through to per-token rows for
  debugging only.

## Models (single-H200 layout)

| Role | Path |
|---|---|
| student (= π_0 since no training yet) | `BASE_MODEL` (student_base) |
| T_math | `TEACHER_PATHS["T_math"]` (Qwen2.5-Math-7B-Instruct) |
| T_hindi | `TEACHER_PATHS["T_language"]` |
| T_format | `TEACHER_PATHS["T_IF"]` |

All four loaded in bf16, `attn_implementation="sdpa"`, `device_map={"": "cuda:0"}`,
`eval()`, `requires_grad_(False)`. Four 7B models in bf16 ≈ 56 GB on the
claimed H200; H200 has 141 GB → comfortable.

## SCAR functions called (exact order per token)

1. `rival_swaps(chat, R_x={'math','hindi','format'}, slot_info, m_k=2)`
   - slot_info for format: `{"family": "detectable_format:number_bullet_lists",
     "kwargs": {"num_bullets": 3}, "constraint_text": "answer in exactly 3 bullets"}`.
2. For each position t:
   - `build_candidate_set(student_logits, {T_k}, R_x, C=16)` → C_t.
   - `counterfactual_attribution(q_{k,t}, [q_tilde^(k,j)_{k,t}])` → A_raw.
   - `base_de_bias(A_raw, q_{0,t}, [q_tilde^(k,j)_{0,t}])` → A_db.
3. `language_carry(A_db[hindi], y_prev_ids, skill='hindi', rho=0.9,
   neutral_ids=_load_neutral_ids())` → A_hat[hindi]. Identity for math/format.
4. After all prompts: `calibrate_and_weight({k: A_hat_flat[k]}, requires_mask,
   mu={k:1.0})` → (mu_new, w_kt) over the full batch.

All teacher prefills are teacher-forced on (prompt + student_rollout); no
teacher ever samples. Student generation is greedy (`do_sample=False,
max_new_tokens=512`).

## Auto-labeller (gold)

- Any Devanagari codepoint (U+0900..U+097F) → `hindi`.
- Stripped token with leading `*`, `-`, `•`, `·`, `—` (length ≤ 3) → `format`.
- Stripped token with leading digit followed by `.` (enumeration) → `format`.
- Any of `[0-9+-*/=^()]` → `math`.
- Else → `None` (excluded from accuracy).

Priority is hindi > format > math (first match wins), matching the pre-declared
spec order.

## Output schema

- `scar_phase0/reports/check7/per_token.jsonl` — one row per rollout token:
  ```
  {"prompt_id": int, "source_id": int|null, "position": int,
   "token_id": int, "token_str": str,
   "label": "math"|"hindi"|"format"|null,
   "A_hat": {"math": float, "hindi": float, "format": float},
   "w":     {"math": float, "hindi": float, "format": float},
   "argmax": "math"|"hindi"|"format"}
  ```
- `scar_phase0/reports/check7/verdict.json`:
  ```
  {"check": "check7",
   "verdict": "PASS"|"FAIL",
   "overall_accuracy": float,
   "per_skill_accuracy": {"math": float, "hindi": float, "format": float},
   "cohen_kappa": float,
   "leaked_skill_check": {<skill>: {"ok": bool|null, "means": {<k>:float},
                                    "n_tokens": int}},
   "n_prompts": int, "n_labelled_tokens": int, "n_total_tokens": int,
   "mu_final": {<k>: float},
   "pass_criteria": {"overall_>=_0.60": bool,
                     "per_skill_>=_0.50": {<k>: bool},
                     "leaked_skill_ok": bool}}
  ```

Exit code 0 on PASS, 2 on FAIL (so `run_chain.sh` can `set -e` cleanly).

## Smoke

`--smoke`: no GPU, no models. Builds a synthetic per-token table where
`argmax w == label` by construction, runs the verdict classifier, asserts
`verdict == "PASS"`, overall = 1.0, per-skill = 1.0, κ = 1.0, leaked-skill OK.
Also smokes the auto-labeller on canonical tokens. Dumps
`smoke_per_token.jsonl` and `smoke_verdict.json`.
