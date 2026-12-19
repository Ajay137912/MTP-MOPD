# SCAR paper-run pre-declaration (locked 2026-12-16)

Written **before** the first GPU allocation and launch of the acquirer.
Nothing below may be weakened post-hoc; any revision must be captured with
a timestamp appended to this file and announced in `progress.md`.

---

## 1. Scope

- **Method under test:** SCAR (Skill-attributed routing), implemented in
  [scripts/opd_train_scar.py](scripts/opd_train_scar.py), 10 paper primitives
  + 2 additive helpers (`precompute_rival_cache`, `pack_scar_resume_state /
  unpack_scar_resume_state`).
- **Scope deviation from the SCAR paper draft §2.1 (3 teachers / 3 skills):**
  this run uses **6 teachers / 11 skills**, matching the Phase-2 baseline
  setup (B1-B4). Paper draft §2 will be updated to reflect the 11-skill
  setup after this run. See *Limitations* addendum below.
- **Baselines:** NOT run in this batch (uniform, MOPD-hard, TrustMOPD,
  ExpertAlign) — deferred.

## 2. Step-1 decisions (signed off 2026-12-16)

1. **(a) Decoding backend:** HF batched `.generate()` on the same GPU as
   training student (A2 layout). vLLM reserved for eval only (Step 3). No
   weight-sync infrastructure built or exercised.
2. **(b) Rollout batch:** `rollout_batch = 16` (matches `batch × grad_accum =
   2 × 8 = 16`).
3. **(c) Validation subset:** 110 prompts from D6 (11 skills × 10 each),
   stratified via `_skill_vector`, tokenised once at startup.
4. **(d) Optimizer:** `bitsandbytes.optim.AdamW8bit` (see §6). Fallback at
   import failure: `torch.optim.AdamW` (fp32), announced in the trainer's
   log line "WARN: bitsandbytes AdamW8bit unavailable". fp32 AdamW on single
   H200 is expected to OOM (see §6); the bnb path is primary.
5. **(e) π_0 identity:** frozen `student_base` HF checkpoint at
   `/mnt/md0/ajay/MTP1_experiment/mtp-experiments/models/student_base/`.
   Never updated during training.

## 3. Scope change (signed off 2026-12-16; revised round-2 2026-12-16)

**6 teachers, 12 skills (round-2), no pool restriction.** Teachers:
`T_math, T_code, T_IF, T_language, T_evidence, T_gen` — all 7B, all
`bitsandbytes`-free, all SDPA attention, bf16, co-resident on one H200.

**Routing mapping** (used by `train_scar_paper.py::SKILL_TO_TEACHER`):

| Skill | Teacher |
|---|---|
| math | T_math |
| code | T_code |
| length | T_IF |
| lexical | T_IF |
| format | T_IF |
| affix | T_IF |
| hindi | T_language |
| bengali | T_language |
| tamil | T_language |
| telugu | T_language |
| evidence | T_evidence |
| gen | T_gen |

**Round-2 revision — T_gen now routed via a 12th skill "gen":** Verified
against Phase-2 B4 baseline (`scripts/opd_train.py` lines 101, 111-112,
221-223): B4 uniform = `{t: 1/6 for t in 6 teachers including T_gen}`.
The previous "T_gen reference-only" interpretation would make our SCAR
run non-comparable with B4. Fix: force-augment `R(x)` with `"gen"` for
every prompt (so T_gen participates in eq. (2) PoE on every step), and
register `_rival_gen` in `_RIVAL_FN` with a canned unrelated-task rival
pair per user sign-off:

- `r1 = "Translate the following English sentence to Hindi: The sky is blue."`
- `r2 = "Write a Python function that prints 'hello world'."`

**μ_k EMA becomes a 12-vector.** Skills with no required-skill mask
active at a position contribute 0 and are ignored in the EMA update per
`calibrate_and_weight`'s tri-case logic.

**Skill budget b_s becomes a 12-vector.** `b_min = 0.05`, `b_max = 0.60`;
12 × 0.05 = 0.60 is still feasible for the simplex projection. (Paper's
original 0.15 was for 3 skills, 3 × 0.15 = 0.45.)

## 4. Training config

Round-2 (2026-12-16): `budget_refresh_every` and `val_every` are now
actually consumed; `skill_budget()` fires every 50 steps using the
buffered window of the last N=50 training steps' restricted dists +
attribution weights, and `val_microbatch_signals()` fires every 100
steps to populate `S_k_buffer` and log per-skill val KL.

```
seeds                       [42, 1337, 2024]
epochs                      1
max_prompts_per_seed        16054  (the full D5 pool, no restriction)
batch                       2
grad_accum                  8
effective_batch_size        16  prompts / optimizer step
rollout_batch               16
lr                          5e-6
adam_betas                  (0.9, 0.999)
adam_eps                    1e-8
weight_decay                0.0
grad_clip                   0.5
adv_clip                    5.0   per-position KL clamp
watchdog_pre_clip_gnorm     100.0 → SKIP step; 10 consecutive = ABORT
rollout_oom_policy          halve rollout_batch once, then crash
rollout_sampling            do_sample=True, temperature=0.8, top_p=0.95,
                            max_new_tokens=768
eos_token_ids               [151645, 151643]   (Qwen2.5 <|im_end|>, <|endoftext|>)
attention                   SDPA (flash-attn deferred to a later pass)
dtype                       bfloat16  (weights + grads + teacher forwards)
optimizer                   bnb.AdamW8bit (bitsandbytes)
ckpt_every                  1000 prompts   → <seed_dir>/ckpt/p<N>/
resume_every                500  prompts   → <seed_dir>/resume/p<N>.pt (+ latest.pt symlink)
keep_ckpts                  2
budget_refresh_every        50 steps  (operates on the val microbatch)
val_prompts                 110  (11 skills × 10 each, D6-stratified)
val_every                   100 steps
```

## 5. Models & checkpoints

| Slot | Path | Role |
|---|---|---|
| student | `models/student_base` | Qwen2.5-7B, TRAINABLE (bf16) |
| π_0     | `models/student_base` | Frozen, same base (eq. 7 de-biasing) |
| T_math     | `models/teachers/T_math`     | Qwen2.5-Math-7B-Instruct-SFT |
| T_code     | `models/teachers/T_code`     | Qwen2.5-7B-Code-SFT |
| T_IF       | `models/teachers/T_IF`       | Qwen2.5-7B-IF-SFT |
| T_language | `models/teachers/T_language` | Qwen2.5-7B-Hindi/Indic-SFT |
| T_evidence | `models/teachers/T_evidence` | Qwen2.5-7B-Evidence-SFT |
| T_gen      | `models/teachers/T_gen`      | Qwen2.5-7B-Generalist-SFT |

Snapshots of every edited code file at
[scar_phase0/snapshots/2026-12-15/paper_run/](scar_phase0/snapshots/2026-12-15/paper_run/).

## 6. Memory budget on a single 141 GB H200

Recomputed per 6-teacher scope (user's Step-3 adjudication):

| Component | GB |
|---|---|
| student (bf16) | 14.2 |
| student grad (bf16) | 14.2 |
| `AdamW8bit` state (m, v in 8-bit) | 14.2 |
| π_0 (bf16, frozen) | 14.2 |
| 5 routed teachers (bf16, frozen) | 70.9 |
| T_gen (bf16, frozen, reference-only) | 14.2 |
| activations (grad-ckpt, L≈3072, batch=2) | ~12 |
| HF .generate() KV cache (ephemeral) | ~5 |
| **Total** | **≈ 158 GB** |

**That is OVER the 141 GB budget by ~17 GB**, assuming all 6 teachers
resident. The trainer's first real step will OOM unless at least one of
the following triggers:

- `student` gradient checkpointing is enabled (saves ~5-8 GB of activations)
- One of {T_gen, π_0} is offloaded to CPU with just-in-time device transfer
- Rollout batch halves on the first `CUDA_OutOfMemoryError` (the trainer's
  `rollout_oom_halve_once=True` path already handles this for the student
  rollout only; teacher forwards are not retried)

Mitigation plan the acquirer actually implements **at launch**: the
trainer currently loads all 8 model instances onto one GPU. The crash path
on step 1 will be visible immediately via `telemetry.jsonl` + `crash.txt`.
`run_matrix.sh` writes `FAIL_AT_SEED_<N>_TRAIN_RC_<n>` to `status.txt`,
halting the acquirer; the operator (user) adjudicates between CPU-offload
of `T_gen` and reducing to 5 teachers.

**This is a KNOWN RISK and is called out in §7 of the limitations addendum.**

## 7. Pre-registered acceptance criterion

- **Primary metric:** D6 composite dev `joint_success` (per-row all-skills-pass)
  on the held-out 1,605 dev prompts, **computed over the ~1,365 non-code
  rows only** (round-2 patch 3-g: code-domain rows excluded from the joint
  metric because no execution sandbox is available this launch; see
  `limitations.md` §round-2 and `eval_all.py::_score_d6_composite`). The
  eval report emits `n_scored`, `n_excluded_code`, `n_excluded_unscorable`
  alongside the headline so consumers can verify the denominator. Code
  performance is tracked only via mHumanEval / HumanEval+MBPP in the
  retention suite. A future revision will add a subprocess-based code
  sandbox; scope deferred to avoid a half-day delay on this launch.
- **Per-skill retention:** no per-benchmark accuracy drops below π_0 by
  more than **3 pp** on any single-skill retention probe. The retention
  probes are: MATH-500 (math), GSM8K-en (math), IFEval mapped subset (IF),
  IFBench mapped subset (IF), FLORES-hi (hindi), GSM8K-Hi (math+hindi).
- **π_0 floor smoke (gate before any training):**
  MATH-500 ≥ 20 %, GSM8K-en ≥ 50 %, IFEval ≥ 15 %, GSM8K-Hi ≥ 15 %.
- **If the primary metric does not improve over π_0 on at least 2/3 seeds,**
  the paper's claim is retracted. The code remains; the findings are
  reported honestly.

## 8. Eval suite & scorer

**Benchmarks (6,296 prompts total):**

| Name | Rows | Source | Scorer |
|---|---|---|---|
| MATH-500 | 500 | `paper_eval_data/math500.jsonl` | `score_math` |
| IFEval | 541 (384 mapped) | `paper_eval_data/ifeval.jsonl` (HuggingFaceH4/ifeval) | `score_if` via `_IFEVAL_MAP` |
| IFBench | 300 | `paper_eval_data/ifbench.jsonl` (allenai/IFBench_test, split=train) | `score_if` via same mapper |
| FLORES-hi | 1012 | `paper_eval_data/flores_hi.jsonl` (facebook/flores) | `score_language(skill='Hindi')` |
| GSM8K-en | 1319 | `paper_eval_data/gsm8k_en_test.jsonl` | `score_math` |
| GSM8K-Hi | 1319 | `tier2_data/gsm8k_hi.jsonl` (Phase-0 translated holdout) | dual: `score_math` + `score_language(skill='Hindi')` |
| D6 composite dev | 1605 | `data/student_train/opd_composite_dev.jsonl` | per-row dispatch (see `_score_d6_composite`) |

**Scorer fingerprint:**
`3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e`
(sha256 of `scripts/eval_score.py`; matches `logs/competence_matrix.json`).
`eval_all.py` verifies this at launch and crashes if the file mutates.

## 9. Expected wall-clock (per seed)

Derived from the existing Phase-2 HF-batched baseline wall-clock measurements
(scripts/opd_train.py @ batch=2 grad_accum=8 on 1×H200 with 4 frozen 7B
teachers): approximately **30-45 s per optimizer step**. The new 6-teacher
run adds two more teacher forwards per step (T_gen + T_evidence vs the old
3-teacher paper setup), a ~30-40 % slowdown.

- Per-step projection:   **45-60 s / step**
- Total steps (16054 / 16): **≈ 1003**
- Projected wall-clock / seed: **12.5 – 17 hours**
- 3 seeds, one GPU per seed (all idle): 12.5–17 h total
- 3 seeds, serial on one GPU: 37–51 h total
- Eval overhead per seed (vLLM at 0.85 GMU, 6,296 prompts): 35–55 min

These numbers do not include the 2026-12-16 OOM risk flagged in §6.

## 10. Reproducibility

- `seed`: set in Python/numpy/torch/CUDA (`train_scar_paper.py::_set_seed`).
- `sampling`: do_sample=True with temperature=0.8 / top_p=0.95 — rollout
  text IS stochastic per seed, but the per-step PoE target and loss are
  deterministic given the sampled rollout (teacher-forced).
- `resume`: every 500 prompts; bitwise-identical-post-resume is unit-tested
  on tensor `student.state_dict` + the `pack_scar_resume_state` round-trip
  (see train_smoke.md §Smoke 1).

## 11. Files touched during this prep session

- `scripts/opd_train_scar.py` — PATCH A + B (helpers, Step 1 sign-off);
  8 new Phase-2 rivals + `_rival_format` fallback (Step 2).
- `scar_phase0/paper_run/scripts/train_scar_paper.py` — new
- `scar_phase0/paper_run/scripts/eval_all.py` — new
- `scar_phase0/paper_run/gpu_acquire.sh` — new
- `scar_phase0/paper_run/run_matrix.sh` — new
- `scar_phase0/reports/paper_run/scar_scale_audit.md` — Step 1 audit
- `scar_phase0/reports/paper_run/train_smoke.md` — Step 2 smoke
- `scar_phase0/reports/paper_run/eval_smoke.md` — Step 3 smoke
- `scar_phase0/reports/paper_run/scorer_fingerprint.txt` — locked hash
- `scar_phase0/reports/paper_run/pre_declaration.md` — this file

Snapshots at [scar_phase0/snapshots/2026-12-15/paper_run/](scar_phase0/snapshots/2026-12-15/paper_run/).
