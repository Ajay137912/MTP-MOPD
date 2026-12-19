# CHECK 10 runner walkthrough — `check10_single_teacher_kl_drop.py`

## Pre-declared criterion (verbatim from progress.md)

> Load student + T_math only. Freeze T_hindi and T_format out of SCAR routing
> (artificial `R(x) = {math}` on every prompt). Train on 100 GSM8K-train
> English, 1 epoch, 16-prompt grad-accum batches, lr 5e-6, adv_clip 5.0,
> grad_clip 0.5, watchdog 100.
>
> Measure KL(p || q_math) on 20 held-out probes at step 0 and after training.
> **PASS iff** `kl_end < kl_start` strictly.

## Dataset

- 100 train + 20 probe rows from HF `openai/gsm8k` config `main` split `train`
  (loaded offline via HF cache). Shuffle seed `0xC10`. Train ∩ probe = ∅.
- Fallback if HF cache miss: `scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl`
  `question_en` field, rows 50..199 (rows 0..49 reserved for CHECK 7). Same seed.

Prompts are **English, no bullets, no Hindi** — the plain GSM8K word problem.

## Models

- student: `BASE_MODEL`, bf16, gradient-checkpointing on, trainable.
- T_math: `TEACHER_PATHS["T_math"]`, bf16, frozen.
- Optimizer: `bitsandbytes.optim.AdamW8bit(lr=5e-6, weight_decay=0)`.
  Fallback to `torch.optim.AdamW` if bnb unavailable.

Both on the claimed `cuda:0`. 2 × 7B bf16 + 8-bit AdamW states ≈ 45 GB.

## Routing override

SCAR routing is bypassed: `w_math = 1`, `w_hindi = w_format = 0` (not imported;
simply not instantiated). Per-position loss reduces to:

```
p_t   = softmax(student_logits[t]) | C_t
q_t   = softmax(T_math_logits[t]) | C_t            (detached)
kl_t  = min(KL(p_t || q_t), adv_clip)
loss  = mean_t kl_t
```

`C_t = build_candidate_set(student_logits, {"math": T_math_logits}, R_x=["math"], C=16)`.

Reverse-KL direction (student → stop_grad(target)) matches `loss_reverse_kl`
semantics; T_math's distribution serves as the target because it's the only
required skill.

## Training loop

- On-policy rollouts: `student.generate(greedy, max_new_tokens=512)`.
- Grad-accum: per-micro-batch loss is scaled by `1/batch` before `.backward()`.
- Optimizer step after every `batch=16` accepted rollouts:
  - compute pre-clip gnorm;
  - `clip_grad_norm_(..., grad_clip=0.5)`;
  - if `pre_gnorm > watchdog_gnorm=100` or non-finite → **SKIP** the step,
    `zero_grad`, increment `bad_streak`.
  - 10 consecutive bad steps → `raise SystemExit` (STOP, no silent patch).

At `batch=16`, 100 training rows → ≈ 6 optimizer steps (any partial accum at the
end is dropped).

## Probe KL measurement (`_measure_kl_probe`)

Student in `eval()`, no grad. For each probe:

1. greedy rollout up to 512 tokens.
2. teacher-force student + T_math on `(prompt + rollout)`.
3. per rollout position: build C_t, restrict + renorm both distributions on it,
   compute `KL(p_sub || q_sub)`.
4. mean over positions of that probe.

`mean_kl` across all probes is the single number compared pre/post.

## Output schema

- `scar_phase0/reports/check10/kl_start.json` / `kl_end.json`:
  ```
  {"mean_kl": float, "per_prompt_kl": [float, ...]}
  ```
- `loss.jsonl` (one row per optimizer step):
  ```
  {"step": int, "pre_gnorm": float, "skipped": bool,
   "micro_loss_last": float}        # the last field only present on accepted steps
  ```
- `verdict.json`:
  ```
  {"check": "check10", "verdict": "PASS"|"FAIL",
   "kl_start": float, "kl_end": float, "delta": float,
   "n_train": int, "n_probe": int, "n_opt_steps": int,
   "pass_criteria": {"kl_end < kl_start": bool}}
  ```

Exit 0 on PASS, 2 on FAIL.

## Smoke

`--smoke` dumps synthetic `kl_start.mean_kl=1.2345`, `kl_end.mean_kl=0.4567`,
asserts verdict logic classifies PASS and all required keys exist.
