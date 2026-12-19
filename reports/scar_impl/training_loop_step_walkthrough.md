# `training_loop_step` — synthetic-tensor walkthrough (sec 1.4)

Function in `scripts/opd_train_scar.py`.

## What this function is

A **pure** single-step SCAR routing + reverse-KL loss, parametrised by per-position restricted distributions that the **caller** builds from real student/teacher/π₀ forwards. No vLLM, no teacher-model objects, no checkpoint I/O live inside this function — those are the outer-loop wrapper's job.

This split matches the user's STEP-3 directive: *"Reuse opd_train_async infra; only swap in the SCAR routing."* The outer loop (in a separate thin wrapper that mirrors `opd_train_async.train()`) is responsible for:

1. Student rollout via vLLM → list of (prompt, student rollout, prev-token ids per position).
2. Student forward on (prompt+rollout) via HF → full-vocab `student_logits` with `requires_grad`.
3. Teacher_k forward on (prompt+rollout) via HF, detached, per k∈R(x).
4. π₀ forward on (prompt+rollout) via HF, detached.
5. For each k∈R(x): `rival_swaps(x, k)` → m_k rival prompts; teacher_k + π₀ forwards on each rival prompt + rollout.
6. Per-position `build_candidate_set` → C_t.
7. Per-position restriction + renorm of every distribution to C_t.
8. **Call `training_loop_step`** with all of these.
9. `loss.backward()`, `optimizer.step()`, append `kl_per_skill` to `scar_state['kl_history'][k]`.
10. Every N=50 steps: run probe set → compute `checker_passes`; call `skill_budget(...)` with the echoed `restricted_*`, `candidate_sets`, `student_topC_sets`, `attribution_weights=w_kt`, `kl_history` → new `b_k`; pass to the prompt-selection step for the next window.

## Why this split is safe

- **No invented formulas**: every per-skill attribution step is `counterfactual_attribution` → `base_de_bias` → `language_carry` → `calibrate_and_weight` → `poe_target` → `loss_reverse_kl`, in that order, each already verified against its paper equation.
- **Detachment invariant**: teacher-side quantities are detached on entry (caller invariant); `A_raw`, `A_db`, `A_hat`, `w_kt` are detached before `poe_target` via explicit `.detach()`.
- **`sum_k w_{k,t} = 1`** at positions with any required skill: enforced twice — once by `calibrate_and_weight`, and again by an explicit renormalisation across `R(x_t)` before building `T_t`. The paper's eq. (2) precondition is the stricter of the two; `poe_target` asserts it.
- **Positions with `|R(x_t)| = 0`** contribute 0 to the loss (no PoE target defined) and `sum_k w_{k,t}` is 0 there. `length_mask` is independent: the caller can zero out pads too.
- **Bitwise determinism**: no internal RNG, `torch.unique(sorted=True)` is reproducible, `logsumexp` is deterministic. Smoke test (f) confirms two identical calls produce identical `loss.item()`, `mu_new`, and `w_kt` tensors.
- **Velocity-history input**: the function **returns** `kl_per_skill` (K̄_batch_k per eq. 14 numerator) — the caller appends it to `scar_state['kl_history'][k]` **after** `optimizer.step()` succeeds, so a NaN step cannot contaminate the velocity window.

## Smoke test (8 criteria, all PASS)

Script: `scar_phase0/tier3_pipeline/test_training_loop_step_smoke.py`

Toy rollout: L=8 positions, |C_t|=12, 3 skills.  R(x_t) schedule:

| t | math | hindi | format |
|---|---|---|---|
| 0-2 | ✓ | ✓ | ✓ |
| 3-4 | ✓ | ✗ | ✓ |
| 5-6 | ✗ | ✓ | ✗ |
| 7 | ✗ | ✗ | ✗ |

### Raw output

```
loss              = 0.338687
w_sum per t       = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
w std per skill   = {math: 0.4334, hindi: 0.4590, format: 0.3500}
student grad-norm range = [5.59e-01, 1.13e+00]
mu_new            = {math: 0.0199, hindi: 0.0237, format: 0.0230}
kl_per_skill      = {math: 0.3731, hindi: 0.5623, format: 0.3462}
step: 100 -> 101
```

### Verdict table

| Criterion | Result |
|---|---|
| (a) loss finite | **PASS** (0.338687) |
| (b) sum_k w = 1 where any skill required | **PASS** (1.0 at t=0..6; 0.0 at t=7) |
| (c) w_{k,t} = 0 off-mask | **PASS** (checked all three skills) |
| (d) max per-skill std of w > 0.05 (non-uniform) | **PASS** (min 0.35, max 0.46) |
| (e) `loss.backward()` reaches student inputs, grads finite | **PASS** (norm 0.56–1.13) |
| (f) bitwise determinism across two identical calls | **PASS** |
| (g) `scar_state['step']` bumped by 1 | **PASS** (100 → 101) |
| (h) `kl_per_skill[k]` nonneg and finite | **PASS** |

## What this walkthrough does NOT prove

The synthetic smoke test verifies the **SCAR routing math inside one step**. It does NOT prove:

- The caller correctly builds per-skill rival prompts (the `rival_swaps` regression test covers that separately).
- Real student/teacher/π₀ forwards are wired correctly against this signature — needs CHECK 7's integration run.
- Checkpoint/resume works end-to-end — the function is deterministic but the outer loop's checkpoint shape needs user sign-off (what goes in: optimizer state, `scar_state`, torch/numpy/python RNG, data-loader iterator).
- Budget refresh on a real probe set — needs CHECK 10/11 (integration-level, GPU-time-expensive).

These are the three gates that CHECK 7, CHECK 10, and CHECK 11 close. They are blocked on (a) user sign-off on the training_loop_step signature above, (b) a designated outer-loop wrapper file to host it, and (c) GPU time.
