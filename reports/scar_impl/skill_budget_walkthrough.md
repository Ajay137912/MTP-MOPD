# `skill_budget` — toy walkthrough (eq. 11-14)

Function in `scripts/opd_train_scar.py`.

## Eq. 12-14 verbatim (scar_phase0/paper_equations.md, sec 1.6)

```
W_k = 1 - (1/|S_k|) sum_{(x,y) in S_k} I_k(x,y)                             (eq. 12 weakness)

L_k = [sum_t w_{k,t} * sum_{v in C_t ∩ TopC(p_t)} (q_{k,t}(v) - p_t(v))_+]
      /
      [sum_t w_{k,t} * sum_{v in C_t}             (q_{k,t}(v) - p_t(v))_+]  (eq. 13 learnability)

K_bar^{(n)}_k = [sum_t w_{k,t} * KL(p_t || q_{k,t})] / [sum_t w_{k,t}]
V_k = max(0, (K_bar^{(n-N)}_k - K_bar^{(n)}_k) / (K_bar^{(n-N)}_k + delta))  (eq. 14 velocity)
```

Combination (sec 1.6 last paragraph, verbatim):
> "Each signal is scaled by its maximum over skills, Ŝ_k = S_k / max_j S_j, and combined with equal weights (no tuning): s_k = Ŵ_k + L̂_k + V̂_k. The budget is the projection of s_k / Σ_j s_j onto { b : b_min ≤ b_k ≤ b_max, Σ_k b_k = 1 }."

Defaults (Table 1 + user sign-offs): N=50, δ=1e-8 ("numerical stabilizer, not paper-specified"), b_min=0.15, b_max=0.60.

## Projection algorithm

Iterative water-filling (user sign-off 2026-12-13):
1. Clamp each `b_k` to `[b_min, b_max]`.
2. Compute residual = 1 − Σ b_k.
3. If `|residual| < tol`: done.
4. Else: distribute `residual / #candidates` to candidates (b_k < b_max if residual>0, else b_k > b_min). Re-clamp. Iterate.

Feasibility pre-check: raises if `b_min * K > 1` or `b_max * K < 1`.

## Toy results (all 6 smoke tests)

### Toy 1 — ties (W_math = W_hindi)

`checker_passes = {math: [1,1,0,0], hindi: [0,1,1,0], format: [1,1,1,0]}` → W = {math:0.5, hindi:0.5, format:0.25}. Equal attribution weights across skills, same p/q → L = {1,1,1}, V = {0,0,0} (round-1).

Budget: `{math: 0.3636, hindi: 0.3636, format: 0.2727}`. 
- **Tie**: math == hindi ✓.
- **sum = 1.0 exactly** ✓.
- **bounds**: all in [0.15, 0.60] ✓.

### Toy 2 — zero-loss skill

`checker_passes[math] = [1,1,1,1]` → W_math = 0.0.

Budget: `{math: 0.2143, hindi: 0.4286, format: 0.3571}`. Math gets the lowest budget (as expected — nothing to learn). `sum=1`, `all ∈ [0.15, 0.60]` ✓.

### Toy 3 — NaN rejection

- `checker_passes["math"] = [NaN]` → `ValueError("checker_passes['math'] contains NaN")` ✓.
- `attribution_weights["math"] = [NaN, 0.5]` → `ValueError("attribution_weights['math'] contains NaN")` ✓.

### Toy 4 — round-1 (no history)

`kl_history = {math: [], hindi: [], format: []}` → V = {0, 0, 0} ✓.

### Toy 5 — N-step history with declining KL

`kl_history[k] = [2.0]*50 + [1.5]*50` so `hist[-N=-50] = 1.5`. Current p/q give `K̄_now ≈ 0.0592`.

By-hand: `V = max(0, (1.5 - 0.0592) / (1.5 + 1e-8)) ≈ 0.9605`. Function: V = 0.9605 ✓.

### Toy 6 — infeasible box

`b_min = b_max = 0.5` with 3 skills → `[1.5, 1.5]` does not contain 1.0 → `ValueError("infeasible budget box: ...")` ✓.

## Invariants verified in every passing test

- `sum_k b_k = 1` within 1e-6.
- `b_min ≤ b_k ≤ b_max` for all k.
- NaN in any input → `ValueError`.
- `V_k = 0` when `len(kl_history[k]) < N`.

## What this tells the reviewer

- **Combination rule is paper-verbatim**: per-signal max-normalise, then sum, then normalise, then project onto the box simplex. "Equal weights (no tuning)" per paper.
- **tau gate for eq. 10 is on raw r, not (ε+r)^γ** — paper text is explicit; `calibrate_and_weight` matches.
- **Velocity is one-sided**: `max(0, ...)`. Only improvement (KL dropping) raises velocity; regression (KL rising) gives V=0. This matches the paper's "relative decrease" wording.
- **δ is 1e-8**, placed INSIDE the denominator per paper eq. 14: `(K̄^(n-N) + δ)`. Stabilises round-1 only if `K̄^(n-N)` is 0, which is rare in practice.
- **"Mean over positions in current batch" (eq. 9)** is implemented by masking `A_hat` by `requires_skill_mask[k]` before `.mean()`. Positions where k ∉ R(x) do NOT contribute to μ_k's EMA update — matches paper.
- **Diagnostics attached**: `skill_budget._last_diag` carries W, L, V, K̄_now, W_hat, L_hat, V_hat, s, p_pre_projection, b. Caller can inspect for debuggability. Clears on next call.
- **No gradient flow**: all inputs are either scalar checker verdicts or already-detached attribution scalars + restricted dists (which are frozen teacher outputs). Returned budget is a plain `Dict[str, float]`.
