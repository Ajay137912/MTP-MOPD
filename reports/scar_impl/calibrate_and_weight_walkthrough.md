# `calibrate_and_weight` — toy walkthrough (eq. 9 + eq. 10)

Function in `scripts/opd_train_scar.py`.

## Eq. 9 verbatim (scar_phase0/paper_equations.md, sec 1.3)

```
mu_k      <-  (1 - alpha) * mu_k  +  alpha * overline{A_hat_{k,.}}
r_{k,t}   =   A_hat_{k,t} / mu_k
```

Mean is over positions in the current batch whose prompt requires k. α=0.99 default.

## Eq. 10 verbatim (sec 1.3)

```
                   { (eps + r_{k,t})^gamma / sum_{j in R(x)}(eps + r_{j,t})^gamma ,  k in R(x) and sum_{j in R(x)} r_{j,t} >= tau
w_{k,t}   =        { 1 / |R(x)|                                                  ,  k in R(x) and sum_{j in R(x)} r_{j,t} <  tau
                   { 0                                                           ,  k not in R(x)
```

Defaults: ε=0.05, γ=2, τ=0.1. **tau gate uses raw r, not (ε+r)^γ** — matches paper text literally.

## Toy

T = 4 positions, 3 skills, mixed R(x):

| t | R(x) | A_hat_math | A_hat_hindi | A_hat_format |
|---|---|---|---|---|
| 0 | {math, hindi}     | 0.5   | 0.4  | — |
| 1 | {math, format}    | 0.01  | —    | 0.01 |
| 2 | {hindi}           | —     | 0.6  | — |
| 3 | {math,hindi,fmt}  | 0.3   | 0.2  | 0.1 |

Init μ = {math: 1, hindi: 1, format: 1}, α = 0.99.

## By-hand — Eq. 9 (EMA update)

- **math**: positions with k∈R(x) are {0, 1, 3}, A values {0.5, 0.01, 0.3}, mean = 0.27. μ_new = 0.01·1 + 0.99·0.27 = **0.2773**.
- **hindi**: positions {0, 2, 3}, values {0.4, 0.6, 0.2}, mean = 0.4. μ_new = 0.01 + 0.99·0.4 = **0.406**.
- **format**: positions {1, 3}, values {0.01, 0.1}, mean = 0.055. μ_new = 0.01 + 0.99·0.055 = **0.06445**.

Function output: `{math: 0.2773, hindi: 0.406, format: 0.06445}` ✓

## By-hand — Eq. 10 pos 0 (softmax branch)

At pos 0, R(x) = {math, hindi}.
- r_math = 0.5 / 0.2773 = 1.803
- r_hindi = 0.4 / 0.406 = 0.985
- sum_r = 2.788 > τ=0.1 → softmax branch
- (ε + r_math)^γ = (0.05 + 1.803)^2 = 1.853^2 = **3.434**
- (ε + r_hindi)^γ = (0.05 + 0.985)^2 = 1.035^2 = **1.071**
- sum = 4.505
- w_math = 3.434/4.505 = **0.7623**; w_hindi = 1.071/4.505 = **0.2377**
- w_format = 0 (not required)

Function output pos 0: `math=0.7621, hindi=0.2379, format=0.0` — matches to 1e-3 (bf16/float32 rounding). ✓

## By-hand — full w matrix (function output)

| t | w_math | w_hindi | w_format | sum |
|---|---|---|---|---|
| 0 | 0.7621 | 0.2379 | 0.0000 | 1.0000 |
| 1 | 0.1496 | 0.0000 | 0.8504 | 1.0000 |
| 2 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 3 | 0.3094 | 0.0711 | 0.6195 | 1.0000 |

## Invariants verified

- **(a)** `w_{k,t} = 0` for all (k, t) with k ∉ R(x): math_pos2=0, hindi_pos1=0, format_pos0=format_pos2=0 ✓
- **(b)** `sum_k w_{k,t} = 1` at every position ✓ (printed above)
- **(c)** τ-fallback branch (sum_r < τ): dedicated toy with `A = {math: 0.0005, hindi: 0.0005}` produced r ≈ 0.048, sum_r ≈ 0.096 < 0.1 → uniform weights {math: 0.500, hindi: 0.500} ✓
- **(d)** softmax-branch hand-match at pos 0 ✓ (above)
- **(e)** NaN input rejection: passing `A_hat["math"] = [nan]` → `ValueError("skill 'math': A_hat contains NaN")` ✓

## What this tells the reviewer

- **Pure function**: `mu_k_running` is NOT mutated. Caller does `mu_k_running = mu_new`.
- **tau gate is on raw r, not (ε+r)^γ**. Paper text is explicit: "sum_{j∈R(x)} r_{j,t} ≥ τ". Flagged in the function docstring.
- **Uniform fallback is 1/|R(x)|**, not 1/|skills|. If a prompt requires only {hindi} (|R|=1), that skill gets weight 1 (visible at pos 2 above).
- **mu_k default = 1.0** when skill unseen at init; paper doesn't specify init. 1.0 makes r_{k,t} = A_hat_{k,t} on batch 1, so weights are driven by raw attribution on the very first update. Alternative: warm-start by running one batch with mu=0 then setting mu to that batch's mean. Flagged for reviewer.
- **Gradient**: no gradient flows through the EMA state. All inputs are detached attribution scalars + bool masks. Returned weights are consumed by `poe_target` which the caller ALSO detaches before feeding to the loss (per the eq. 2 docstring now updated to say both q AND w must be detached).
