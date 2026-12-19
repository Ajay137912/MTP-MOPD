# `loss_reverse_kl` — toy walkthrough (eq. 3)

Function in `scripts/opd_train_scar.py`.

## Eq. 3 verbatim (scar_phase0/paper_equations.md, sec 1.2)

```
L(theta)  =  E_x  E_{y ~ pi_theta(.|x)}
             [ (1/|y|) sum_{t=1..|y|} KL(p_t || sg[T_t]) ]
```

- `sg[.]` is stop-gradient. Applied to the WHOLE PoE target T_t, not inside
  T_t to each q_{k,t} (paper_equations.md eq. 3 note). The caller must pass
  `T_t.detach()`.
- `|y|` is the rollout length for sequence y.
- KL is per-position KL on the restricted support C_t (eq. 1).

## Toy

Carrying over p_t and T_t from the eq. 2 walkthrough (|C_t| = 8 each):

- p_t  = [0.5803, 0.2135, 0.1295, 0.0319, 0.0289, 0.0106, 0.0039, 0.0014]
- T_t  = [0.0501, 0.1114, 0.0553, 0.2480, 0.4089, 0.0612, 0.0501, 0.0151]

Both sum to 1 on C_t. Natural log convention (paper doesn't specify base;
paper_equations.md "ambiguities" item 1 locks us to nats).

## By-hand per-position KL(p || T)

```
sum_v  p(v) * ( log p(v) - log T(v) )
```

Token-by-token contributions:

| v | p(v)    | T(v)    | log p    | log T    | p * (log p - log T) |
|---|---------|---------|----------|----------|-----|
| 0 | 0.5803  | 0.0501  | -0.5442  | -2.9937  |  1.4211 |
| 1 | 0.2135  | 0.1114  | -1.5436  | -2.1949  |  0.1391 |
| 2 | 0.1295  | 0.0553  | -2.0439  | -2.8947  |  0.1102 |
| 3 | 0.0319  | 0.2480  | -3.4453  | -1.3943  | -0.0654 |
| 4 | 0.0289  | 0.4089  | -3.5433  | -0.8942  | -0.0766 |
| 5 | 0.0106  | 0.0612  | -4.5449  | -2.7924  | -0.0186 |
| 6 | 0.0039  | 0.0501  | -5.5417  | -2.9937  | -0.0099 |
| 7 | 0.0014  | 0.0151  | -6.5705  | -4.1927  | -0.0033 |

Sum  ≈ **1.4967** per position.

## Multi-position batch

Toy batch: B = 2 sequences, L = 3 positions each, |C_t| = 8 at every position.
All positions identical to the one above (p_t = same, T_t = same). Length mask:

```
mask = [[1,1,1],
        [1,1,0]]
```

- Row 0: all three positions valid; KL_sum = 3 * 1.4967, |y| = 3 -> per-seq mean = 1.4967.
- Row 1: two valid positions; KL_sum = 2 * 1.4967, |y| = 2 -> per-seq mean = 1.4967.
- Batch mean = (1.4967 + 1.4967) / 2 = **1.4967**.

## Function output (smoke test)

```
Eq.3  loss (KL(p||T)):  1.496582
  by-hand per-pos KL:   1.496582
```

Matches by-hand exactly (within float precision).

## What this tells the reviewer

- The loss is a scalar across the batch, correctly normalising by the
  per-sequence rollout length `|y|`, not by max-length.
- KL is computed on the restricted support C_t, which is why p_t and T_t are
  shape (B, L, |C_t|). The natural `log(. + eps)` softens any zero-probability
  slots (eps = 1e-30), which can happen when a teacher is overwhelmingly
  confident in one token and leaves others < fp32 smallest representable.
- The caller MUST pass `T_t.detach()` because:
    * Eq. 3 explicitly stop-gradients T_t.
    * If T_t is not detached, gradient flows into the teachers, which are
      frozen in SCAR — this would silently train the teachers and ruin the
      entire routing claim. This is the single most error-prone caller
      invariant in the whole SCAR training loop.
- Per-position summation of `p * (log p - log T)` is the direction (REVERSE
  KL, i.e. student first). Flipping to KL(T || p) would be the forward KL
  (mode-covering), which is NOT what the paper writes.
