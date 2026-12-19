# `poe_target` — toy walkthrough (eq. 2)

Function in `scripts/opd_train_scar.py`.

## Eq. 2 verbatim (scar_phase0/paper_equations.md, sec 1.2)

```
T_t(v)  =  (1 / Z_t) * prod_{k in R(x)} q_{k,t}(v) ** w_{k,t}

Z_t     =  sum_{u in C_t}  prod_{k in R(x)} q_{k,t}(u) ** w_{k,t}
```

Preconditions:
- q_{k,t} already restricted to C_t and renormalised to sum to 1 on C_t.
- sum_{k in R(x)} w_{k,t} = 1.

## Toy

Carrying over from the eq. 1 toy (|C_t| = 8, indices 0..7). Restrict each
teacher's logits to C_t and softmax-renormalise:

- q_math   on C_t: [0.0269, 0.0732, 0.0163, 0.5407, 0.3280, 0.0099, 0.0036, 0.0013]
- q_hindi  on C_t: [0.0236, 0.0389, 0.0641, 0.0143, 0.1057, 0.1742, 0.4736, 0.1057]

Weights (one position): w_math = 0.6, w_hindi = 0.4 (sums to 1).

## By-hand at two selected tokens

At token id 3:
```
log q_math(3)  = log 0.5407 = -0.6152
log q_hindi(3) = log 0.0143 = -4.2478
log T_unnorm(3) = 0.6 * -0.6152  +  0.4 * -4.2478
               = -0.3691 + -1.6991 = -2.0682
```

At token id 4:
```
log q_math(4)  = log 0.3280 = -1.1151
log q_hindi(4) = log 0.1057 = -2.2461
log T_unnorm(4) = 0.6 * -1.1151  +  0.4 * -2.2461
               = -0.6690 + -0.8984 = -1.5675
```

So, before normalising, T_unnorm(4) / T_unnorm(3) = exp(-1.5675 - (-2.0682))
                                                  = exp(0.5007) = 1.650.

The ratio is invariant under normalisation, so this must also equal
T(4) / T(3) in the function's output.

## Function output (smoke test)

```
Eq.2  T_t:  [0.0501, 0.1114, 0.0553, 0.2480, 0.4089, 0.0612, 0.0501, 0.0151]  sum= 1.0
```

- `sum(T_t) = 1.0` — the normalisation Z_t is correctly applied.
- Ratio check: T(4) / T(3) = 0.4089 / 0.2480 = 1.649 ≈ 1.650 (rounding). Matches by-hand.

## What this tells the reviewer

- The function computes T_t in log-space (sum of w * log q + log-sum-exp over
  C_t) rather than naive products, which keeps it stable when any q_k is tiny.
- An `eps = 1e-30` floor inside `log(q + eps)` prevents log(0) NaNs if any
  required teacher assigns exactly zero to some token in C_t. This is a
  numerical choice, not a paper rule; it is strictly smaller than any
  probability a bf16/fp32 forward pass produces, so T_t is unaffected on real
  teacher distributions.
- Precondition check: the function raises if sum_k w_{k,t} != 1 at a loose
  tolerance (1e-4). Catches miscomputed weights early.
- Gradient: neither q_{k,t} nor w_{k,t} are supposed to carry student
  gradient; the eq. (3) stop-gradient discipline requires T_t itself to be
  detached by the caller before it goes into the loss.
