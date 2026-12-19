# `base_de_bias` — toy walkthrough (eq. 7)

Function in `scripts/opd_train_scar.py`.

## Eq. 7 verbatim (scar_phase0/paper_equations.md, sec 1.3)

```
A^{db}_{k,t}  =  [ A_{k,t}  -  (1 / m_k) sum_{j=1..m_k}
                    JS( q_{0,t}, q_tilde^{(k,j)}_{0,t} ) ]_+
```

where [z]_+ = max(z, 0); q_{0,t} is pi_0 on the REAL prompt restricted to C_t; q_tilde^{(k,j)}_{0,t} is pi_0 on the rival-swapped prompt (same m_k rivals used for teacher k), restricted to the same C_t.

## Toy

Continue from the eq. 6 walkthrough (A ≈ 0.0977 for the toy pair).

pi_0 distributions on the same C_t with the same rivals:
- q_{0,t}               = [0.4, 0.3, 0.2, 0.1]
- q_tilde^{(k,1)}_{0,t} = [0.3, 0.3, 0.2, 0.2]  (mild baseline sensitivity)
- q_tilde^{(k,2)}_{0,t} = [0.4, 0.3, 0.2, 0.1]  (identical → JS = 0)

## By-hand

**Base signature**:

`counterfactual_attribution(q_{0,t}, [q_tilde_{0,t}^{(k,1)}, q_tilde_{0,t}^{(k,2)}])`

j = 1: JS([0.4, 0.3, 0.2, 0.1], [0.3, 0.3, 0.2, 0.2]).
  m = [0.35, 0.3, 0.2, 0.15]
  (Compute each KL by hand — we rely on the function's own `counterfactual_attribution` helper internally.)

j = 2: 0.

Function gives: **base_sig ≈ 0.006039**.

**A^{db}**:

```
A^{db}  =  max(0, A - base_sig)
         =  max(0, 0.097655 - 0.006039)
         ≈  0.091616
```

## Function output (smoke test)

```
A^db = 0.091616   by-hand = 0.091616   base_sig=0.006039
```

Matches to 1e-5.

**Clamp test**: with `A_small = 1e-6 << base_sig = 0.006`, the subtraction is negative, clamped to 0:
```
clamp when A < base_sig: A^db = 0.000000  (should be 0.0)  ✓
```

## What this tells the reviewer

- **Base de-bias leverages the same `counterfactual_attribution` helper** on pi_0 instead of teacher k. This guarantees the subtracted "generic sensitivity" is computed exactly the same way as the signal — same JS formula, same log base, same averaging over m_k. If `counterfactual_attribution` later changes (it shouldn't), both sides change in lockstep.
- **Caller invariant: SAME m_k rivals.** The rivals used to compute `A_{k,t}` and the rivals used to compute `A_{0,t}` MUST be the same set `V_k(x) = {r_{k,1}, ..., r_{k,m_k}}`. If the caller passes a different rival set for pi_0, base-de-biasing compares apples to oranges. This is checked structurally only at the shape level (same m_k); the content invariant is a caller discipline.
- **Clamp to ≥ 0**. When pi_0 is more sensitive than the teacher, A^{db} = 0: the signal looks "all generic", nothing attributable. This cannot go negative — that would flip the sign in eq. (9)'s EMA.
- **No gradient flow.** All inputs are detached (pi_0 is frozen, q_tilde are frozen-teacher outputs, A_kt is a measurement). This is a scalar statistic that feeds the budget (eq. 12-14) and the weight calibration (eq. 9-10), never the student loss directly.
- **Explicit cost.** Per paper § 1.5, de-biasing adds m_k more pi_0 teacher-forced prefills per skill per position. The function itself only does the JS math; the caller runs the forward passes.
