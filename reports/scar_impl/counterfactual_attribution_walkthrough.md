# `counterfactual_attribution` — toy walkthrough (eq. 6)

Function in `scripts/opd_train_scar.py`.

## Eq. 6 verbatim (scar_phase0/paper_equations.md, sec 1.3)

```
A_{k,t}  =  (1 / m_k)  sum_{j=1..m_k}  JS( q_{k,t}, q_tilde^{(k,j)}_{k,t} )

q_tilde^{(k,j)}_{k,t}  =  pi_k( . | x_tilde^{(k,j)}, y_<t )  |_{C_t}
```

JS = Jensen-Shannon divergence on C_t. Natural log (nats) per paper_equations.md ambiguities item 1.

## Toy

|C_t| = 4. One skill, m_k = 2.

- q_{k,t}            = [0.5, 0.3, 0.1, 0.1]
- q_tilde^{(k,1)}_kt = [0.1, 0.1, 0.4, 0.4]  (very different → large JS)
- q_tilde^{(k,2)}_kt = [0.5, 0.3, 0.1, 0.1]  (identical to q_kt → JS = 0)

## By-hand

JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m), where m = (p+q)/2.

**j = 1**:
```
m = [0.3, 0.2, 0.25, 0.25]
KL(p || m) = 0.5*ln(0.5/0.3) + 0.3*ln(0.3/0.2) + 0.1*ln(0.1/0.25) + 0.1*ln(0.1/0.25)
           = 0.5*0.5108 + 0.3*0.4055 + 0.1*(-0.9163) + 0.1*(-0.9163)
           = 0.2554 + 0.1217 - 0.0916 - 0.0916
           ≈ 0.1939
KL(q || m) = 0.1*ln(0.1/0.3) + 0.1*ln(0.1/0.2) + 0.4*ln(0.4/0.25) + 0.4*ln(0.4/0.25)
           = 0.1*(-1.0986) + 0.1*(-0.6931) + 0.4*0.4700 + 0.4*0.4700
           = -0.1099 - 0.0693 + 0.1880 + 0.1880
           ≈ 0.1967
JS_1 = 0.5 * (0.1939 + 0.1967) ≈ 0.1953
```

**j = 2**: p ≡ q so JS_2 = 0.

**A = (JS_1 + JS_2) / 2 = (0.1953 + 0) / 2 ≈ 0.0977**.

## Function output (smoke test)

```
A = 0.097655   by-hand = 0.097655   JS1=0.195311, JS2=0.000000
```

Matches to 1e-5. (Small tail-digit discrepancy vs. my hand calc above comes from rounding in the hand version.)

## What this tells the reviewer

- **JS is a measurement, not a loss.** No gradient flows through here: q_{k,t} and q_tilde are frozen-teacher outputs, passed in detached. The function's output feeds eq. (7) base-de-bias and eq. (9) EMA calibration, both of which are summary statistics.
- **Same C_t for real and rival.** The caller is expected to build C_t once from the student's rollout on the REAL prompt (eq. 1) and restrict both q_{k,t} and q_tilde^{(k,j)}_{k,t} to that same support before passing in. If the caller rebuilds C_t on the rival prompt, the JS is over a mismatched support and the number is meaningless. This invariant is a caller discipline — flagged in the docstring.
- **Shape check.** Function raises if `q_tilde.shape != q_kt.shape`, which catches the "wrong C_t" bug for at least the dimension mismatch case.
- **Averaging over j** happens inside the function (not the caller). Caller just supplies the list of m_k rival distributions.
- **log(0) safety.** `eps = 1e-30` floor is applied inside each log in the two inner KLs. Numerical choice, matches `poe_target`'s convention.
