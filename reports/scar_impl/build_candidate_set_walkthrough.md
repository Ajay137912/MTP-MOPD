# `build_candidate_set` — toy walkthrough (eq. 1)

Function in `scripts/opd_train_scar.py`.

## Eq. 1 verbatim (scar_phase0/paper_equations.md, sec 1.1)

```
C_t  =  Top_C( pi_theta(.|h_t) )  u  u_{k in R(x)}  Top_C( pi_k(.|h_t) )
```

pi_0 is NOT in the union (see paper_equations.md "summary of ambiguities", item 7).

## Toy

Vocab size V = 8. Required skills R_x = {math, hindi}. C = 3.

Logits (one state, one position):

| token id | student | T_math | T_hindi |
|---|---|---|---|
| 0 |  3.0 |  1.0 | 0.5 |
| 1 |  2.0 |  2.0 | 1.0 |
| 2 |  1.5 |  0.5 | 1.5 |
| 3 |  0.1 |  4.0 | 0.0 |
| 4 |  0.0 |  3.5 | 2.0 |
| 5 | -1.0 |  0.0 | 2.5 |
| 6 | -2.0 | -1.0 | 3.5 |
| 7 | -3.0 | -2.0 | 2.0 |

## By-hand

- Student Top-3 by logit: ids [0, 1, 2] (logits 3.0, 2.0, 1.5).
- T_math Top-3: ids [3, 4, 1] (logits 4.0, 3.5, 2.0).
- T_hindi Top-3: ids 6 (3.5), 5 (2.5), and one of {4, 7} tied at 2.0. torch.topk's deterministic tie-break picks id 7 here, so Top-3 = [6, 5, 7].
- Union = {0, 1, 2} u {3, 4, 1} u {6, 5, 7} = {0, 1, 2, 3, 4, 5, 6, 7} (|C_t| = 8).

## Function output (smoke test)

```
Eq.1  C_t indices: [0, 1, 2, 3, 4, 5, 6, 7]  |C_t|= 8
```

Matches by-hand exactly.

## What this tells the reviewer

- Top-C is argmax selection; no gradient flow, no softmax normalisation needed to get the support.
- Tied logits produce a torch.topk-chosen single tie-break — deterministic for a given seed, but not symmetric between tied ids. Downstream (eq. 2 PoE) renormalises on the union, so the tie choice only affects which id joins C_t, never the probabilities we end up training against.
- pi_0's top-C is NOT included in the union, matching the paper. pi_0 is evaluated on this same C_t later (eq. 7 base de-biasing).
- The paper's precondition "Restricting the student and the target to the same support keeps the reverse KL finite" is satisfied because the caller renormalises both p_t and T_t on this exact set.
