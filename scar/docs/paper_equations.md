# SCAR paper — equations 1–14 extracted verbatim

**Source**: `routing.pdf` (anonymous NeurIPS 2026 submission, title "scar"), pages 1–3.
**Extraction date**: 2026-12-13.
**Extraction rule**: equations copied character-for-character as rendered in the PDF text layer; symbol substitutions only where ASCII cannot render (e.g. `∏` kept as-is; `C_t` instead of the italic cursive C). No paraphrase. Section context quoted immediately above each equation. Table 1 default hyperparameters pasted at the end.

**Note**: equations in the paper are numbered (1)–(14). Eq. (4) is a mathematical identity used in the "Relation to weighted multi-teacher OPD" paragraph to prove the PoE loss has the same gradient as the weighted-sum loss — it is **not** a design equation and is not in the 10-function implementation spec, but I include it for completeness so nothing from the Method section is missing.

---

## § 1.1 Setting and notation

> "We have a student π_θ, a frozen base model π_0 (the student's initialisation), and frozen teachers {π_k}_{k∈S}, each fine-tuned from π_0. For a student rollout y ∼ π_θ(· | x) we write h_t = (x, y_<t) for the state at position t. All distributions at position t are restricted to the candidate set"

### Eq. (1) — Candidate set

```
C_t  =  Top_C( π_θ(· | h_t) )  ∪  ⋃_{k ∈ R(x)}  Top_C( π_k(· | h_t) )
```

> "and renormalised on it. We write p_t for the restricted student distribution and q_{k,t} for the restricted distribution of teacher k. Restricting the student and the target to the same support keeps the reverse KL finite."

**Function call this maps to (per user's spec)**: `build_candidate_set(student_logits, teacher_logits_list, R_x, C=16)`.

---

## § 1.2 Target and loss

> "Given per-position teacher weights w_{k,t} ≥ 0 with Σ_{k∈R(x)} w_{k,t} = 1 (Section 1.3), the target is a weighted product of experts over the required teachers:"

### Eq. (2) — PoE target

```
T_t(v)  =  (1 / Z_t) · ∏_{k ∈ R(x)} q_{k,t}(v)^{ w_{k,t} }

Z_t     =  Σ_{u ∈ C_t}  ∏_{k ∈ R(x)}  q_{k,t}(u)^{ w_{k,t} }

                                                           v ∈ C_t
```

> "The student is trained on its own rollouts with the reverse KL:"

### Eq. (3) — Reverse KL loss

```
L(θ)  =  E_x  E_{y ∼ π_θ(·|x)}  [  (1/|y|)  Σ_{t=1..|y|}  KL( p_t  ||  sg[ T_t ] )  ]
```

> "where sg[·] is stop-gradient; the weights are treated as constants within each update."

**Function calls**: `poe_target(q_restricted_per_teacher, w_kt, R_x)` for eq. (2); `loss_reverse_kl(p_t, T_t)` for eq. (3). **Critical implementation note from the paper**: `sg[T_t]` is stop-gradient applied to the **target T_t**, not to the teacher logits inside T_t. Weights are treated as constants in an update. This matters for Phase-0 Check 5's perturbation test — the perturbation of a teacher logit must happen before T_t is built so the gradient of L w.r.t. student params can see it. If sg were applied inside T_t to q_{k,t}, perturbing q wouldn't change the loss at all (not Check 5 FAIL — it would mean Check 5 can't test teacher plumbing this way).

---

### Eq. (4) — Equivalence to weighted-sum loss (identity, NOT a design equation)

> "Relation to weighted multi-teacher OPD. For any distribution p on C_t,"

```
Σ_{k ∈ R(x)}  w_{k,t} · KL(p || q_{k,t})  =  KL(p || T_t)  −  log Z_t
```

> "which follows by expanding both sides and using Σ_k w_{k,t} = 1. Since Z_t does not depend on p, the two objectives have identical gradients, so the product-of-experts target is equivalent to the weighted-sum loss of prior token-level routers such as TrustMOPD. We do not claim the target as a contribution; our contribution is how the weights w_{k,t} are computed."

**No function maps to this.** Documented for completeness only.

---

## § 1.3 Skill-attributed routing (SCAR) — Rival swaps

> "For each required skill k ∈ R(x) we define rival values V_k(x) = {r_{k,1}, …, r_{k,m_k}} of the same slot type as s_k, and counterfactual prompts"

### Eq. (5) — Rival-swap counterfactual prompt

```
x̃^{(k,j)}  =  x[ s_k  ←  r_{k,j} ],              j = 1, …, m_k
```

> "with all other segments and the template unchanged. For example, 'write in Hindi' becomes 'write in English'; 'exactly 3 bullets' becomes 'exactly 6 bullets' or 'no bullets'; a problem is perturbed within its template (e.g. √2 → √3, or different numerals). We swap rather than delete: deleting the problem makes every token unpredictable and would attribute the whole response to math, whereas a rival value changes only the tokens that depend on that segment."

**Function call**: `rival_swaps(x_segments, R_x, m_k=2)`. Note this is **not just a formula** — the paper says "rival values of the same slot type as s_k", so the implementation needs a rival registry per slot type (math-expression / language-instruction / format-constraint). The three examples in the paper are illustrative, not exhaustive.

---

## § 1.3 — Counterfactual attribution

> "Each skill is scored by its matched teacher. Keeping the student rollout y fixed (teacher forcing), we compare the teacher's prediction under the real and the swapped prompt:"

### Eq. (6) — Counterfactual attribution

```
A_{k,t}  =  (1 / m_k)  Σ_{j=1..m_k}  JS( q_{k,t} ,  q̃^{(k,j)}_{k,t} )

q̃^{(k,j)}_{k,t}  =  π_k( · | x̃^{(k,j)}, y_<t )  |_{C_t}
```

> "where JS is the Jensen–Shannon divergence on C_t. A_{k,t} is large exactly when the decision at position t depends on segment s_k. Comparing full distributions, rather than the probability of the sampled token alone, also captures positions where the decision depends on s_k even though the sampled token is likely under both prompts."

**Function call**: `counterfactual_attribution(q_kt_real, q_kt_swapped_list)`. **Clarifications from the paper text itself**:
- JS is on the restricted set `C_t` (not full vocab V).
- The teacher distribution under the swapped prompt is **also restricted to the same C_t** that was built from the real prompt's rollout — the notation `|_{C_t}` makes this explicit. Do NOT rebuild C_t for the swapped prompt.
- Normalization of JS: paper does not specify base of logarithm. Standard convention for JS in ML papers is natural log (nats). Flagging this as the one formula ambiguity, see summary at the bottom.

---

## § 1.3 — Base de-biasing

> "Some positions react to any prompt edit, regardless of skill. We remove this generic sensitivity by subtracting the same quantity measured under the base model:"

### Eq. (7) — Base-de-biased attribution

```
A^{db}_{k,t}  =  [ A_{k,t}  −  (1 / m_k)  Σ_{j=1..m_k}  JS( q_{0,t} ,  q̃^{(k,j)}_{0,t} ) ]_+
```

> "where q_{0,t} and q̃^{(k,j)}_{0,t} are defined analogously for π_0 and [z]_+ = max(z, 0)."

**Function call**: `base_de_bias(A_kt, A_0t)`. **Clarification**: q_{0,t} is π_0's distribution on the **real** prompt restricted to C_t; q̃^{(k,j)}_{0,t} is π_0's distribution on the **rival-swapped** prompt restricted to the same C_t. This requires m_k extra π_0 teacher-forced prefills per skill — per § 1.5 the paper says this is explicit cost ("the same number of π_0 prefills for de-biasing").

---

## § 1.3 — Language carry

> "Once the prefix is in Hindi, later tokens remain Hindi even under the swapped instruction, so A_{hindi,t} is strong at the start of a language run and weak afterwards. The language decision is, however, re-taken after every language-neutral token (digits, mathematical symbols, LaTeX, punctuation, bullet markers, line breaks), which is where Hindi outputs tend to drift into English. Let N be the set of language-neutral tokens. We propagate the language attribution along a run and refresh it at these commitment points:"

### Eq. (8) — Language carry

```
                    { A^{db}_{hindi,t}                              , t = 1 or y_{t-1} ∈ N
Â_{hindi,t}   =     {
                    { max( A^{db}_{hindi,t} ,  ρ · Â_{hindi,t-1} ) , otherwise
```

> "with decay ρ ∈ [0, 1). For the other skills, Â_{k,t} = A^{db}_{k,t}."

**Function call**: `language_carry(A_hindi_db, y_prev_token, neutral_set, rho=0.9)`. **Clarifications**:
- Only applies to the hindi skill. For math and format: `Â_{k,t} = A^{db}_{k,t}` (identity).
- `N` = {digits, math symbols, LaTeX, punctuation, bullet markers, line breaks}. Paper lists categories but not exact token id set — needs to be built from the tokenizer vocab. This is a specification gap flagged in the ambiguities section below.
- `Â_{hindi,0}` (initial) is defined by the first branch when t=1.

---

## § 1.3 — Calibration and weights

> "Attribution scales differ across teachers and slot types, so we normalise each skill by its own running mean:"

### Eq. (9) — EMA calibration

```
μ_k  ←  (1 − α) μ_k  +  α · overline{Â_{k,·}}

r_{k,t}  =  Â_{k,t} / μ_k
```

> "where overline{Â_{k,·}} is the mean over positions in the current batch whose prompt requires skill k, and α is the EMA rate."

### Eq. (10) — Weights (tri-case)

> "The weights are"

```
                 { (ε + r_{k,t})^γ / Σ_{j∈R(x)} (ε + r_{j,t})^γ  ,  k ∈ R(x)  and  Σ_{j∈R(x)} r_{j,t} ≥ τ
w_{k,t}    =    { 1 / |R(x)|                                     ,  k ∈ R(x)  and  Σ_{j∈R(x)} r_{j,t} < τ
                 { 0                                              ,  k ∉ R(x)
```

> "The floor ε > 0 keeps every required teacher in the product of Eq. [eq:poe], so each one retains a soft veto. The exponent γ > 0 controls sharpness, and γ → ∞ recovers hard per-token routing (the max-teacher ablation). Positions that no segment explains, such as generic connectives, fall back to uniform weights over R(x). For single-skill prompts, w_{k,t} = 1 for the only required skill."

**Function call**: `calibrate_and_weight(A_hat_kt, mu_k_running, R_x, eps=0.05, gamma=2, tau=0.1)`. Covers both eq. (9) and (10) per the user's spec.

---

## § 1.6 Skill budget and prompt selection

> "SCAR already tells us, token by token, which required skill a training signal belongs to. We reuse these weights to measure how much of each batch's signal goes to each skill, and we pick prompts so that this share follows a budget b_k that favours skills that are weak but still teachable."

### Eq. (11) — Attributed skill share (used inside budget / selection, not a standalone function)

```
m_k(x, y)  =  (1 / |y|)  Σ_{t=1..|y|}  w_{k,t},      Σ_{k ∈ R(x)}  m_k(x, y)  =  1
```

> "and for a batch B, M_k(B) = (1/|B|) Σ_{x ∈ B} m_k(x, y)."

### Eq. (12) — Weakness

> "Three per-skill signals (refreshed every N steps over the last window). Weakness is the recent checker failure rate,"

```
W_k  =  1  −  (1 / |S_k|)  Σ_{(x,y) ∈ S_k}  I_k(x, y)
```

> "where S_k is the D4 probe set for skill k plus recent rollouts with k ∈ R(x)."

### Eq. (13) — Learnability

> "Learnability is the attribution-weighted share of teacher k's corrective mass that lies inside the student's own top-C set (the 'within reach' part of the gap; cf. token teachability in OPD [confirm]),"

```
                    Σ_t  w_{k,t}  Σ_{v ∈ C_t ∩ Top_C(p_t)}  [ q_{k,t}(v)  −  p_t(v) ]_+
L_k   =    ────────────────────────────────────────────────────────────────────────────
                    Σ_t  w_{k,t}  Σ_{v ∈ C_t}                  [ q_{k,t}(v)  −  p_t(v) ]_+
```

### Eq. (14) — Velocity

> "Velocity is the relative decrease of the attribution-weighted reverse KL,"

```
K̄^{(n)}_k   =   [ Σ_t  w_{k,t} · KL( p_t  ||  q_{k,t} ) ]  /  [ Σ_t  w_{k,t} ]

V_k         =   max(  0 ,  ( K̄^{(n−N)}_k  −  K̄^{(n)}_k )  /  ( K̄^{(n−N)}_k  +  δ )  )
```

**Function call**: `skill_budget(val_losses_history, few_shot_losses, zero_shot_losses)` — spec names it this way but the paper's budget is built from **W_k (eq. 12), L_k (eq. 13), V_k (eq. 14)**, not from "few-shot" and "zero-shot" losses explicitly. The paper then combines them as (verbatim):

> "Budget. Each signal is scaled by its maximum over skills, Ŝ_k = S_k / max_j S_j, and combined with equal weights (no tuning): s_k = Ŵ_k + L̂_k + V̂_k. The budget is the projection of s_k / Σ_j s_j onto { b : b_min ≤ b_k ≤ b_max, Σ_k b_k = 1 }. The floor protects skills that look solved; the cap stops one skill from taking the whole batch."

Note: the user's function-name mnemonic "few_shot_losses / zero_shot_losses" doesn't match the paper's variable names. Not a formula ambiguity, just a function-signature mismatch — flagging so the user can rename the parameters before I write the function.

---

## Table 1 — Hyperparameter defaults (verbatim)

| Symbol | Meaning | Default |
|---|---|---|
| m_k | rival swaps per required skill | 2 **[confirm]** |
| ρ | language-carry decay | 0.9 **[confirm]** |
| γ | weight sharpness | 2 **[confirm]** |
| ε | weight smoothing | 0.05 **[confirm]** |
| τ | uniform fallback threshold on Σ_k r_{k,t} | 0.1 **[confirm]** |
| α | EMA rate for calibration μ_k | 0.99 **[confirm]** |
| C | top-C candidates per model | 16 **[confirm]** |
| N | budget refresh period (steps) | 50 **[confirm]** |
| b_min | budget floor | 0.15 **[confirm]** |
| b_max | per-skill cap | 0.6 **[confirm]** |
| κ | candidate pool multiplier | 4 **[confirm]** |

**Every default in Table 1 has a [confirm] marker in the paper itself.** The paper has not frozen them. If this project treats them as locked, that's an extra assumption on top of the paper.

---

## Summary of ambiguities / implementation gaps flagged while extracting

These are **not** me fabricating choices — they are specification gaps I need settled before writing the corresponding function.

1. **JS log base (eq. 6, 7)** — paper says "Jensen–Shannon divergence on C_t" without specifying log base (nats vs bits). Standard ML convention is nats (natural log). Decision: **use nats**, document in function docstring. (Won't ask you on this one; it's a universal convention. Flagging for the record.)
2. **Neutral-token set N (eq. 8)** — paper lists categories ("digits, mathematical symbols, LaTeX, punctuation, bullet markers, line breaks") but not the exact tokenizer-id set. For Qwen2.5 base the per-category sets need to be enumerated. **Needs decision:** approve a specific per-category token-id list, or use a regex-based classification applied to the decoded token string at build time (safer).
3. **Rival registry per slot type (eq. 5)** — paper gives three illustrative examples. The actual rival registry is not in the paper. **Needs the registry**: the mapping from each skill → list of ≥ m_k=2 slot-type-preserving rival values. Without it `rival_swaps` cannot be written.
4. **Function signature for `skill_budget`** — the user's spec names parameters `val_losses_history, few_shot_losses, zero_shot_losses`, but the paper's inputs are: recent checker-pass boolean arrays I_k on S_k (for W_k), the per-step attribution weights and teacher/student restricted distributions (for L_k), and the running history of attribution-weighted reverse KL per skill K̄^{(n)}_k (for V_k). **Needs sign-off** on renaming the parameters to match the paper.
5. **`δ` in eq. 14** — paper uses a `δ` in the denominator of V_k with no numeric value given. Must be a small positive to avoid divide-by-zero on the first window. Standard choice: δ = 1e-8. **Flagging; no specific choice is made yet.**
6. **How Σ_k b_k = 1 projection is done** — paper says "projection of s_k/Σ_j s_j onto {b : b_min ≤ b_k ≤ b_max, Σ_k b_k = 1}". This is a bounded-simplex projection with inequality box constraints. Standard algorithm: iterative water-filling (project onto Σ=1, clamp to [b_min, b_max], redistribute excess). **Needs confirmation** this is the intended algorithm — the paper does not specify.
7. **Base model π_0's role in the candidate set (eq. 1)** — eq. (1) includes Top_C(π_θ) and Top_C(π_k) for k∈R(x), but **not** Top_C(π_0). Yet eq. (7) requires q_{0,t} restricted to C_t. Fine — π_0 is evaluated on the C_t defined by student + teachers, not added to its own Top_C. Flagging so the implementation doesn't accidentally include π_0's top-C in the candidate union.

---

## Awaiting your review

Nothing has been coded. Track 1 holds here. On your approval of these extractions plus a decision on items 2–4 and 6 above, I'll write `scripts/opd_train_scar.py` with the fork-and-snapshot discipline.
