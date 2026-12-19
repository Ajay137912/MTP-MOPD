# `language_carry` — toy walkthrough (eq. 8)

Function in `scripts/opd_train_scar.py`. Neutral set N built by `scar_phase0/tier3_pipeline/build_neutral_tokens.py`, dumped to `scar_phase0/reports/scar_impl/neutral_tokens.json`.

## Eq. 8 verbatim (scar_phase0/paper_equations.md, sec 1.3)

```
                      { A^db_{hindi,t}                              , t = 1 or y_{t-1} in N
A_hat_{hindi,t}  =    {
                      { max( A^db_{hindi,t}, rho * A_hat_{hindi,t-1} ) , otherwise
```

ρ ∈ [0, 1). Table 1 default ρ = 0.9 [confirm]. "For the other skills, A_hat_{k,t} = A^db_{k,t}."

## Neutral set N — build and dump

Method: regex-on-decoded-string at build time (Ambiguity 2 user sign-off 2026-12-14). Loads the student tokenizer (Qwen2.5-7B), decodes every id 0..|V|-1, classifies by the first matching regex in {whitespace, digits, math_symbols, latex, punctuation, bullet_markers}, dumps union to JSON for review.

Result (`scar_phase0/reports/scar_impl/neutral_tokens.json`):

| category | count | sample decoded |
|---|---|---|
| punctuation      | 1833 | `!`, `"`, `(`, `)`, `,`, `.`, `:` |
| latex            | 1558 | `$`, `\\`, `{`, `}`, ` {`, ` }`, ` {\n`, ` $` |
| math_symbols     |  685 | `%`, `&`, `*`, `+`, `-`, `/`, `<`, `=` |
| whitespace       |  441 | `\t`, `\n`, `\x0b`, `\x0c`, `\r`, ... |
| bullet_markers   |   23 | ` –`, ` —`, `—`, `–`, `•`, ` •`, `——`, ` ·` |
| digits           |   22 | `0`..`9` plus space-prefixed variants |
| **total |N|**    | **4562** | (out of V=151665, ~3.0% of vocab) |

line_breaks subset (contains `\n` or `\r`): 441 ids (subset of whitespace).

## Toy 1 — hand-traced carry

Sequence: L=6. A^db_{hindi,t} = [0.8, 0.1, 0.1, 0.2, 0.1, 0.1]. Neutral set = {11} (just the comma for this toy). y_prev_ids at each position:

| t | y_{t-1} | in N? | A^db_t | rule applied | A_hat_t |
|---|---|---|---|---|---|
| 0 | — (t=1 branch) | — | 0.8 | refresh | 0.8 |
| 1 | 99999 (non-neutral) | no | 0.1 | max(0.1, 0.9·0.8) | **0.72** |
| 2 | 99998 | no | 0.1 | max(0.1, 0.9·0.72) | **0.648** |
| 3 | 99997 | no | 0.2 | max(0.2, 0.9·0.648) | **0.5832** |
| 4 | 11 (comma, IN N) | yes | 0.1 | refresh | 0.1 |
| 5 | 99996 | no | 0.1 | max(0.1, 0.9·0.1) | 0.1 |

Function output (smoke test):
```
[0.8000, 0.7200, 0.6480, 0.5832, 0.1000, 0.1000]
```

All six positions match by-hand to 1e-6. ✓

Semantics check — at t=4 the comma refreshes the carry: before the comma, the hindi signal decays from 0.8 down to 0.5832; the comma commits a language-neutral position, re-takes the decision, and A^db resets to its raw 0.1.

## Toy 2/3 — identity for non-hindi skills

```
language_carry(A_db, y_prev, skill='math',   ...)  returns A_db unchanged.  ✓
language_carry(A_db, y_prev, skill='format', ...)  returns A_db unchanged.  ✓
```

## Toy 4 — all neutral positions → identity on hindi

If every y_{t-1} ∈ N, every position refreshes:
```
A_db  = [0.5, 0.2, 0.1, 0.4]
A_hat = [0.5, 0.2, 0.1, 0.4]   (identity)
```

Verified via function.

## Toy 5 — ρ = 0 → identity even on non-neutral

ρ = 0 kills the carry (0 · A_hat_{t-1} = 0, so max(A^db_t, 0) = A^db_t):
```
A_db  = [0.5, 0.2, 0.1]
A_hat = [0.5, 0.2, 0.1]   (identity)
```

Verified. ρ outside [0, 1) raises `ValueError`.

## Toy 6 — loading cached N

```
A_hat = language_carry(torch.tensor([0.3, 0.3]), [0, 11], skill="hindi", rho=0.9)
```

No `neutral_ids` passed — function loads the cached set from `reports/scar_impl/neutral_tokens.json`. Position 1's y_prev = 11 (comma) is in the cached N → refresh. Result `[0.3, 0.3]`. ✓

## What this tells the reviewer

- **Only hindi gets the carry**; math and format are no-ops (eq. 8 "for the other skills…"). Caller just dispatches per skill.
- **Scan is sequential** (O(L) Python loop). L is rollout length (typically ≤ a few hundred), dwarfed by the per-position teacher prefills in cost, so no need to vectorise.
- **No gradient flow.** A^db is already clamped and detached per eq. 7; `language_carry` just reads scalars and takes `max(... , ρ·...)`. The result feeds eq. 9's EMA, which is also detached.
- **N built once at startup.** `neutral_tokens.json` is cached per-session via `_NEUTRAL_IDS_CACHE`; the first `language_carry` call without an explicit `neutral_ids` argument triggers the JSON load. Training loop callers should pass the preloaded set to avoid repeated I/O.
- **ρ validation.** ρ outside `[0, 1)` raises. ρ = 1 (no decay) would make the carry grow without a mechanism to re-take the decision; ρ < 0 is nonsensical.
- **t = 1 convention.** The first position's `y_{t-1}` is outside the rollout (before BOS), so we always refresh at t = 0 (index 0) regardless of what the caller passes at `y_prev_ids_per_t[0]`. This matches eq. 8's explicit "t = 1" branch.
