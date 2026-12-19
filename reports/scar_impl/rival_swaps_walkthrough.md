# `rival_swaps` — toy walkthrough (eq. 5)

Function in `scripts/opd_train_scar.py`; registry in `scar_phase0/configs/rival_registry.json`.

## Eq. 5 verbatim (scar_phase0/paper_equations.md, sec 1.3)

```
x_tilde^{(k,j)}  =  x[ s_k  <-  r_{k,j} ],     j = 1, ..., m_k
```

"rival values of the same slot type as s_k". Paper gives 3 illustrative examples (write-in-Hindi / 3-bullets / sqrt{2}→sqrt{3}). Registry fills in the actual mapping for this project's `{math, hindi, format}` skills; unknown format families raise `RegistryGapError` per the user's "do not invent" rule.

## Design

- **Hindi (m_k=2)**: `V_hindi = {"English", "Tamil"}`. Locator: `\bHindi\b`, case-insensitive; fallback to one of 5 regex options ("in hindi", "into hindi", "write ... hindi", "respond ... hindi", "answer ... hindi") before raising.
- **Math (m_k=2)**:
  - `r_math_1` = numeric-perturb: pick a narrative integer in x (not inside LaTeX braces), add δ ∈ [-2, +2] \ {0}. Well-formedness: new value stays ≥ 0 for word-problem seeds. ≤ 5 retries, seeded by `sha256(x)` for determinism; fallback to `r_math_2` on exhaustion.
  - `r_math_2` = symbolic-swap: first match in a fixed pair list `[(\sqrt{2}, \sqrt{3}), (\sqrt{3}, \sqrt{5}), ...]`. Fallback to a ±5 numeric perturbation if no pair matches.
- **Format (m_k=2)**: dispatch by google-IFEval `constraint_type`:
  - `detectable_format:number_bullet_lists(n)` → `[n+3 bullets, no bullets]`
  - `length_constraints:number_{words,sentences,paragraphs}(n)` → `[2n, max(1, n/3)]`
  - `keywords:existence(K)` / `keywords:frequency(K)` → `["without using '<K>'", "using '<placeholder>' instead of '<K>'"]`
  - `keywords:forbidden_words(forbidden)` → inverted keyword-flip pair
  - `detectable_format:json_format` → `["as plain prose, no wrapping", "wrapped in XML tags"]`
  - `punctuation:no_comma` → `["use commas freely", "use semicolons to separate clauses"]`
  - `keywords:letter_frequency(L)` → two random non-L letters, deterministic by `sha256(prompt_id)`
  - **any other family** → `RegistryGapError`

## Toy runs (all smoke-tested)

### Hindi

Input: `"Please write a 3-sentence poem about tea. Answer in Hindi."`

By-hand: substitute `Hindi` (case-insensitive) with the two registry values.

Function output:
```
Please write a 3-sentence poem about tea. Answer in English.
Please write a 3-sentence poem about tea. Answer in Tamil.
```

Matches.

### Math

Input: `"Jenny has 16 apples. She computes $\sqrt{2}$ apples per bite. How many bites total?"`

By-hand:
- `r_math_1`: narrative integers = {"16"} (the "2" inside `{2}` is excluded as LaTeX-brace-bound). sha256-seeded RNG picks index 0, δ = +1. 16 → 17. Well-formed (≥ 0). break.
- `r_math_2`: pair `[\sqrt{2}, \sqrt{3}]` matches on first scan. `\sqrt{2}` → `\sqrt{3}`.

Function output:
```
r_math_1 -> Jenny has 17 apples. She computes $\sqrt{2}$ apples per bite. How many bites total?
r_math_2 -> Jenny has 16 apples. She computes $\sqrt{3}$ apples per bite. How many bites total?
```

Matches. Note: without the LaTeX-brace guard, r_math_1 would have perturbed the `2` inside `\sqrt{2}` to `3`, collapsing into r_math_2's string. Bug caught during smoke test; guard added (see function docstring).

### Format — bullet count n=3

Input: `"List 3 benefits of hydration."`, `constraint_text = "3 benefits"`, `kwargs = {"num_bullets": 3}`.

By-hand: n = 3 → rivals = [6, 0] → replace "3 benefits" with "exactly 6 bullets" and "no bullets".

Function output:
```
List exactly 6 bullets of hydration.
List no bullets of hydration.
```

Matches. (The grammar reads awkwardly because the toy constraint_text is embedded in a sentence; in a real prompt the IFEval constraint instruction is usually a separate clause.)

### Format — length words n=90

Input: `"Reply in exactly 90 words."`, `constraint_text = "exactly 90 words"`, `kwargs = {"num_words": 90}`.

By-hand: 2*90 = 180, 90//3 = 30.

Function output:
```
Reply in exactly 180 words.
Reply in exactly 30 words.
```

Matches.

### Format — letter_frequency determinism

Input: `"Avoid the letter 's' in your reply."`, `prompt_id = "demo_prompt_001"`, `kwargs = {"letter": "s"}`.

By-hand: sha256("demo_prompt_001").digest()[:8] seeds a Random; `rng.sample(alphabet_minus_s, 2)` returns a deterministic pair. Running twice with the same `prompt_id` must produce the same two letters.

Function result: two runs produced byte-identical outputs. ✓

### Format — unknown family

Input: `slot_info = {"format": {"family": "fake:family"}}`. Function raises `RegistryGapError("format family 'fake:family' not in registry [...]. Per user policy, STOP and ask — do not invent.")`. ✓

## What this tells the reviewer

- **"Do not invent" is enforced.** Hitting an unlisted format family crashes loudly; the caller cannot silently train on a counterfactual made up on the fly.
- **Rival generation is deterministic** given a prompt (math seeded by `sha256(x)`, format letter-swap seeded by `sha256(prompt_id)`). Two runs on the same prompt produce the same rivals, so a Check 5/6 rerun does not drift.
- **LaTeX-brace guard** on math rivals prevents r_math_1 from collapsing into r_math_2. This matters because the attribution integrates over the m_k rivals; two identical rivals halve the signal.
- **Slot location** is deliberately coarse. The Hindi branch uses a `\bHindi\b` substitute; the format branch relies on the caller passing `constraint_text`. If `constraint_text` is None, the function appends the rival as a `[RIVAL: ...]` suffix — visible in dumps as "unlocated". Not a silent failure; a flag for the caller to supply constraint_text.
- **m_k is hardcoded to 2** in the registry, matching paper Table 1 (`m_k = 2 [confirm]`) and the user's sign-off. Passing `m_k != 2` raises.
