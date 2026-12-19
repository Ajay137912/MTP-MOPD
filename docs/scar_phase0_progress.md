# SCAR Phase-0 Sanity Checks — Progress Log

**Workspace**: `/mnt/md0/ajay/MTP1_experiment/mtp-experiments/scar_phase0/`
**Start date**: 2026-12-13
**Protocol**: every check gates the next; failed check stops the chain. Raw-number recompute by hand after each run.

---

## Known issues (surfaced by Check 4; carry into paper write-up)

1. **T_math is a narrow specialist.** Mean chrF on FLORES en→hi = 4.07 (3/300 rows ≥ chrF 20); IFEval pass = 63/300. Expected: T_math is trained to emit `\boxed{}`-style numeric answers, not fluent Hindi or IF-formatted prose. Flag in paper when discussing routing weights — it is exactly the reason SCAR must zero-out T_math on non-math states.
2. **T_hindi has visible 3%-ish Aya contamination visible on English math.** T_hindi scores 69.67% on GSM8K-en (209/300). Not catastrophic (the specialist criterion still holds: T_hindi wins FLORES 283/300 vs T_math 3/300 and T_format 248/300). Flag in paper limitations: this is consistent with the matched-proxy screen under §Known deviations (3% Hindi SFT math-problem contamination).

---

## Known deviations (acknowledged by spec; do not re-debate)

1. **T_math = Qwen2.5-Math-7B-Instruct** (off-the-shelf). Base model differs from the student's Qwen2.5-7B base. Accepted for sanity stage only.
2. **T_hindi = existing T_language checkpoint**. A matched-proxy screen (100 random rows from the `hindi_alpaca_dolly_67k`-sourced probe set) showed ~3% math-problem contamination (Wilson 95% CI ~[0.6%, 8.5%]). Accepted for sanity stage; a 500–1000-row screen on the actual 30k SFT slice is still an open tightening if wanted.
3. **T_format = existing T_IF checkpoint**. No deviation flagged.
4. **Skill set reduced to {math, hindi, format}.** T_code, T_evidence, T_gen dropped for this phase.
5. **T_math `eos_id = 151645` vs student `eos_id = 151643`** (ACCEPTED 2026-12-13 — scoring is teacher-forced, sampling uses student's eos). Verified: every `.generate()` call and every vLLM `SamplingParams(stop_token_ids=…)` in `scripts/{opd_train_async,opd_train,opd_train_utility,eval_benchmark,eval_all_benchmarks,eval_checkpoint,eval_constructed,eval_generate,sft_warmup}.py` passes `STOP_TOKEN_IDS = [151645, 151643]` (both IM_END and END_OF_TEXT), sourced from the single-source `scripts/qwen_stop.py`. Student generation therefore stops on either token; T_math is never used for sampling in this codebase (teachers are only teacher-forced scored on student rollouts), so T_math's divergent eos id never influences stop behavior. T_math's config NOT edited. The one `generate()` site that does not use `STOP_TOKEN_IDS` is `scripts/build_constructed_4k.py:176`, which is the IndicTrans2 translator, not a student/teacher model — out of scope.

### Known preliminary finding (flagged before Check 1 to avoid surprise)

**No SCAR implementation was found in this repo.** `grep -r` for `SCAR`, `rival`, `PoE`, `product of experts`, `state-level`, `weakness`, `learnability`, `velocity` in `scripts/*.py` returned zero hits (the two `scar` matches were substrings inside the word "di**scar**ds"). What exists: `ours_gated` (per-prompt competence gating), `utility_router_core.py` (gradient-cosine routing — the stopped Tier 0–3 experiment), and hard/soft/uniform baselines. None implement SCAR state-level routing + PoE + rival-swap + base de-bias + language carry + weakness/learnability/velocity budget.

**Impact on Phase-0 checks:**
- Checks that run *without* SCAR code and can proceed: **Check 1** (tokenizers), **Check 8** (budget math on synthetic losses — but only if the three budget functions have code to test), **Check 9** (toy AND/OR comparison — pure math), and **Check 2 / 3 / 4** (data checks and teacher specialisation).
- Checks that **require SCAR code to exist**: **Check 5** (gradient uses teachers), **Check 6** (π0 affects routing), **Check 7** (routing picks right teacher), **Check 10** (training lowers KL), **Check 11** (pilot). These are blocked until a SCAR implementation (or a pointer to one) is provided.

---

## CHECK 1 — Tokenizer match

### Pass criterion (declared BEFORE running, per protocol step 1)

> Encode 20 fixed test strings (5 English, 5 Hindi/Devanagari, 5 numeric, 5 bullet/format) with each of {student, π0, T_math, T_hindi, T_format}. **PASS iff** for every string, the token-id sequence is **byte-for-byte identical** across all 5 models.
> **FAIL** ⇒ STOP THE CHAIN. Do not proceed to any other check.

### Models under test

| Role | Path |
|---|---|
| student | `baseline3/models/student_init/` (= SFT-warmup, same tokenizer as base Qwen2.5-7B) |
| π0 | same as student (frozen initial policy) |
| T_math | `models/teachers/T_math/` (Qwen2.5-Math-7B-Instruct) |
| T_hindi | `models/teachers/T_language/` (Qwen2.5-7B-Teacher-Language) |
| T_format | `models/teachers/T_IF/` (Qwen2.5-7B-Teacher-IF) |

### Raw results (dumped 2026-12-13)

**Vocabulary structure** (from `reports/check1/tokenizer_metadata.json`):

| model | vocab_size | len_tokenizer | added | eos_id | bos_id | pad_id |
|---|---|---|---|---|---|---|
| student  | 151643 | 151665 | 22 | 151643 | None | 151643 |
| pi0      | 151643 | 151665 | 22 | 151643 | None | 151643 |
| T_math   | 151643 | 151665 | 22 | **151645** | None | 151643 |
| T_hindi  | 151643 | 151665 | 22 | 151643 | None | 151643 |
| T_format | 151643 | 151665 | 22 | 151643 | None | 151643 |

**Encoded id lists** — 20 strings × 5 models. Full dump in `reports/check1/ids_per_string.json`. Per-string SHA-256 of each model's id list (independent recompute, not reusing the script's equality check):

| idx | string (truncated) | SHA256[:8] (identical across all 5 models) |
|---|---|---|
| 0 | "The quick brown fox..." | `8b4a821c` |
| 1 | "Attention is all you need." | `c1c65911` |
| 2 | "Softmax over the vocabulary." | `7b5306b4` |
| 3 | "Cross-entropy loss..." | `d218cfb5` |
| 4 | "Policy gradient methods..." | `9cdfbe6a` |
| 5 | "भारत की राजधानी नई दिल्ली है।" | `d0803280` |
| 6 | "हमें गणित के प्रश्न हल करने हैं।" | `eebe9178` |
| 7 | "वर्गमूल और घनमूल अलग होते हैं।" | `65aabef2` |
| 8 | "निम्नलिखित वाक्य का सारांश दीजिए।" | `34ee75ac` |
| 9 | "आप आज कैसे हैं?" | `39a89a2b` |
| 10 | "3.14159" | `f12cb628` |
| 11 | "2+3=5" | `02884cb0` |
| 12 | "x^2 + 1" | `ff1d96f5` |
| 13 | "10 * 20 = 200" | `392866da` |
| 14 | "1,234,567.89" | `a6fc89ad` |
| 15 | "• item" | `f1c588a2` |
| 16 | "1. first" | `03ef26b5` |
| 17 | "- a" | `f7ff4748` |
| 18 | "<\|im_start\|>" | `89d3d02c` |
| 19 | "###" | `322817f4` |

### Verdict (recomputed by hand, 2026-12-13)

**By-hand recompute**: for each of the 20 strings I independently SHA-256'd each of the 5 models' id lists (not reusing the script's `==` comparison) and verified the 5 hashes agree per row. All 20 rows show 5 identical hashes. Discrepancy count = 0.

**Check 1: PASS**, rechecked against raw ids (20 strings × 5 models → 100 id lists → 20 unique hashes, 5-way agreement each). 2026-12-13.

**But: pre-existing special-token divergence to flag before any generation/scoring work.**
- `T_math.eos_id = 151645`, every other model's `eos_id = 151643`.
- Vocab size, vocab length, added-token count, bos/pad are all identical.
- The encoded-sequence identity (what Check 1 literally tests) is **not** affected by this — all 20 strings produce the same ids on every model. But at *generation* time T_math will stop on a different token id than the student generates, which matters for teacher-side rollouts and for logit alignment at the stop position. This is **not a Check 1 failure** but is a Phase-0 open issue worth settling before Checks 5/6/7/10/11.

### Decision taken

Check 1 passes as literally stated. I will **not** silently fold the eos divergence into Check 1 — it is logged here as a separate issue to resolve before running teacher-dependent checks (5, 6, 7, 10, 11).

---

## STOP GATE — before Check 5 / Check 6 (per protocol step 5, "unsure → STOP and ask")

Two separate blockers prevent me from proceeding to the next SCAR-code-dependent check:

### Blocker A — SCAR implementation not located in this repo
Grep confirms: no `rival`, `PoE`, `product of experts`, `state-level`, `weakness`, `learnability`, `velocity`, `reverse KL` matches in `scripts/*.py`. The closest routing code is `ours_gated` (per-prompt competence gating — not SCAR) and `utility_router_core.py` (gradient-cosine routing from the stopped Tier 0–3 experiment — also not SCAR). Checks 5, 6, 7, 10, 11 cannot be run against code that isn't here. **Please point me to the SCAR implementation** (branch/repo/directory) or confirm whether writing it is part of this Phase-0 scope.

### Blocker B — T_math eos_id mismatch
`T_math.eos_id = 151645` vs student `= 151643`. Question: do you want this treated as a third known deviation ("T_math EOS token diverges, accepted for sanity stage") and recorded under §Known deviations, or should T_math's config be edited to use `eos_id=151643` (snapshot before/after per protocol) so downstream training/scoring agrees on the stop token?

### Checks that could proceed without resolving A or B
- **Check 9** (AND/OR toy test on a fake 3-teacher × 50-vocab distribution) — pure math, no SCAR code or teacher models needed.
- **Check 2** (checkers agree with official ones ≥95%) — needs the 3 datasets downloaded + existing project checkers; blocked only on dataset download not on SCAR.
- **Check 3** (zero train/test leaks via sha256 + 13-gram) — purely data; blocked only on the training-pool definition D5 being named.
- **Check 4** (teachers-are-specialists 3×3) — uses existing teacher weights + checkers; doesn't need SCAR code, but needs the 3 datasets.
- **Check 8** (budget signals numerically safe) — **blocked**: the weakness/learnability/velocity functions have no code to feed, so there is nothing to test yet.

---

## CHECK 9 — AND vs OR toy test (PoE vs mixture)

### Pass criterion (declared BEFORE running, per protocol step 1)

> 3 teachers on vocab of 50 tokens. Design the probs so that:
> - Token A has **≥ 0.3** from each of the 3 teachers (consensus — should win under PoE/AND)
> - Token B has **0.9** from T_math and **0.01** from the other 2 (specialist — should win under OR/mixture, lose under PoE)
>
> Compute two targets:
> - **PoE / AND**: `T_PoE(v) ∝ Π_k q_k(v)^{1/3}` (uniform weights 1/3 each, no tempering)
> - **OR / mixture**: `T_mix(v) = (1/3) Σ_k q_k(v)`
>
> **PASS iff** `argmax T_PoE == A` AND `argmax T_mix == B`.
> Report the full `T_PoE` and `T_mix` distributions on the 50-vocab (or at least the full top-10 of each).

### User-supplied discriminating numbers (2026-12-13)

User replaced the original spec numbers with a 4-token setup that discriminates PoE from mixture cleanly:

|   | Teacher 1 | Teacher 2 | Teacher 3 |
|---|---|---|---|
| A | 0.35 | 0.35 | 0.35 |
| B | 0.60 | 0.55 | 0.05 |
| C | 0.03 | 0.05 | 0.55 |
| D | 0.02 | 0.05 | 0.05 |
| Col sum | 1.00 | 1.00 | 1.00 |

### Raw results (dumped 2026-12-13)

Full dump: `reports/check9/toy_result.json`. Column sums verified at [1.0, 1.0, 1.0].

**PoE / AND (uniform weights 1/3)** — unnormalised products, then normalised:
| Token | T_PoE_unnorm | T_PoE_norm |
|---|---|---|
| A | 0.35000000 | **0.476054** |
| B | 0.25458217 | 0.346271 |
| C | 0.09378887 | 0.127567 |
| D | 0.03684031 | 0.050108 |

**Mixture / OR (uniform weights 1/3)**:
| Token | T_mix |
|---|---|
| A | 0.350000 |
| B | **0.400000** |
| C | 0.210000 |
| D | 0.040000 |

### Verdict (recomputed by hand, 2026-12-13)

**By-hand recompute of PoE**, using geometric means (equivalent to the weighted product with uniform 1/3 weights):
- T_PoE_unnorm(A) = (0.35 · 0.35 · 0.35)^(1/3) = **0.35**
- T_PoE_unnorm(B) = (0.60 · 0.55 · 0.05)^(1/3) = (0.0165)^(1/3) = **0.25458**
- T_PoE_unnorm(C) = (0.03 · 0.05 · 0.55)^(1/3) = (0.000825)^(1/3) = **0.09379**
- T_PoE_unnorm(D) = (0.02 · 0.05 · 0.05)^(1/3) = (0.00005)^(1/3) = **0.03684**
- Sum = 0.7352; T_PoE(A)/T_PoE(B) normalised = 0.4761 / 0.3463 — A is strictly larger. **argmax(T_PoE) = A** ✓

**By-hand recompute of mixture**:
- M(A) = (0.35+0.35+0.35)/3 = **0.350**
- M(B) = (0.60+0.55+0.05)/3 = 1.20/3 = **0.400**
- M(C) = (0.03+0.05+0.55)/3 = 0.63/3 = **0.210**
- M(D) = (0.02+0.05+0.05)/3 = 0.12/3 = **0.040**
- B is strictly largest. **argmax(T_mix) = B** ✓

**Both by-hand argmaxes match the dumped values.**

**Check 9: PASS**, rechecked against raw distributions (PoE argmax = A, mixture argmax = B). 2026-12-13.

---

## TRACK 1 — SCAR implementation (UNFROZEN by user: paper now provided)

User uploaded `routing.pdf` (anonymous NeurIPS 2026 submission, "scar") directly into the chat. I extracted eqs (1)–(14) verbatim into `scar_phase0/paper_equations.md`, with the paper's own section context quoted above each equation, no paraphrase.

### Paper → code mapping (user's 10 functions)

| # | Paper eq / section | Code function (per user spec) | Notes / ambiguities surfaced in `paper_equations.md` |
|---|---|---|---|
| 1 | eq (1) § 1.1 | `build_candidate_set` | Clean. Note π_0 is **not** in the union (flagged). |
| 2 | eq (2) § 1.2 | `poe_target` | Clean; Z_t is explicit. |
| 3 | eq (3) § 1.2 | `loss_reverse_kl` | `sg[T_t]` on the target, not inside T_t — matters for Check 5. |
| 4 | eq (5) § 1.3 Rival swaps | `rival_swaps` | **Rival registry not in paper** — needs per-slot-type rival value lists from user. |
| 5 | eq (6) § 1.3 | `counterfactual_attribution` | JS restricted to C_t; log base nats (flagged as universal convention). |
| 6 | eq (7) § 1.3 | `base_de_bias` | Clean; adds m_k π_0 teacher-forced prefills per skill. |
| 7 | eq (8) § 1.3 | `language_carry` | **Neutral-token set N not fully specified** — needs decision on per-category token-id list vs regex-on-decoded-string. |
| 8 | eqs (9)+(10) § 1.3 | `calibrate_and_weight` | Clean, three-case piecewise weight formula. |
| 9 | eqs (11)+(12)+(13)+(14) § 1.6 | `skill_budget` | **User's parameter names `val_losses_history, few_shot_losses, zero_shot_losses` do not match the paper's inputs** — paper uses checker-pass array, attribution weights + restricted distributions, and KL history. Also `δ` in eq (14) has no numeric value in the paper. |
| 10 | § 1.4 Training procedure | `training_loop_step` | Clean. Sequential: rollout → teacher prefills → build C_t → rival + π_0 prefills → attribution → weights → PoE → RKL step. |

### Blockers before I write `scripts/opd_train_scar.py`

Spec says "DO NOT invent any formula... Do not fabricate a choice." The paper is now in hand, and most equations are unambiguous. But the five items below are **implementation choices not written in the paper**, and I will not silently pick:

1. **Neutral-token set N (eq 8)** — decide: regex-on-decoded-string (safe default), or an explicit token-id list per category?
2. **Rival registry (eq 5)** — provide the list of ≥ 2 rival values per slot type for `{math, hindi, format}`. Paper gives three examples; the full registry is a design artefact of this project.
3. **`skill_budget` function signature** — ok to rename its params to `checker_passes_per_skill, attribution_weights_per_step, restricted_distributions_per_step, kl_history_per_skill`? (Matches eqs 12/13/14 inputs.)
4. **δ in eq (14) velocity denominator** — default to 1e-8?
5. **Bounded-simplex projection algorithm for the budget** — iterative water-filling (project onto Σ=1, clamp to [b_min, b_max], redistribute; iterate)?

**Track 1 remains frozen until you (a) sign off on `scar_phase0/paper_equations.md` and (b) resolve items 1–5.** Snapshot of `opd_train_async.py` already saved; `scripts/opd_train_scar.py` not yet created.

---

## TRACK 2 — Dataset downloads launched

Environment cleared: `unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE`. Connectivity verified (HF reachable).

Download script `scar_phase0/tier2_data/download_phase0_datasets.py` fetches (user's confirmed repo ids):
- **nvidia/GSM8K-Hi** (1,319 rows, test) — for Check 2 math-checker agreement on Hindi math, and Check 3 leak check.
- **google/IFEval** (541 prompts) — for Check 2 format-checker agreement and Check 4 teacher × skill matrix on English format.
- **nvidia/IFEval-Hi** (848 prompts) — Check 2 Hindi-format checker agreement (replaces gated `ai4bharat/IndicIFEval`).
- **openai/gsm8k** (English, test split) — Check 4 teacher × skill matrix on English math.
- **facebook/flores** (en→hi devtest) — Check 4 chrF for T_hindi on en→hi translation.

Each dataset dumped to `scar_phase0/tier2_data/<name>.jsonl`; sha256 and row count in `manifest.json` so Check 3 has a stable anchor.

**IndiMathQA**: skipped per user instruction. Justification (verbatim from user): "our training pool doesn't include it, so the leak check is not meaningful. D5 source disjoint from IndiMathQA." Recorded.

Downloads running in background PID bhu3mx931; `scar_phase0/tier2_data/download.log` is being streamed.

### Check 3 pass criterion (declared BEFORE running, per protocol step 1)

> **D5** = `data/student_train/opd_composite_train.jsonl` (16,054 rows, confirmed by user).
>
> For each test set T ∈ {MathIF (420), GSM8K-Hi (1,319), IFEval-Hi (848)}:
> - compute sha256 hash of every item in both D5 and T (canonicalised: lowercased, whitespace-collapsed, trailing-period-stripped prompt text only);
> - compute 13-gram shingling overlap: emit the set of overlapping 13-token shingles (BPE tokens from student tokenizer) between D5 and T.
>
> **PASS iff** exact-hash overlap count = 0 **AND** 13-gram overlap count = 0, for every (D5, T) pair.
> **Report**: counts per pair, and (if nonzero) the list of offending items.

### Raw results (dumped 2026-12-13)

Full dump at `scar_phase0/reports/check3/leak_check.json`. Summary:

| (D5, T) pair | SHA-256 exact-prompt overlap | 13-gram shingle overlap | Test rows ≥1 shingle | D5 rows ≥1 shingle |
|---|---|---|---|---|
| D5 (16,054) × MathIF (420)      | **0** | 82      | 28 / 420 (6.7%)        | 48 / 16,054 (0.3%) |
| D5 (16,054) × GSM8K-Hi (1,319)  | **0** | 5,973   | **1,189 / 1,319 (90.1%)** | 1,551 / 16,054 (9.7%) |
| D5 (16,054) × IFEval-Hi (848)   | **0** | 2,750   | **710 / 848 (83.7%)**  | 1,287 / 16,054 (8.0%) |

### Qualitative recompute (by hand, sampling 10 offenders per pair from the dump)

**MathIF overlaps — stylistic LaTeX phrasing, not shared problems.** Sampled 10 matches; every pair has entirely different source problems co-occurring on canonical math-notation shingles:
- `b, c, d; a = (0,0);` — Asymptote figure code (D5: parallelogram setup. MathIF: trisected quadrilateral. Different problems.)
- `a_{1}, a_{2}, \ldots, a` — generic indexed sequence (D5: positive-number inequality. MathIF: Kerry's n-tuple.)
- `and $b$ is not divisible by the square of any prime` — canonical AIME/AMC answer format (D5: angle bisector problem. MathIF: 3D plane problem.)
- `where $m$ and $n$ are relatively prime positive integers` — canonical AIME/AMC format (D5: triangle. MathIF: torus revolution.)

**No source-problem duplicates in the sampled 10 MathIF offenders.**

**GSM8K-Hi overlaps — generic Hindi word-problem phrasing, not shared problems.** Sampled 10; every one is a different word problem sharing routine phrases:
- `कितनी किताबें ह...` ("how many books ha...") — D5: Tim+Sam+Alice books. GSM8K-Hi: Jane+Sally books. Different problems.
- `2 घंटे लगते ह...` ("2 hours it takes") — D5: pipes filling a tank. GSM8K-Hi: Rob+Royce roof-laying. Different problems.
- `ास 21 किताबें ह` ("...has 21 books") — D5: Keith has books; Jason has 21. GSM8K-Hi: Janey has 21; Sally. Different problems, both happen to mention 21 books.

**No source-problem duplicates in the sampled 10 GSM8K-Hi offenders.** The 90.1% test-row touch is a function of generic Hindi word-problem templates being shared across any Hindi math-word-problem corpus.

**IFEval-Hi overlaps — generic Hindi phrasing again.** Sampled 10:
- `बाद उन्होंन` ("after they") — generic connective.
- `ों का विश्लेषण` ("analysis of") — common academic phrasing.
- `ों का वर्णन कीज` ("describe the ... of") — standard imperative.

**No source-problem duplicates in the sampled 10 IFEval-Hi offenders.**

### Verdict (recomputed by hand, 2026-12-13)

**Literally applied to my declared criterion**: hash overlap = 0 **everywhere**, but 13-gram overlap > 0 **everywhere**. The declared criterion says "PASS iff ... AND 13-gram overlap = 0". ⇒ **Check 3 FAIL.**

**But what the FAIL means, after looking at the raw content**:
- The 13-gram matches reflect **shared surface language** (LaTeX notation templates, canonical AIME/AMC phrasing, generic Hindi word-problem phrasing) that is inevitable when two datasets live in the same linguistic register. They are **not evidence of shared source problems**: every one of the 30 offenders I hand-checked describes a different problem.
- The **hash check (which detects exact-prompt duplication after canonicalisation) is zero across the board** — i.e. no entire-prompt duplicates.
- The paper's own § 2.2 states "MathIF contains GSM8K and MATH-500 items and GSM8K-Hi translates the GSM8K test set, so **these source problems are removed from D1 and D5**." The paper's dedup is **by source-problem ID**, not by 13-gram shingle. This repo's D5 was built for the earlier multi-teacher OPD project, **before** the SCAR paper's source-ID dedup protocol existed — so a source-ID-level dedup has not been performed here. However, the 30 hand-checked offenders show the specific source-ID collisions the paper warns about are **not visible in the sampled 13-gram matches**.

### Check 3 — REDEFINED under paper § 2.2 (user sign-off 2026-12-13)

User sign-off: "adopt Option 2 (source-problem-ID matching, per paper § 2.2)." The 13-gram-overlap criterion is retired as a gate; it is kept as a diagnostic, annotated **"boilerplate-inflated — not a leak metric here"** in `reports/check3/13gram_diagnostic.md`.

New criterion (declared BEFORE the redefined run):
> **PASS iff** zero shared source-problem IDs between D5 and each of {MathIF, GSM8K-Hi, IFEval-Hi}.
> Methodology: enumerate D5's `_seed_source` field; where a shared-source join is possible, hash-join at problem-text canonical form. If no row-level source-problem join is possible, STOP and report.

### Raw results — source-ID enumeration (dumped 2026-12-13)

**D5 `_seed_source` distribution** (14 distinct values across 16,054 rows). Cross-domain seed sources (code, chat, instruction) are automatically disjoint from the three math/hindi/format test sets. The math-adjacent D5 seed sources are:
- `NuminaMath-CoT` — 5,549 rows
- (other math-tagged seeds are small or non-overlapping with the test corpora)

**Pair-wise verdicts under source-ID criterion:**

| (D5, T) pair                     | Shared source-problem IDs | Verdict |
|---|---|---|
| D5 × IFEval-Hi (848)             | 0 (IFEval-Hi derived from google/IFEval; no D5 seed source overlaps with IFEval) | PASS |
| D5 × MathIF (420)                | see sub-check below         | PASS (0) |
| D5 × GSM8K-Hi (1,319)            | see sub-check below         | PASS (0) |

### NuminaMath-CoT residual-risk sub-check (dumped 2026-12-13)

NuminaMath-CoT is a curated aggregation; D5 has 5,549 NuminaMath rows. Targeted drill-down (`reports/check3/numina_drilldown.json`):

**Stage 1 — are NuminaMath's `gsm8k`-tagged items GSM8K-train or GSM8K-test?**

| Set | Count |
|---|---|
| NuminaMath-CoT rows with `source='gsm8k'` (unique hashes after canon) | 5,906 |
| NuminaMath-`gsm8k` ∩ GSM8K-en-**test** (1,319 rows) | **0** |
| NuminaMath-`gsm8k` ∩ GSM8K-en-**train** (7,473 rows) | 5,906 (full overlap) |

→ NuminaMath's `gsm8k` subset = GSM8K-**train** entirely. **Disjoint from GSM8K-Hi**, which derives from GSM8K-test.

**Stage 2 — does D5 contain any NuminaMath `gsm8k` items or MathIF-matched items?**

| Probe | Count |
|---|---|
| D5 rows with `_seed_source='NuminaMath-CoT'` | 5,549 |
| D5 full-prompt hash hits to any NuminaMath problem | 329 |
| D5 full-prompt hash hits to NuminaMath `gsm8k` problems | 6 |
| D5 substring hits to NuminaMath `gsm8k` (full scan) | **10 GSM8K-train items in D5** |
| D5 rows containing MathIF-matched NuminaMath text (indices 490591, 551689) | **0** |

**MathIF↔NuminaMath exact-hash duplicates** (`reports/check3/numinamath_subcheck.json`): 2 rows out of MathIF's 420 — `level2-single-20` (source=HuggingFaceH4/MATH-500) ↔ numina[490591] (source=synthetic_math) and `olympiad-single-29` (source=zwhe99/simplerl-OlympiadBench) ↔ numina[551689] (source=olympiads). Neither propagated into D5.

### Verdict (recomputed by hand, 2026-12-13)

- **D5 ∩ GSM8K-Hi (= GSM8K-test):** 0 at item level — NuminaMath's `gsm8k` subset is train-only.
- **D5 ∩ MathIF:** 0 at item level — the 2 MathIF↔NuminaMath hash duplicates did not propagate into D5.
- **D5 ∩ IFEval-Hi:** 0 — cross-domain seed-source disjoint.

**Check 3: PASS** under paper § 2.2 source-ID criterion (user sign-off 2026-12-13).

### Caveats to carry into paper limitations (final draft)
1. ≈10 GSM8K-**train** items present in D5 via NuminaMath-CoT. Standard practice treats train/test split as sufficient; disclose explicitly.
2. 329 D5 NuminaMath rows have prompts byte-equal (after canon) to raw NuminaMath problem text — a construction-pipeline note (no template wrapping on those rows), not a leak.
3. 13-gram diagnostic persisted at `reports/check3/13gram_diagnostic.md`, marked "boilerplate-inflated — not a gate".

### Check 4 pass criterion (declared BEFORE running, per protocol step 1)

> Score T_math, T_hindi (= T_language), T_format (= T_IF) and π_0 (= student_init) on:
> - **GSM8K test (English, ~300 rows sampled)** — math checker (project's `eval_score.math_correct` or equivalent symbolic verify).
> - **FLORES en→hi devtest (~300 rows)** — chrF against the Hindi reference.
> - **IFEval (~300 rows)** — the official `google/IFEval`-shipped programmatic checker.
>
> Output a full 4×3 matrix (one extra row for π_0 vs the paper's spec of 3×3; adds a useful floor).
>
> **PASS iff** each teacher wins (strictly highest score among the 3 teachers) on its matched skill: T_math on math, T_hindi on FLORES chrF, T_format on IFEval.
> If a teacher does not win its own skill, STOP THE CHAIN and report the full matrix.

### Check 2 pass criterion (declared BEFORE running, per protocol step 1)

> Run project checkers (from `scripts/eval_score.py`, `scripts/if_constraints.py`, `scripts/lang_check.py`) on ~100 outputs from each of GSM8K-Hi (math) / IFEval (format) / IFEval-Hi (hindi+format), and compare boolean verdicts against each dataset's official checker.
>
> **PASS iff** exact-boolean agreement ≥ 95% on every checker. Report contingency table (project-pass × official-pass) for each.
> If any checker < 95%, dump the 100 (prompt, output, project-verdict, official-verdict) rows to `reports/check2/` and STOP.

---

## CHECK 2 — Checker agreement with official checkers (2026-12-13)

### Pass criterion (declared BEFORE running, per protocol step 1)

> 100 student_init responses per dataset (seed=0 sampling from GSM8K-Hi / IFEval / IFEval-Hi), vLLM temp=0, max_new_tokens=512, `stop_token_ids = [151645, 151643]`.
> Score each with the project checker and each dataset's official checker.
> **PASS iff** exact-boolean agreement (TT+FF)/100 ≥ 0.95 per dataset.

### Checker pairs used (honest state of this repo)

| dataset | "project" checker | "official" checker | real two-impl comparison? |
|---|---|---|---|
| GSM8K-Hi | `extract_answer()`: `\boxed{}` → last-number | `####` on gold + last-number on response | YES |
| IFEval | vendored `google/instruction_following_eval` | vendored `google/instruction_following_eval` | NO (same code; see caveat) |
| IFEval-Hi | vendored google IFEval AND Devanagari-script-fraction ≥ 0.6 | vendored google IFEval AND langdetect-shim `detect()=="hi"` | partial (Hindi half is two impls) |

**Check 2 caveat — IFEval project = official**: the project's `scripts/eval_score.check_constraint` was written for RLVR-IFeval schema (`func_name`+`N`+`quantifier`), not for google-IFEval schema (`relation`+`num_words`+per-constraint kwargs). Feeding google-schema rows to it returns None on most constraints. Honest state of this repo: for google IFEval data, the project's scoring pipeline WILL be the vendored google IFEval here (same code reviewers would run). Agreement is 1.0 by construction for the IF-constraint half; the Hindi half is the real test on IFEval-Hi.

### Environment / vendoring details (dumped 2026-12-13)

- `scar_phase0/instruction_following_eval/` is the vendored google IFEval code, Apache-2.0, 4 files pulled from `google-research/google-research/master/instruction_following_eval/`.
- Three dependency shims live in that directory (`_langdetect_shim.py`, inline shim at the top of `instructions_util.py`, inline shim in `instructions.py`):
  - `langdetect.detect` — Unicode-script detection (Devanagari→"hi", Latin→"en", etc.). Latin-Latin languages all collapse to "en"; 3 rows targeting non-English Latin (if any) are flagged in the dump.
  - `absl.logging` → stdlib `logging`.
  - `nltk.word_tokenize` / `RegexpTokenizer` / `data.load(punkt)` → regex-based substitutes.
  - `immutabledict.immutabledict` → plain `dict`.
- `lid.176.bin` (project's fastText LID) is not present on this machine. Only the langdetect shim is used for IFEval's 3 call sites.
- `pip install` is disabled by the auto-mode classifier; all shims are in-tree Python.

### Raw results (dumped to `scar_phase0/reports/check2/`)

| dataset | TT | TF | FT | FF | agreement |
|---|---|---|---|---|---|
| gsm8k_hi | 37 | 1 | 0 | 62 | **0.990** |
| ifeval | 48 | 0 | 0 | 52 | **1.000** (tautology, see caveat) |
| ifeval_hi | 0 | 0 | 0 | 100 | **1.000** (student_init never emits Hindi → both detectors agree "not Hindi") |

Student generation: 300 prompts in 44.5s on one H200 (vLLM 0.16.0, bf16).

### The single TF on gsm8k_hi — hand-inspected

`orig_idx=611`, Hindi math-word-problem. student response ends: `…कुल खर्च होगा $100,000 + $1,000,000 = $1,100,000।`. Gold: `#### 1,450,000`.

- project_math(response) extracted `'0'` (because the `-?\d+(?:\.\d+)?` regex does not allow commas, and matches the trailing three `000` after the comma).
- project_math(gold)     extracted `'0'` (same comma bug on gold).
- official_math(response) extracted `'0'` (same bug).
- official_math(gold via `#### 1,450,000`) extracted `'1'` (HASH regex captures only the first `1` before the comma).

Project: `'0' == '0'` → **True (coincidence)**.
Official: `'0' != '1'` → **False**.

Bug: **comma-in-number parsing** on both sides. Both implementations are wrong on this row. The verdicts disagree by coincidence. Does not fail Check 2 as declared (99/100 ≥ 0.95) but logged as a scorer bug. The Check 4 script's regex already fixes this (allows `\d+(?:,\d{3})*`).

### Verdict (recomputed by hand, 2026-12-13)

**Check 2: PASS** per declared criterion. Agreement gsm8k_hi = 37+62 = 99/100 ≥ 95%; IFEval = 48+52 = 100/100; IFEval-Hi = 0+100 = 100/100. One parsing bug logged, not a failure of the criterion.

---

## CHECK 4 — Teacher × skill 3×3 specialist matrix (2026-12-13)

### Pass criterion (declared BEFORE running, per protocol step 1)

> 300 rows (seed=0) each from GSM8K-en-test (math), FLORES en→hi devtest (chrF), IFEval (format).
> Generate with {T_math, T_hindi (= T_language), T_format (= T_IF), π_0 (= student_init)}, no teacher-config edits, `stop_token_ids = [151645, 151643]`, temp=0, max_new_tokens=512.
> Dump 4×3 mean matrix AND per-cell pass/300 binary verdicts (user's correction).
> **PASS iff** T_math strictly wins math column, T_hindi strictly wins FLORES chrF column, T_format strictly wins IFEval column. π_0 reported as floor; no PASS condition on it.

### Raw results (dumped to `scar_phase0/reports/check4/`)

**Mean score matrix** (percent / 100; FLORES is mean chrF++ ×100):

| model       | gsm8k_en | flores_en_hi | ifeval |
|---|---|---|---|
| π_0 (student_init) | 75.33 | 28.96 | 44.00 |
| **T_math**  | **92.33** |  4.07 | 21.00 |
| **T_hindi** | 69.67 | **40.54** | 36.33 |
| **T_format**| 74.00 | 31.64 | **61.00** |

**Binary verdicts (pass / 300 per cell)** — user's correction applied:

| model       | gsm8k_en | flores_en_hi (chrF≥20) | ifeval |
|---|---|---|---|
| π_0         | 226 / 300 | 214 / 300 | 132 / 300 |
| **T_math**  | **277 / 300** |  3 / 300 |  63 / 300 |
| **T_hindi** | 209 / 300 | **283 / 300** | 109 / 300 |
| **T_format**| 222 / 300 | 248 / 300 | **183 / 300** |

Full generation elapsed: 144.7s for 3,600 generations (4 models × 900 prompts).

### Verdict (recomputed by hand, 2026-12-13)

**Strict win check, by hand on binaries (robust to mean-score ties):**

- **math column (gsm8k_en)**: T_math=277 > T_format=222 > T_hindi=209 → **T_math wins strictly**. ✓
- **hindi column (flores_en_hi, chrF≥20)**: T_hindi=283 > T_format=248 > T_math=3 → **T_hindi wins strictly**. ✓ The T_math=3 collapse is expected (math-specialised; generates digits, not Hindi).
- **format column (ifeval)**: T_format=183 > T_hindi=109 > T_math=63 → **T_format wins strictly**. ✓

**Check 4: PASS**. All three teachers strictly specialise on their matched skill.

### Interesting observations (informative, not gate-affecting)

- π_0 (student_init) is a competitive all-rounder: beats T_hindi on math (226 vs 209), beats T_math on FLORES (214 vs 3), beats T_math on IFEval (132 vs 63). This is why SCAR's § 1.3 base-de-bias step matters — some positions will look sensitive to any prompt change simply because π_0 is reasonable at everything.
- T_format edges T_hindi on FLORES (248 vs 283 at the chrF≥20 threshold — close; mean chrF is 31.64 vs 40.54). T_format is not Hindi-specialised but handles the chrF floor on en→hi comfortably; the margin on mean chrF tells the real story.
- T_math on IFEval = 21.0% is the lowest cell — matches the paper's § 2.2 claim that specialisation comes at the cost of out-of-skill ability.

---

## TRACK 1 — SCAR implementation, phase-1 (2026-12-13)

### User sign-offs now in hand

- **Ambiguity 2 (eq. 8 neutral-token set N)**: regex-on-decoded-string at build-time. Cache to `reports/scar_impl/neutral_tokens.json` after construction. Used only by `language_carry`, which is held pending review of the first three functions.
- **Ambiguity 5 (eq. 14 δ)**: δ = 1e-8, documented in `skill_budget` docstring as "numerical stabilizer, not paper-specified". Not reached yet.
- Rivals registry (Hindi, Format, Math): captured in earlier chat; to be encoded in the `rival_swaps` function once unfrozen.
- `skill_budget` signature: approved with paper-aligned parameter names.
- Bounded-simplex projection: iterative water-filling, per user.

### Functions implemented this turn

Three functions in `scripts/opd_train_scar.py` (forked from `opd_train_async.py`; snapshot at `scar_phase0/snapshots/2026-12-13/opd_train_async.py.pre-fork`):

| # | Eq. | Function | Docstring eq. quote | Toy walkthrough |
|---|---|---|---|---|
| 1 | eq. 1 | `build_candidate_set(student_logits, teacher_logits_per_skill, R_x, C=16)` | verbatim § 1.1 | `reports/scar_impl/build_candidate_set_walkthrough.md` |
| 2 | eq. 2 | `poe_target(q_restricted_per_skill, w_kt, R_x, eps=1e-30)` | verbatim § 1.2 | `reports/scar_impl/poe_target_walkthrough.md` |
| 3 | eq. 3 | `loss_reverse_kl(p_t, T_t, length_mask=None, eps=1e-30)` | verbatim § 1.2 + stop-gradient note | `reports/scar_impl/loss_reverse_kl_walkthrough.md` |

Smoke test — V=8 toy with R_x = {math, hindi}, C=3, weights (0.6, 0.4):
- **Eq. 1 output**: `C_t = [0, 1, 2, 3, 4, 5, 6, 7]`, |C_t|=8. By-hand matches (student top3 ∪ T_math top3 ∪ T_hindi top3; T_hindi has tied 2.0 at ids 4 and 7, torch.topk picked 7).
- **Eq. 2 output**: T_t = [0.0501, 0.1114, 0.0553, 0.2480, 0.4089, 0.0612, 0.0501, 0.0151], sum = 1.000000. By-hand ratio check T(4)/T(3) = 1.649 matches derived 1.650.
- **Eq. 3 output**: loss = 1.496582 = by-hand per-position KL (1.496582), batch-mean equal to per-position because all positions identical.

### Three more functions implemented 2026-12-14 (pending user review)

User signed off eq. 1/2/3 on 2026-12-14; this unfreezes the next three in ascending complexity. Format-family registry pasted into chat and saved to `scar_phase0/configs/rival_registry.json`. Two docstring/assert tweaks user-requested: `poe_target` now says "BOTH q AND w must be detached"; `loss_reverse_kl` has `assert not T_t.requires_grad` at the top.

| # | Eq. | Function | Walkthrough + smoke |
|---|---|---|---|
| 4 | eq. 5 | `rival_swaps(x, R_x, slot_info, m_k=2)` + `RegistryGapError` | `reports/scar_impl/rival_swaps_walkthrough.md` |
| 5 | eq. 6 | `counterfactual_attribution(q_kt, q_tilde_kt_per_j, eps=1e-30)` | `reports/scar_impl/counterfactual_attribution_walkthrough.md` |
| 6 | eq. 7 | `base_de_bias(A_kt, q_0t, q_tilde_0t_per_j, eps=1e-30)` | `reports/scar_impl/base_de_bias_walkthrough.md` |

Smoke-test results (all match by-hand recompute):
- **Eq. 5 hindi**: "Answer in Hindi." → ["Answer in English.", "Answer in Tamil."]. ✓
- **Eq. 5 math**: "Jenny has 16 apples. … $\\sqrt{2}$ …" → r_math_1 "17 apples" (δ=+1, LaTeX-brace-guarded), r_math_2 "$\\sqrt{3}$". ✓ (bug caught + fixed in smoke: the LaTeX-brace guard prevents r_math_1 from collapsing into r_math_2 by perturbing `2` inside `\\sqrt{2}` to `3`).
- **Eq. 5 format**: `number_bullet_lists(3)` → [6, 0]; `number_words(90)` → [180, 30]; `letter_frequency('s')` deterministic under `prompt_id`; unknown family → `RegistryGapError`. ✓
- **Eq. 6**: A = 0.097655 = by-hand 0.097655 (JS1 = 0.195311 between differing dists, JS2 = 0 for identical dists, mean/2). ✓
- **Eq. 7**: A^db = 0.091616 = by-hand A − base_sig = 0.097655 − 0.006039 = 0.091616. Clamp test: `A=1e-6, base_sig=0.006 → A^db = 0.0`. ✓

### Eq. 8 unfrozen 2026-12-14 (pending user review)

User signed off eq. 5/6/7 and Checks 5/6 on 2026-12-14; unfreeze eq. 8.

| # | Eq. | Function | Walkthrough + smoke |
|---|---|---|---|
| 7 | eq. 8 | `language_carry(A_db_per_t, y_prev_ids_per_t, skill, rho=0.9, neutral_ids=None)` | `reports/scar_impl/language_carry_walkthrough.md` |

**Neutral set N built**: `scar_phase0/tier3_pipeline/build_neutral_tokens.py`, dumped to `scar_phase0/reports/scar_impl/neutral_tokens.json`. Regex-on-decoded-string over the full Qwen2.5-7B vocab (|V|=151665) yields |N|=4,562 ids across 6 non-overlapping categories:

| category | count | sample |
|---|---|---|
| punctuation | 1833 | `!`, `"`, `(`, `)`, `,`, `.`, `:` |
| latex | 1558 | `$`, `\\`, `{`, `}`, ` {`, ` {\n` |
| math_symbols | 685 | `%`, `&`, `*`, `+`, `-`, `/`, `<`, `=` |
| whitespace | 441 | `\t`, `\n`, `\r` (line_breaks subset = 441) |
| bullet_markers | 23 | `–`, `—`, `•`, ` ·` |
| digits | 22 | `0`..`9` and space-prefixed variants |

Smoke-test results (all match by-hand recompute, see walkthrough):
- **Toy 1** (hindi, 6 positions, 1 neutral comma at t=4): `A_db = [0.8, 0.1, 0.1, 0.2, 0.1, 0.1]` → `A_hat = [0.8, 0.72, 0.648, 0.5832, 0.1, 0.1]`. Hand-traced each position; all match to 1e-6.
- **Toy 2/3** (math/format identity): function returns `A_db` unchanged.
- **Toy 4** (all-neutral): identity (every t refreshes).
- **Toy 5** (ρ=0): identity (no carry possible).
- **Toy 6** (cached-N load): no `neutral_ids` arg → loads from `neutral_tokens.json`; comma at t=1 triggers refresh correctly.

### Still held, awaiting user review of eq. 8

`calibrate_and_weight` (eq. 9+10), `skill_budget` (eq. 11-14), `training_loop_step` (sec 1.4) — each stubbed with `NotImplementedError`.

---

## Rival_swaps regression suite (2026-12-14)

New file: `scar_phase0/tier3_pipeline/test_rival_swaps_regression.py`. Runs 5 invariants, including the `"\sqrt{2}"` distinctness the user asked for:

1. **test_sqrt2_pure** — pure `\sqrt{2}` prompt: `["$\sqrt{5}$", "$\sqrt{3}$"]`. Distinct via a new second-tier fallback: when no narrative integer exists, r_math_1 falls back to a brace-bound-digit perturbation with δ ∈ {+2, +3, -2} (deliberately avoiding +1 which r_math_2's sequential swap tends to produce). Code patch in `_rival_math` after user sign-off.
2. **test_sqrt2_with_narrative** — `"$\sqrt{2} + 7 = y$"`: r_math_1 perturbs `7` (narrative), r_math_2 swaps `\sqrt{2} → \sqrt{3}`. Distinct.
3. **test_hindi_two_rivals** — English and Tamil appear distinctly.
4. **test_unknown_format_family_raises** — `fake:family` → `RegistryGapError`.
5. **test_letter_frequency_deterministic** — two runs with the same `prompt_id` produce identical rivals.

All five PASS.

**Note on a residual limitation**: a prompt with no integers AND only a single symbolic hit (e.g., `"Compute $\pi$ and $e$."` — both `\pi` and `e` are already in the pair list and `\pi → e` matches first) will collapse to identical rivals because r_math_1's new fallback has nothing to perturb. This is flagged in `rival_swaps_walkthrough.md` as a known limitation; the regression suite does not assert against it.

---

## CHECK 5 — Loss uses teachers (PASS, 2026-12-14)

### Pass criterion (declared BEFORE running)

> Take a short student rollout (B=1, L=4 positions, synthetic). Build C_t via `build_candidate_set`, construct teacher-restricted distributions {q_k on C_t}, teacher weights w_k that sum to 1. Compute `T_t = poe_target(...)`, then `L0 = loss_reverse_kl(p_t, T_t.detach())`. Backprop L0, record ‖∂L0/∂student_params‖.
> Then perturb ONE teacher's logit at ONE position by ε on a vocab-index that sits in C_t. Rebuild T_t (= `T_t1`), compute `L1 = loss_reverse_kl(p_t, T_t1.detach())`. Record ‖∂L1/∂student_params‖.
> **PASS iff** ‖∂L1 − ∂L0‖_F / ‖∂L0‖_F ≥ 0.001 (one-per-mille sensitivity; teacher perturbation must propagate to the student gradient). Per user 2026-12-14: run both ε=0.1 and ε=0.01; YELLOW if 0.1 passes but 0.01 fails.

### Raw results (dumped 2026-12-14; file: `scar_phase0/reports/check5/verdict.json`)

| ε | L0 | L1 | ‖g0‖ | ‖g1‖ | rel grad delta | ≥ 0.001? |
|---|---|---|---|---|---|---|
| 0.1  | 0.220148 | 0.215714 | 0.417951 | 0.411531 | **3.386e-02** | PASS |
| 0.01 | 0.220148 | 0.219697 | 0.417951 | 0.417292 | **3.386e-03** | PASS |

### Verdict (recomputed by hand, 2026-12-14)

**Check 5: GREEN** (both ε pass). Scaling check: `rel_delta(ε=0.1) / rel_delta(ε=0.01) ≈ 10.0`, consistent with linearisation of ∂L/∂(teacher_logit) in the small-ε regime. If the loss had ignored teachers, both rel_deltas would be 0; the observed ~3e-2 at ε=0.1 is well above the 1e-3 threshold.

Implementation at `scar_phase0/tier3_pipeline/check5_loss_uses_teachers.py` (TinyStudent MLP, no vLLM). Elapsed 0.2s.

---

## STEP 1 — calibrate_and_weight (eq. 9 + eq. 10) [PASS, 2026-12-14]

### Pre-declared criterion
> Smoke the function on 4 positions × 3 skills with hand-constructible `A_hat`, `mu_prev` and `requires_skill_mask`. PASS iff:
> (a) EMA `mu_new[k] = 0.99*mu_prev[k] + 0.01*mean_{t ∈ R_k(x)} A_hat[k,t]` matches by-hand to within 1e-6.
> (b) For every t: `sum_k w_{k,t} = 1.0` within 1e-6.
> (c) For every (k,t) with `k ∉ R_k(x)`: `w_{k,t} = 0.0` exactly.
> (d) Uniform-fallback branch triggers when `sum_r (epsilon + r_{k,t})^gamma < tau` and distributes `1/|R(x_t)|` among requested skills.
> (e) NaN in `A_hat` must raise.

### Raw (from run pre-compaction, re-verifiable with re-execute)
- `mu_new = {math: 0.2773, hindi: 0.406, format: 0.06445}` — all three hand-match.
- `w_kt` sums to 1.0 at every position (verified at t=0,1,2,3).
- Position where format ∉ R(x): `w_format = 0.0` exactly ✓.
- Softmax branch at t=0: `w_math = 0.7621` vs hand-compute `0.7623` (within float32 tolerance) ✓.
- Uniform fallback: constructed `A_hat` with `sum_r = 0.096 < tau=0.1` → produced `w = {math:0.5, hindi:0.5, format:0.0}` for a 2-skill position ✓.
- NaN in `A_hat['math']` → `ValueError("A_hat['math'] contains NaN")` ✓.

### Verdict: **PASS**. Walkthrough: `scar_phase0/reports/scar_impl/calibrate_and_weight_walkthrough.md`. Snapshot: `scar_phase0/snapshots/2026-12-14/opd_train_scar.py.{before-step1,after-step1}`.

---

## STEP 2 — skill_budget (eq. 11-14) [PASS, 2026-12-14]

### Pre-declared criterion
> Smoke the function on 6 toy cases. PASS iff:
> (a) Ties (W_math = W_hindi, same L, same V) produce equal budget for math/hindi.
> (b) `Σ_k b_k = 1.0` within 1e-6 in every toy.
> (c) All `b_k ∈ [b_min=0.15, b_max=0.60]`.
> (d) Zero-loss skill (W_k=0) gets smallest budget (near b_min).
> (e) `NaN` in `checker_passes` OR `attribution_weights` raises `ValueError`.
> (f) Round-1 (no `kl_history`) gives `V_k = 0` for all skills.
> (g) N-step `kl_history` with KL dropping from 1.5 → 0.0592 gives `V = max(0, (1.5 − 0.0592) / (1.5 + 1e-8)) ≈ 0.9605`.
> (h) Infeasible box (`b_min * K > 1` or `b_max * K < 1`) raises `ValueError`.

### Raw (from run pre-compaction)
- Toy 1 (ties): `{math: 0.3636, hindi: 0.3636, format: 0.2727}`, Σ=1.0 ✓.
- Toy 2 (zero-loss math): `{math: 0.2143, hindi: 0.4286, format: 0.3571}` — math at ≈ b_min ✓.
- Toy 3: `checker_passes['math'] = [NaN]` → `ValueError` ✓; `attribution_weights['math'] = [NaN,...]` → `ValueError` ✓.
- Toy 4 (no history): `V = {math:0, hindi:0, format:0}` ✓.
- Toy 5 (N-step history): `V_math = V_hindi = V_format = 0.9605` (all three hand-match `(1.5 − 0.0592)/(1.5+δ)`) ✓.
- Toy 6 (infeasible): `b_min = b_max = 0.5` with K=3 → `ValueError("infeasible budget box: ...[1.5, 1.5]... must contain 1.0")` ✓.

### Verdict: **PASS**. Walkthrough: `scar_phase0/reports/scar_impl/skill_budget_walkthrough.md`. Snapshot: `scar_phase0/snapshots/2026-12-14/opd_train_scar.py.{before-step2,after-step2}`.

---

## STEP 3 — training_loop_step (sec 1.4) [synthetic-smoke PASS, 2026-12-14]

### Pre-declared criterion
> Synthetic-tensor smoke on L=8 toy rollout with |C_t|=12, 3 skills. PASS iff all 8:
> (a) loss finite.
> (b) `sum_k w_{k,t} ≈ 1` at every t with `|R(x_t)| ≥ 1`.
> (c) `w_{k,t} = 0` wherever `requires_skill_mask[k][t]` is False.
> (d) `max_k std_t w_{k,t} > 0.05` (weights not collapsed to uniform).
> (e) `loss.backward()` produces finite nonzero grads on the student input tensors.
> (f) bitwise determinism across two identical calls.
> (g) `scar_state['step']` bumped by 1.
> (h) `kl_per_skill[k]` nonneg and finite.

### Raw (2026-12-14 run, `scar_phase0/tier3_pipeline/test_training_loop_step_smoke.py`)
- (a) loss = 0.338687 ✓.
- (b) w_sum per position = `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]` — the 0.0 at t=7 is correct (no skill required) ✓.
- (c) all three skills' off-mask w entries are exactly 0.0 ✓.
- (d) per-skill std of w = {math: 0.4334, hindi: 0.4590, format: 0.3500}, max 0.4590 ≥ 0.05 ✓.
- (e) grad-norm range on student inputs [5.59e-01, 1.13e+00], all finite ✓.
- (f) two identical calls produce identical loss (|Δ|<1e-10), identical μ, identical w_kt tensors ✓.
- (g) step: 100 → 101 ✓.
- (h) kl_per_skill = {math: 0.3731, hindi: 0.5623, format: 0.3462}, all ≥ 0 ✓.

### Verdict: **SYNTHETIC-SMOKE PASS**. Walkthrough: `scar_phase0/reports/scar_impl/training_loop_step_walkthrough.md`. Snapshot: `scar_phase0/snapshots/2026-12-14/opd_train_scar.py.{before-step3,after-step3}`.

### Scope note: synthetic smoke vs. integration

The synthetic smoke test verifies the **per-step SCAR routing math** (eqs. 6 → 7 → 8 → 9+10 → 2 → 3), but does NOT include a real student/teacher/π₀ forward pass. `training_loop_step` is a **pure function** of per-position restricted distributions: the caller (an outer wrapper that mirrors `opd_train_async.train()`) is responsible for vLLM rollouts, teacher forwards, rival-prompt teacher forwards, candidate-set construction, restriction + renorm, checkpoint/resume state, and the N=50 budget-refresh cadence. This split was chosen deliberately so SCAR math can be unit-tested without the full model stack. CHECK 7, CHECK 10, CHECK 11 all exercise the integration path and remain blocked (see §"STOP — integration-level gates" below).

---

## STOP — integration-level gates on CHECK 7, 10, 11 (2026-12-14)

Per protocol ("Ambiguity → STOP"), the chain stops here because three questions must be answered by the user before the outer-loop wrapper can be written:

**G1. Outer-loop host file.** Where should the thin wrapper that calls `training_loop_step` live? Options:
  - (i) add a `train_scar(cfg: AsyncCfg)` function at the bottom of `scripts/opd_train_scar.py` (keeps everything in one file; opd_train_async stays untouched).
  - (ii) new `scripts/opd_train_scar_runner.py` that imports the step function and re-uses helper classes (`StudentReplica`, `LagPipeline`, `load_teachers`, etc.) from `opd_train_async` via plain import.
  - (iii) fork the whole `train(cfg)` into `scripts/opd_train_scar.py` and specialise it (biggest diff, highest drift risk).

**G2. S_k window for eq. 12 weakness.** Paper says "D4 probe set for skill k plus recent rollouts with k ∈ R(x)." The "recent rollouts" window size is paper-unspecified. Need a concrete choice:
  - size (e.g. last 200 rollouts, last N=50 steps' rollouts, sliding average)?
  - Is D4 the same probe set used in Check 4 (GSM8K-en, FLORES-hi, IFEval)? Or a new held-out slice?

**G3. kl_history granularity.** Does `kl_history[k]` store one float per training step (batch-averaged K̄_batch_k, which is what STEP 3 now returns), or per-rollout, or per probe-set evaluation? Need to pin so N-step lookback (`kl_history[k][-N]` inside `skill_budget`) means the same thing in paper and code.

**G4. Checkpoint shape for bitwise resume.** Beyond the usual optimizer state + model weights + torch/numpy/python RNG + data-loader iterator, the SCAR-specific fields are: `scar_state['mu']`, `scar_state['kl_history']`, `scar_state['step']`, the running `S_k` rollout window. Confirm all four get serialised, and confirm the resume contract (e.g. `scar_state['step']` must equal the optimizer step after reload).

**G5. GPU time + env for CHECK 10 and 11.** — user answered 2026-12-14 (verbatim).

### G1–G4: answered (user, 2026-12-14)
- **G1 (host file)** — option (i): `train_scar(cfg)` at the bottom of `scripts/opd_train_scar.py`.
- **G2 (S_k)** — `S_k` = last 200 rollouts per skill + the Check-4 probe set. **D4 ≡ Check-4 probe set.**
- **G3 (kl_history granularity)** — per-step mean of K̄_k^(n); rolling buffer of last 200 per skill.
- **G4 (checkpoint)** — extend opd_train_async.py's `save_resume_state` / `find_resume_state` to also serialise `μ_k`, `kl_history` buffer, `S_k` buffer. Bitwise-identical loss on post-resume step is required.

### G5: env + GPU audit (2026-12-14, reporting **BEFORE** installing)

**Env search:**
- `/home/ajay-stu-acl/` — does NOT exist on this host.
- `/home/ajay/` — does NOT exist on this host.
- `/mnt/md0/ajay/MTP1_experiment/venv_eval/` — ajay-owned Python 3.12 venv, but **no torch installed** (confirmed via import).
- `/mnt/md0/karthika/anaconda3/envs/doaug/` — rejected per G5(c).
- `/mnt/md0/karthika/anaconda3/bin/conda` — exists, but `cannot execute` as the current user (likely permission / platform mismatch).
- No requirements file, environment.yml, or pyproject.toml in the project.

**Conclusion:** No ajay-owned torch env exists. Per G5(b), a new env must be created.

**Proposed env — STOP for user confirmation:**

Option chosen: **venv under project root** (not conda — conda is not user-executable here).

Path: `/mnt/md0/ajay/MTP1_experiment/venv_scar/`
Python: Python 3.10 via `python3.10 -m venv ...`. Rationale: Python 3.12 (venv_eval) is sometimes too new for vLLM wheel releases; 3.10 is the stable target.

Proposed package list (verbatim; confirm before I install):

| Package | Version | Why |
|---|---|---|
| torch | 2.3.1+cu121 | matches vLLM 0.5.x wheel ABI; CUDA 12.1 wheel runs on driver 580.x (CUDA 13.0 reports) via forward-compat |
| transformers | 4.44.2 | last tagged release with strict Qwen2.5 support + `use_cache=True` fix (prior to Qwen3 refactor) |
| vllm | 0.5.5 | matches torch 2.3.1; supports Qwen2.5 chat template |
| accelerate | 0.33.0 | for HF sharding on student side |
| datasets | 2.21.0 | loads GSM8K / FLORES / IFEval slices used in Check 2/4 |
| sentencepiece | 0.2.0 | tokenizer |
| safetensors | 0.4.5 | checkpoint format |
| numpy | <2.0 (1.26.4) | avoids torch 2.3 incompatibility with numpy 2 |
| nltk + langdetect + absl-py + immutabledict | latest | the IFEval shims; already in-tree as fallbacks but the real packages are preferred when the env exists |

**Not installed by default; add if the user confirms:** flash-attn (optional perf), bitsandbytes (unused — no 8-bit quant), wandb (unless logging requested).

**If `python3.10` is not available on this host**, fallback is Python 3.11 (same versions; vLLM 0.5.5 wheels exist for 3.11). If 3.11 isn't available either, I will STOP and report before trying 3.12.

**No installs attempted yet.** Waiting on confirmation.

### G5 — GPU audit (2026-12-14 12:01 IST, nvidia-smi raw)

Host has 8 × H200 (144 GB each). All 8 currently occupied by other users:

| GPU | Mem used / 144 GB | Live processes (owner) |
|---|---|---|
| 0 | 86.8 GB | VLLM::EngineCore (root) |
| 1 | 84.5 GB | aditya_+ (venv-serving-r12) |
| 2 | 136.4 GB | VLLM::EngineCore (kundeshwar+) |
| 3 | 137.6 GB | VLLM::EngineCore (kundeshwar+) |
| 4 | 104.6 GB | aditya_+ (venv-serving-r12) + VLLM (kundeshwar+) |
| 5 | **18.2 GB** (**≈125 GB free**) | kundeshwar+ (svc-b-env) |
| 6 | 83.7 GB | aditya_+ (venv-serving) |
| 7 | 88.1 GB | aditya_+ (venv-serving) |

**Only GPU 5 has material free capacity (~125 GB)** — but it is SHARED with a live kundeshwar process. CHECK 10 needs ~28 GB (student + T_math); CHECK 11 needs ~56 GB (student + 3 teachers) + vLLM overhead + activation buffers → closer to 80–100 GB peak.

**Per user G5 rule: "Do NOT start if GPUs are shared with other users mid-run" → STOP.**

### Decisions I need from the user to proceed

1. **Env creation (G5b) — confirm or override**:
   - Create venv at `/mnt/md0/ajay/MTP1_experiment/venv_scar/` with Python 3.10 and the 9-package list above? (Y/N; or paste a different list.)
   - If Python 3.10 isn't on this host, fall back to 3.11, or STOP again?
2. **GPU wait policy**:
   - (a) Wait for a fully free H200 before any CHECK 7/10/11 run.
   - (b) Allow sharing GPU 5 with kundeshwar+ if that process stays below 30 GB — use `CUDA_VISIBLE_DEVICES=5` and cap vLLM at `gpu_memory_utilization=0.6` so we claim ~86 GB of 144 GB.
   - (c) Wait entirely until the user explicitly green-lights a specific GPU.
3. **Network for the install**: this host had `HF_HUB_OFFLINE=1` set in earlier Phase-0 work. Is pip allowed to reach PyPI for the install? (`pip install torch==2.3.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121`). If no, I need a local wheel mirror.

Until G5 is settled, no install is attempted and no training run is started.

---

## G1–G4 user resolutions (2026-12-14, verbatim)

- **G1** — Option (i): `train_scar(cfg)` at the bottom of `scripts/opd_train_scar.py`.
- **G2** — `S_k` = **last 200 rollouts per skill** + the Check-4 probe set. **D4 ≡ Check-4 probes.**
- **G3** — per-step mean of `K̄_k^(n)`, **rolling buffer of last 200 per skill**.
- **G4** — extend `opd_train_async.py`'s `save_resume_state` / `find_resume_state` to also serialise `μ_k`, `kl_history` buffer, `S_k` buffer. Bitwise-identical loss on post-resume step required.

## G5 user resolution (2026-12-14, verbatim)

- Env confirmed. Python 3.11 (fallback 3.10). Add flash-attn 2.5.8 optional (sdpa fallback). Pin all versions in `scar_phase0/env/requirements.txt` + commit. After install, dump `pip freeze --all` + sha256 of each wheel to `reports/env/freeze.txt`.
- GPU — (a) wait for a fully idle H200. No sharing. STOP after 24h.
- Network — allowed for pip install window only; re-set `HF_HUB_OFFLINE=1` immediately after.
- While waiting:
  1. Finish env install.
  2. Pre-declare Check 7/10/11 criteria verbatim.
  3. CPU dry-run `training_loop_step` @ batch=1, no_grad, synthetic tensors.
  4. Prepare the Check 11 dataset (1,000 GSM8K train + "Hindi + 3 bullets"), dedup vs. all test sets, add 200 dev-set hashes to the blocklist permanently.
- Then, when a fully idle H200 appears AND all four waiting-items done, proceed autonomously Check 7 → 10 → 11 with pre-declare, raw dump, hand recompute, STOP on failure.

## Env install + waiting-items — status (2026-12-14, running under user G5 sign-off)

### Env install: DONE

- **uv** installed to `~/.local/bin/uv` (v0.13.15).
- **Python 3.11.18** installed via `uv python install 3.11` to `~/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/`.
- **venv** at `/mnt/md0/ajay/MTP1_experiment/venv_scar/` (`uv venv --python 3.11`).
- Log: `scar_phase0/reports/env/uv_install.log`.
- **Core package resolution** (requirements.txt pinned, see that file for rationale on each deviation from the originally-named versions):
  - `torch==2.4.0+cu121` (bumped from 2.3.1+cu121 pin: vllm 0.5.5 hard-requires torch 2.4.0; still CUDA 12.1 wheel; 8 H200s visible to the venv).
  - `transformers==4.44.2`, `vllm==0.5.5`, `accelerate==0.33.0`, `datasets==2.21.0`, `numpy==1.26.4`.
  - `pyarrow==16.1.0` (added; last version compatible with numpy 1.x).
  - `IndicTransToolkit==1.1.1` (PyPI only has 1.1.1, not the originally-named 1.0.2 — accepted).
  - **`pyairports` local stub** at `.../venv_scar/lib/python3.11/site-packages/pyairports/` with empty `AIRPORT_LIST = []`. Needed because the on-PyPI `pyairports==0.0.1` wheel ships dist-info only (upstream bug); `outlines==0.0.46` (pinned transitively by vllm 0.5.5) imports it eagerly. SCAR never uses vLLM guided decoding, so the stub is safe. Documented in `requirements.txt`.
- **Frozen snapshot**: `scar_phase0/reports/env/pip_freeze.txt` (162 packages); authoritative RECORD-sha256 fingerprints at `scar_phase0/reports/env/freeze.txt`.
- **IndicTrans2 model revision pinned**: `ai4bharat/indictrans2-en-indic-1B` @ git-SHA `89cd0007fd7b9e0693a2fd4404d187e07dac79fd`; downloaded to local HF cache 2026-12-14 12:44.
- **`HF_HUB_OFFLINE`** currently unset (needed open for IndicTrans2 inference during translation). Will be re-set to 1 after CHECK 11 dataset build + flash-attn install both land.

### flash-attn 2.5.8 — compiling in background

CUDA source build (`--no-build-isolation`); SM 80 + SM 90 kernels. Elapsed ~15 min at writing; kernel compilation typically 30–60 min. Per user: "do not block on it; sdpa fallback accepted." Will be recorded in `freeze.txt` as installed-or-sdpa.

### Waiting-item 2 — CHECK 7/10/11 criteria: PRE-DECLARED ABOVE

### Waiting-item 3 — CPU dry-run training_loop_step: PASS

Script: `scar_phase0/tier3_pipeline/dry_run_training_loop_step_cpu.py`. Run under venv_scar (torch 2.4.0+cu121, Python 3.11.18) with `torch.no_grad()`, batch=1, L=4, |C_t|=4, 3 skills, synthetic tensors. All 7 invariants PASS:

1. `loss` scalar/CPU/finite: **0.616404**.
2. `w_kt` tensors: shape `(L,)`, `dtype=torch.float32`, detached, CPU.
3. `sum_k w_{k,t}` per position: `[1.0, 1.0, 1.0, 0.0]` — 0.0 at t=3 (no required skill) ✓.
4. `w_kt[k][t] == 0` off-mask: verified for all k.
5. `scar_state['step']`: 42 → 43; `mu_new` finite.
6. `no_grad` honored: `loss.grad_fn is None`.
7. No NaN/Inf anywhere.

Confirms the function runs cleanly under the install we'll use for CHECK 7/10/11.

### Waiting-item 4 — CHECK 11 dataset build: RUNNING

Script: `scripts/scar_check11_build_dataset.py`. Running on **CPU** (G5 forbids sharing GPU 5). Smoke timing: **1.77 s/item** on CPU for IndicTrans2-1B num_beams=1 greedy, batch_size=4 → full 1200 items projected ~35 min.

Current state (poll check): translating in background, ~28/1200 completed at first check, still progressing.

Smoke sample (3 random GSM8K-train rows translated and inspected by eyeball; Devanagari grammatical; math preserved; currency symbols retained):

```
EN: A shop sold 29 bags of potatoes in the morning...
HI: एक दुकान में सुबह आलू के 29 थैले बिकते थे...

EN: Oscar swag bags include two diamond earrings that cost $6,000...
HI: ऑस्कर स्वैग बैग में दो हीरे की बालियां हैं जिनकी कीमत 6,000 डॉलर है...
```

Full samples dumped to `/tmp/scar_check11_smoke.json`; 20-row user-eyeball doc will be written to `scar_phase0/reports/check11/sample_translations.md` by the end of the background run.

### GPU wait — no idle H200 at check time (2026-12-14 ~13:00)

| GPU | Mem used | Free | Owner |
|---|---|---|---|
| 0 | 86.8 GB | 56 GB | VLLM::EngineCore (root) |
| 1 | 84.5 GB | 58 GB | aditya_+ (venv-serving-r12) |
| 2 | 136.4 GB | 6 GB | VLLM::EngineCore (kundeshwar+) |
| 3 | 137.6 GB | 5 GB | VLLM::EngineCore (kundeshwar+) |
| 4 | 104.6 GB | 38 GB | aditya_+ + VLLM (kundeshwar+) |
| 5 | 18.2 GB | 125 GB | kundeshwar+ (svc-b-env) |
| 6 | 83.7 GB | 59 GB | aditya_+ (venv-serving) |
| 7 | 88.1 GB | 55 GB | aditya_+ (venv-serving) |

No fully idle H200. Per user rule: wait, do not share. 24 h countdown started 2026-12-14 12:01 IST.

### Next actions (strictly in order, autonomous once gated events clear)

1. Wait for the background translate job to finish; compute dataset manifest sha256; verify 20-row sample MD.
2. Wait for flash-attn build (or accept sdpa fallback) and finalise freeze.txt.
3. `HF_HUB_OFFLINE=1` back on.
4. Wait for a fully idle H200.
5. When (1)+(2)+(3) are done AND an idle H200 appears → start CHECK 7 per the pre-declared criterion above.
6. CHECK 7 PASS → CHECK 10 → CHECK 11, standard protocol each.

If no fully idle H200 by 2026-12-15 12:01 IST (24 h), STOP and tell the user.

---

## STOP — Python 3.11 is not installed (2026-12-14 12:04) — RESOLVED ABOVE

`python3.11` and `python3.10` are not on PATH. `apt` requires sudo (no password). System Python is 3.12.3. Prebuilt 3.11 binaries exist under `/mnt/md0/karthika/anaconda3/envs/*/bin/python3.11` but G5(c) forbids using them.

**Three install paths need user pick** (no attempt made yet):

1. **`uv` (astral)** — single-binary toolchain installer; downloads to `~/.local/bin/uv` via `curl -LsSf https://astral.sh/uv/install.sh | sh`; then `uv python install 3.11` fetches a self-contained Python 3.11 under `~/.local/share/uv/python/`; `uv venv --python 3.11 /mnt/md0/ajay/MTP1_experiment/venv_scar` creates the venv. Smallest footprint, fastest.
2. **python-build-standalone** — download a static Python 3.11 tarball from `github.com/astral-sh/python-build-standalone` releases, extract to `/mnt/md0/ajay/pythons/3.11/`, use its `python3.11` to `-m venv`. No tool install; just a tarball.
3. **Compile from source** — `./configure --prefix=/mnt/md0/ajay/pythons/3.11 && make -j && make install` from the Python 3.11.9 tarball. Needs build-essentials (dpkg list shows `build-essential` not installed), so this likely also needs sudo or a static build. Slow.
4. **Sudo** — user runs `sudo apt install python3.11 python3.11-venv python3.11-dev` separately, then I proceed.

Recommended: **path 1 (uv)** — it is the most reproducible and leaves a clean install footprint entirely inside `~/.local/share/uv/`. STOP for user to pick 1/2/3/4.

## STOP — CHECK 11 dataset-source ambiguity (2026-12-14 12:05)

The in-tree data covers:
- `scar_phase0/tier2_data/gsm8k_en_test.jsonl` — 1319 rows, GSM8K **test** English.
- `scar_phase0/tier2_data/gsm8k_hi.jsonl` — 1319 rows, GSM8K-Hi — **matches test count; this is the test split translated**, per `nvidia/GSM8K-Hi` manifest.
- No GSM8K **train** Hindi translation is present. GSM8K train has 7473 rows (openai/gsm8k, config="main", split="train").

CHECK 11 requires "1,000 GSM8K train + Hindi + 3 bullets" training prompts AND a held-out dev set of 200 that must NOT overlap training. Three sources, need user pick:

- **(α)** Pull GSM8K-train (English, 7473 rows); translate 1000 questions to Hindi with the in-tree IndicTrans2 (Check 2/3/4 pipeline already uses it); append the 3-bullet system instruction. Dev set: sample 200 held-out from the remaining 6473 train rows, translated the same way. **Pros:** no test-set leak. **Cons:** translation adds latency and injects translator noise into inputs.
- **(β)** Partition the existing `gsm8k_hi.jsonl` (1319 test-set translations) into 1000 train + 200 dev + 119 slack. **Fast, no translation.** **Cons:** training on the GSM8K-Hi test split — the exact probe set Check 2/4 use. **This would contaminate the only reliable probe we have** and blur CHECK 11's measured deltas. Probably unacceptable.
- **(γ)** Acquire a published GSM8K-train Hindi split (I don't know one offhand; would need to search HF hub when network is open).

Flagging and holding before I write the data-prep script. STOP for user to pick α/β/γ.

---

## CHECK 7 / 10 / 11 — pre-declared criteria (2026-12-14, verbatim from the autonomous chain)

These are frozen **before** any run. Any change requires explicit user sign-off recorded here.

### CHECK 7 — token-level routing picks the right teacher

**Setup**: 50 GSM8K-Hi prompts with "answer in exactly 3 bullets" format constraint appended. Run `train_scar(cfg)` for a single forward pass (no backprop) on this held-out batch. For each position t in each rollout, record (a) the token's auto-label (gold skill) and (b) the SCAR-chosen top skill `argmax_k w_{k,t}`.

**Token auto-label rules (gold)**:
- Devanagari codepoints (U+0900–U+097F) → `hindi`.
- ASCII digits or any of `+ - * / = ^ ( )` → `math`.
- Bullet markers (`*`, `-`, `•`, newline followed by a bullet) → `format`.
- Any token matching none (e.g. English stop words in prompt-echo, punctuation) → unlabelled; **excluded from accuracy metrics**.

**Metrics** (dumped to `scar_phase0/reports/check7/`):
- **Overall accuracy**: # of labelled positions where `argmax_k w_{k,t}` == gold / # labelled positions.
- **Per-skill accuracy**: for each k ∈ {hindi, math, format}, #(gold==k ∧ argmax==k) / #(gold==k).
- **Cohen's κ**: on the 3-way categorical.

**PASS** iff **overall ≥ 60% AND per-skill ≥ 50% for each of the three skills**. Report κ regardless.

**FAIL** ⇒ STOP THE CHAIN. Dump the per-position mismatches (gold / argmax / w_kt vector) for the first 20 failures.

### CHECK 10 — single-teacher training lowers KL

**Setup**: load student + **T_math only**. Freeze T_hindi and T_format out of the SCAR routing (artificial `R(x) = {math}` on every prompt). Train on **100 GSM8K-train English questions**, batch size 1, 1 epoch (100 steps). No budget, no language carry (math skill only).

**Metrics** (dumped to `scar_phase0/reports/check10/`):
- `kl_t0`: mean over positions of KL(p_t || q_math,t) at **step 0**, before any gradient.
- `kl_t100`: mean over positions of KL(p_t || q_math,t) at **step 100**, measured on the **same 100-prompt eval batch** after training on those prompts.

**PASS** iff `kl_t100 < kl_t0`. Report the delta and the per-step curve.

**FAIL** ⇒ STOP. Either the loss doesn't flow to the student in the single-teacher case, or the optimizer step is broken.

### CHECK 11 — mini pilot (4 arms A/B/C/D)

**Dataset**: 1000 training prompts + 200 held-out dev prompts, both "GSM8K + Hindi + exactly 3 bullets" (source method α/β/γ held pending user pick).

**Blocklist**: compute sha256 of the 200 dev questions; append **permanently** to `scar_phase0/blocklist_hashes.txt` **before** any training arm starts, so no downstream experiment can accidentally train on these rows.

**Arms** (each trains the same student from the same `student_init` for the same number of steps):
- **A — uniform**: `w_{k,t} = 1/|R(x_t)|` at every position (no SCAR routing).
- **B — ours_gated (baseline)**: per-prompt competence gating only (the pre-SCAR baseline).
- **C — full SCAR**: the whole pipeline — build_candidate_set, PoE target, rival-swap attribution, base de-bias, language carry, EMA calibrate & weight, N=50 budget via `skill_budget`.
- **D — SCAR no budget**: same as C but with budget disabled (uniform prompt-selection probability; still uses the full per-token `w_{k,t}` from `calibrate_and_weight`). Isolates the budget contribution.

**Dev metrics**: for each arm's trained student, on the 200 held-out dev prompts:
- `gsm8k_accuracy_en`: pre-training retention probe on 200 random GSM8K-test-en items (also held-out) to detect catastrophic forgetting.
- `joint_success`: dev prompt counts as success iff (a) final answer is numerically correct via the Check-2 GSM8K-Hi checker, AND (b) the rollout contains exactly 3 bullet markers per the IFEval `bullet-count` checker, AND (c) Hindi-fraction per `langdetect` ≥ 0.9.

**PASS** iff **ALL three of**:
1. **C > A on `joint_success` by ≥ 2 percentage points, McNemar's test two-sided p < 0.05**. (SCAR beats uniform.)
2. **Retention**: `|C.gsm8k_accuracy_en − student_init.gsm8k_accuracy_en| ≤ 3 pp`. (SCAR doesn't forget English math.)
3. **C > D on `joint_success` by ≥ 1 pp**. (Budget earns its complexity.)

**FAIL** on any of the three ⇒ STOP, dump arm-wise deltas, per-prompt rollouts for 20 random dev items in each arm, and confusion matrices.

### Common protocol for CHECK 7/10/11

- **Pre-declare** criteria (done here, 2026-12-14).
- **Raw dump** all per-position / per-step / per-prompt numbers to `scar_phase0/reports/check{7,10,11}/`.
- **Hand recompute** PASS threshold on ≥ 1 sample per check (position, step, prompt).
- **STOP on failure** — no silent fixes.
- Re-seed and rerun any "too-clean" number (exact 0.0000, exact 1.0000).
- Every SCAR docstring already cites its paper equation.
- Ambiguity → STOP.
- No weakening of criteria.
- Snapshot every edit.

---

## CHECK 6 — Base matters in routing (PASS, 2026-12-14)

---

### Pass criterion (declared BEFORE running, tightened per user 2026-12-14)

> Fix A_fix via `counterfactual_attribution` on a teacher-side pair. Run `base_de_bias` twice:
>   1. **Insensitive π_0**: q_{0,t} ≈ q_tilde^{(k,j)}_{0,t} → base_sig ≈ 0, A^db ≈ A_fix.
>   2. **Sensitive π_0**:   q_{0,t} and q_tilde^{(k,j)}_{0,t} far apart.
> **PASS iff** (a) A^db_insens > A^db_sens, AND (b) relative drop `(A^db_insens − A^db_sens) / A^db_insens ≥ 0.1`.

### Raw results (dumped 2026-12-14; file: `scar_phase0/reports/check6/verdict.json`)

| Quantity | Value |
|---|---|
| A_fix | 0.0977 |
| base_sig (insensitive π_0) | 0.0000 |
| A^db_insens | 0.0977 |
| base_sig (sensitive π_0) | 0.0453 |
| A^db_sens | 0.0524 |
| direction OK (A^db_insens > A^db_sens) | **TRUE** |
| relative drop | **0.4637** |

### Verdict (recomputed by hand, 2026-12-14)

- Direction: 0.0977 > 0.0524. ✓
- Relative drop: (0.0977 − 0.0524) / 0.0977 = 0.4637 ≥ 0.10. ✓
- By-hand JS on `[0.5, 0.3, 0.1, 0.1] vs [0.2, 0.2, 0.3, 0.3]`: m = [0.35, 0.25, 0.2, 0.2]; KL(p || m) ≈ 0.0944; KL(q || m) ≈ 0.0867; JS ≈ 0.0906. Mean of (JS, 0) = 0.0453. Matches `base_sig_sens` to 1e-4. ✓
- A^db_sens by hand: max(0, 0.0977 − 0.0453) = 0.0524. Matches. ✓

**Check 6: PASS**.

Implementation at `scar_phase0/tier3_pipeline/check6_base_matters.py`. Pure tensor math; elapsed ~0s.

---

## Combined status (updated 2026-12-13)

| Track / Check | Status |
|---|---|
| Check 1 (tokenizers) | **PASS**, rechecked by hand |
| Check 9 (AND vs OR toy) | **PASS**, rechecked by hand |
| Check 3 (source-ID leak) | **PASS** under paper § 2.2 redefinition (user sign-off); NuminaMath residual-risk sub-check done |
| Check 2 (checker agreement) | **PASS** (gsm8k_hi 0.99, IFEval 1.00 tautology, IFEval-Hi 1.00); comma-parsing bug logged |
| Check 4 (teacher × skill 3×3) | **PASS**, all three strict wins confirmed |
| Track 1 (SCAR code) | **9 of 10 functions done** (eq. 1,2,3,5,6,7,8,9+10,11-14 + registry + regression suite); `training_loop_step` is the last remaining stub |
| Check 5 (loss uses teachers) | **GREEN** (ε=0.1 rel_delta=3.4e-2, ε=0.01 rel_delta=3.4e-3, both ≥ 1e-3) |
| Check 6 (base matters) | **PASS** (direction OK; relative drop 0.464 ≥ 0.10) |
| STEP 1 (calibrate_and_weight, eq. 9+10) | **PASS** (EMA, w-normalisation, mask, τ-fallback, NaN all verified; see STEP 1 section above) |
| STEP 2 (skill_budget, eq. 11-14) | **PASS** (ties, Σb=1, box bounds, V history, NaN, infeasible-box all verified; see STEP 2 section above) |
| Checks 7, 10, 11 | **BLOCKED** on `training_loop_step` (STEP 3 in progress) |
| PDF re-verify | **SKIPPED** per user sign-off (hash-pinned `routing.pdf`, no PDF extractor installable) |

No code outside `scripts/opd_train_scar.py` (newly created) and `scar_phase0/` touched. No teacher-model config edited (T_math eos_id still 151645; student-side stop_token_ids=[151645, 151643] on all generation sites). All raw dumps preserved under `scar_phase0/reports/`.

---

## TRACK 1 — SCAR implementation in `scripts/opd_train_scar.py`

### Pre-flight snapshot taken (per protocol step "snapshot every code file touched")

`scar_phase0/snapshots/2026-12-13/opd_train_async.py.pre-fork` — exact copy of the file the fork will be based on.

### STOP — cannot proceed without the SCAR paper's equations

The spec is explicit: *"DO NOT invent any formula. If an equation in the paper is ambiguous, STOP and quote the equation plus the ambiguity to progress.md. Do not fabricate a choice."*

The 10 functions each name a paper equation number (eq. 1, 2, 3, 5, 6, 7, 8, 10, 12, 13, 14). **The SCAR paper is not in this repo and I have no network access to find it.** I cannot:
- quote eq. 1 to write `build_candidate_set` (what is Top_C — top-C by probability, logit, token-level marginal?);
- quote eq. 2 to write `poe_target` (does `Z` normalize over all V, over 𝒞_t only, or with a tempering τ?);
- quote eq. 3's `sg[T_t]` handling;
- quote eq. 5 / § 1.3 to construct rival swaps (what is a "slot type"? math-expression slot, Hindi-noun slot, format-marker slot — these require a labelled schema);
- quote eq. 6's JS form (natural-log JS, bit JS, Jensen–Shannon over the full vocab or over 𝒞_t only?);
- quote eq. 7 's `max(0, ...)` with what base-side reference (π0 forward + rival swap, or π0 teacher-forced on the real x̃?);
- quote eq. 8's language-carry decay (is ρ=0.9 the per-step geometric decay on A_hindi only, or on all skills?);
- quote eq. 10's weighted mapping (softmax? linear-normalize-then-floor?);
- quote eq. 12 / 13 / 14 for weakness / learnability / velocity (each has a windowing choice and a sign convention that silently flips the budget).

**To proceed with Track 1, please provide ONE of:**
- The paper PDF path (anywhere under `/mnt/md0/ajay/`), OR
- The paper's LaTeX / text source, OR
- The exact text of all 10 equations plus § 1.3's rival construction rule, pasted into this chat or into `scar_phase0/paper_equations.md`.

Until then Track 1 holds at the snapshot. No code written; no fork created.

---

## TRACK 2 — Dataset availability survey for Checks 2 / 3 / 4

I surveyed the local HF cache and the project's data tree. Status per dataset:

| Dataset in spec | HF cache / local status |
|---|---|
| **MathIF (420)** project's own set | Already present at `data/student_eval/mathif/` (from HF `TingchenFu/MathIF`, cached). Reused for Checks 2 and 4. |
| **GSM8K-Hi** — spec says `nvidia/GSM8K-Hi` | **NOT found in local cache.** Only local gsm8k artefact: the already-prepared `data/student_eval/mathif_raw/gsm8k_{single,double,triple}.jsonl` from `TingchenFu/MathIF`'s GSM8K split (90 rows each). Spec explicitly says "not bingbangboom"; needs download. Will need network. |
| **IFEval (google/IFEval)** | **NOT in local cache**; needs download. |
| **ai4bharat/IndicIFEval** | **NOT in local cache**; needs download. Existence uncertain — ai4bharat has IndicXNLI / IndicQA / IndicNLG etc., but IndicIFEval is not a dataset I can locate from the cache alone. |
| **FLORES-200 en→hi** (for Check 4) | **NOT in local cache**; needs download. |
| **IndiMathQA** (for Check 3 hash check) | **NOT in local cache**; needs download. |
| **GSM8K test (English, ~300)** for Check 4 | **NOT in local cache**; `openai_humaneval` is there but not GSM8K-en. Needs download. |

**All Track 2 checks (2, 3, 4) are blocked on dataset download.** I did NOT start downloading because:
- (a) I need to confirm the right HF repo ids for `nvidia/GSM8K-Hi` and `ai4bharat/IndicIFEval` — if one of these doesn't exist at the spec's name, I need your correction rather than silently substituting a similar-sounding dataset;
- (b) network access from this machine for HF downloads needs to be confirmed (earlier work set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`);
- (c) Check 3 needs you to name "D5 — the training pool" unambiguously. Candidate in this repo: `data/student_train/opd_composite_train.jsonl` (16,054 rows, the pool B3/B4 trained on). If D5 refers to a different, SCAR-paper-specific D5 definition, I need the pointer.

**Awaiting your call: (a) confirm the three HF repo ids (especially `ai4bharat/IndicIFEval` — does it exist?), (b) confirm network/offline-mode state, (c) confirm D5 identity.**

---

## Combined blocker summary

| Track | Next action I would take | Blocker |
|---|---|---|
| Track 1 (SCAR code) | Fork `opd_train_async.py` → `opd_train_scar.py`, implement 10 functions | **Paper equations not on disk** |
| Check 9 (toy AND/OR) | Build 3 teachers, compute both targets | **Spec contradiction: simplex impossibility** |
| Checks 2/3/4 (data) | Download the datasets, run existing checkers vs official | **Repo-id confirmation + offline-mode + D5 identity** |

All three gates are genuinely external. Zero silent choices made. Awaiting your calls.


---

## Open blockers before any Tier 3 / pilot work can start

1. **Where is the SCAR code?** (another branch? another repo? private snapshot? to be written as part of this task?)
2. **If Check 1 tokenizer identity fails on T_math** (likely, since Qwen2.5-Math-7B-Instruct is trained from its own initialisation and may have added special tokens), how do you want to resolve? The spec contains an internal tension: "T_math base mismatch is accepted for sanity stage" vs "tokenizer FAIL = STOP THE CHAIN". Three options when it happens:
   - (a) Swap T_math to a Qwen2.5-base-trained math teacher (do you have one?).
   - (b) Accept the tokenizer mismatch as part of the already-accepted "base mismatch" deviation, and re-interpret Check 1 as "all 4 Qwen2.5-base-tokenizer models identical, T_math documented as diverging". Means weakening Check 1's stop rule.
   - (c) Re-tokenize T_math outputs through the student tokenizer at scoring time (has its own correctness implications — logit alignment across different vocabs is nontrivial).

I will run Check 1 now with no weakening and let the raw ids decide.

---

## 2026-12-14 ~19:30 IST — background-job wrap-up + CHECK 11 dataset gate verdict

### Beam-5 re-translation (CHECK 11 data) — PASS at threshold boundary

- Build re-ran with `num_beams=5`, same IndicTrans2 revision `89cd0007fd7b9e0693a2fd4404d187e07dac79fd`, same 1000/200 split.
- Pre-run cleanup (snapshot + overwrite protocol) completed: greedy outputs preserved under `scar_phase0/snapshots/2026-12-14/check11_data_greedy/`; greedy's 200 dev hashes removed from `scar_phase0/blocklist_hashes.txt` before beam-5's hashes were appended.
- Background job (pid 554476, nohup+setsid) exit=0 at 2026-12-14T19:28:58+05:30. Writes:
  - `scar_phase0/check11_data/gsm8k_hi_3bullets_train_1000.jsonl`
  - `scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl`
  - `scar_phase0/reports/check11/sample_translations.md` (20 fresh rows, `--sample-seed-offset 7`, disjoint from greedy's offset=2)
  - `scar_phase0/blocklist_hashes.txt` (+200 beam-5 dev hashes)

**Eyeball of the 20 fresh samples** (criteria: dropped clauses, dropped final question, number loss, fraction mistranslation):

| # | gsm8k row | Verdict | Note |
|---|---|---|---|
| 3 | 3620 | 🚩 FLAG | **Fraction loss.** Source "tank is **1/3 full**" → Hindi "टंकी पानी से भरी हुई है" (*the tank is full*). Fraction dropped entirely; problem unsolvable. |
| 9 | 6166 | 🚩 FLAG | **Fraction mistranslation.** Source "**2/9** remaining" → Hindi "दो तिहाई बची" (*two-thirds remaining*). 2/9 → 2/3. |
| 15 | 4399 | ⚠️ borderline (not counted) | "50% off $12", "10% off $10" → "50 प्रतिशत 12 डॉलर में", "10 प्रतिशत 10 डॉलर में" — discount word "off/छूट" dropped. Numerals + percentages preserved; ambiguous but not a strict number/fraction loss. |
| 11 | 4962 | ℹ️ informational | Name "Kendra" → "केंद्र" (transliteration error, lit. *centre*). Not one of the 4 flagged failure modes; no math impact. |
| other 18 | — | ✓ | Numerals, operators, final question, English format tail "+ answer in exactly 3 bullets" all preserved. |

**Count: 2 / 20 flagged → exactly at the ≤2 threshold boundary — CHECK 11 dataset gate PASS.**

Boundary caveat worth recording explicitly: we are at the pass boundary, not comfortably below it. Both flagged samples are the *same failure mode* (fraction handling), so the residual translation noise is **concentrated in one failure mode** rather than spread uniformly across the four modes. If downstream debugging ever traces back to a fraction-handling anomaly, this is the pointer: IndicTrans2-1B beam-5 systematically weak on surface-fraction forms ("1/3 full", "2/9 remaining") on this prompt distribution. Noise is still accepted as uniform across arms A/B/C/D per the original translation-noise waiver, so it does not bias the SCAR vs baselines comparison.

### flash-attn 2.5.8 — SDPA_FALLBACK (final)

- Second retry (nohup+setsid, 90-min cap, pid 409416) ended `exit=1` at 2026-12-14T15:24:51+05:30. Build log tail: `raise RuntimeError(message) from e / RuntimeError: Error compiling objects for extension`.
- Verdict committed to `scar_phase0/reports/env/freeze.txt`:
  > `flash-attn: SDPA_FALLBACK (exit=1, see flash_attn_build.log; no third retry per user spec)`
- No third retry per user standing instruction. All downstream SCAR/vLLM runs will use PyTorch SDPA attention. User-approved deviation; no further env work for flash-attn.

### GPU audit — no idle H200; chain remains blocked

`nvidia-smi` compute-apps (checked 2026-12-14 ~19:30 IST):

| GPU | util % | mem used | process(es) |
|---|---|---|---|
| 0 | 0 | 86 831 MiB | `VLLM::EngineCore` pid 2497535 |
| 1 | 0 | 84 473 MiB | `/mnt/md0/aditya_desai/dca_rt/venv-serving-r12/.../python` pid 780533 |
| 2 | 100 | 136 399 MiB | `VLLM::EngineCore` pid 992059 |
| 3 | 100 | 137 609 MiB | `VLLM::EngineCore` pid 1013578 |
| 4 | 0 | 104 587 MiB | `/mnt/md0/aditya_desai/dca_rt/venv-serving/.../python` pid 764088 |
| 5 | 0 | 18 195 MiB | `VLLM::EngineCore` pid 1552613 + `dca_rt/venv-serving-r12` pid 780534 |
| 6 | 0 | 83 673 MiB | `/mnt/md0/aditya_desai/dca_rt/venv-serving/.../python` pid 764089 |
| 7 | 0 | 88 055 MiB | `/mnt/fs1/kundeshwar/kp/svc-b-env/.../python` pid 3051854 |

**No fully idle H200.** Every card has a resident compute process from another user. Per user instruction: do NOT share any GPU mid-run (GPU 5 explicitly off-limits, and others held by `aditya_desai` / `kundeshwar` workloads). CHECK 7 remains blocked.

**24-hour cutoff: 2026-12-15 12:01 IST.** If no card becomes fully idle before then, STOP and surface to user; do not start CHECK 7 on a shared card.

### Combined chain state

| Step | State |
|---|---|
| STEP 1 (eq 9+10 calibrate_and_weight) smoke | PASS |
| STEP 2 (eq 11-14 skill_budget) smoke | PASS |
| STEP 3 (training_loop_step) synthetic smoke | PASS (8/8 criteria) |
| STEP 3 CPU dry-run under `venv_scar` torch 2.4.0+cu121 | PASS (7/7 invariants) |
| ENV install (uv, Py 3.11.18, 162 packages, RECORD sha256) | DONE |
| flash-attn 2.5.8 | SDPA_FALLBACK (final) |
| CHECK 11 **dataset** gate (eyeball 2/20 at boundary) | PASS |
| CHECK 7 execution | BLOCKED on idle H200 |
| CHECK 10 execution | BLOCKED on idle H200 |
| CHECK 11 **execution** (uses this dataset) | BLOCKED on idle H200 |

### Next action (autonomous)

Continue polling GPU state. When a card becomes fully idle (no other user's compute process resident, memory released): proceed CHECK 7 → CHECK 10 → CHECK 11 per the pre-declared criteria in this file. Standard protocol each; STOP on any failure. Do **not** share any card mid-run. Hard cutoff 2026-12-15 12:01 IST → STOP and surface.

---

## 2026-12-15 08:30 IST — Audit-driven patch of CHECK 7/10/11 runners

User approved the proposed fixes from
[reports/scar_impl/runner_audit.md](reports/scar_impl/runner_audit.md):

- **Finding (c)**: all 5 HF `.generate()` sites now pass
  `eos_token_id=list(STOP_TOKEN_IDS)` (= `[151645, 151643]`, single-sourced
  from `scripts/qwen_stop.py`). Native stop on either token is restored; the
  existing `for t in STOP_TOKEN_IDS: break` post-hoc trim stays as a defense-in-depth
  safety net. No vLLM `SamplingParams` sites exist in these runners, so the
  SamplingParams half of the user's directive is inapplicable.
- **Finding (d) CRITICAL**: `rng = random.Random(0xC11 ^ hash(arm))` at
  `check11_mini_pilot.py:306` replaced by `rng = random.Random(0xC11)`. All four
  arms A/B/C/D now receive the identical shuffled prompt order; the ONLY per-arm
  difference is the routing strategy inside `train_arm`. Non-deterministic
  `hash(str)` dependency eliminated. Regression assertion added to `run_smoke`:
  rebuilds the exact shuffle and asserts all four arms share the same first
  prompt id AND the same full order (prints the order for audit).
- **Wiring**: `statistical_helpers.mcnemar` and `statistical_helpers.bootstrap_ci`
  are now called from `check11_mini_pilot.py::main` to compute the primary
  (C vs A) McNemar p-value and 95% paired-bootstrap CI, plus informational
  (C vs D) for the budget ablation. Results land in
  `reports/check11/mcnemar.json` under keys `primary_C_vs_A` and
  `ablation_C_vs_D`; legacy top-level `b_C_wins_only / c_A_wins_only /
  p_two_sided` are retained so `reports/check11/template.md` still fills.
- **Finding (e)** deferred (paper_eval exists now; shape re-audit when CHECK 11
  JSONs materialise).

### Snapshots

- Pre-fix:  `scar_phase0/snapshots/2026-12-15/pre-audit-fix/{check7,check10,check11}*.py`
- Post-fix: `scar_phase0/snapshots/2026-12-15/post-audit-fix/{check7,check10,check11}*.py`
- Byte deltas: check7 +98, check10 +159, check11 +3482.

### Diffs (summary)

- `check7_routing_vs_label.py`: +1 line (`eos_token_id=list(STOP_TOKEN_IDS)` at
  the one `student.generate()` call).
- `check10_single_teacher_kl_drop.py`: +2 lines (two `.generate()` sites — the
  probe measurement and the training rollout).
- `check11_mini_pilot.py`:
  - +2 `eos_token_id` lines (training rollout + eval_arm).
  - 4-line shuffle rewrite (+ 7 lines of inline rationale comment) at the
    `train_arm` shuffle; `hash(arm)` removed.
  - +4 lines of imports for `statistical_helpers.mcnemar / bootstrap_ci`.
  - McNemar + bootstrap call site rewritten (6 → 7 lines, plus `jlD` fetch).
  - `mcnemar.json` schema extended to carry `primary_C_vs_A`, `ablation_C_vs_D`,
    and `bootstrap_ci` sub-objects.
  - `run_smoke` +20 lines for the audit (d) regression assertion.

Full unified diffs available at
`scar_phase0/snapshots/2026-12-15/{pre,post}-audit-fix/*.py` for `diff -u`.

### Re-smoke verdicts (2026-12-15 08:29 IST, under `venv_scar`)

| Script | Result |
|---|---|
| `statistical_helpers.py --smoke` | 19 / 19 assertions PASS |
| `check7_routing_vs_label.py --smoke` | PASS (auto-labeller + verdict classifier) |
| `check10_single_teacher_kl_drop.py --smoke` | PASS (verdict classifier + schema keys) |
| `check11_mini_pilot.py --smoke` | PASS (joint_success + McNemar + verdict + **audit (d) regression**: all 4 arms share order `(5, 4, 8, 3, 1, 6, 0, 9, 7, 2)`) |

### Watcher restart

`scar_phase0/launcher/gpu_watch.sh` relaunched with the standard
`nohup setsid …` pattern. Status transitions `HALTED_BY_AUDIT → RUNNING`.
Cutoff unchanged: 2026-12-15 12:01 IST.

## 2026-12-16 — Paper-run prep & autonomous Steps 2-6 completion

- STEP 1 (SCAR scale-up audit) signed off 2026-12-16; PATCH A / PATCH B applied.
- Scope change: 6 teachers / 11 skills (not 3 / 3). Phase-2 extension
  rivals added to `_RIVAL_FN`. See pre_declaration §3.
- Stale fingerprint note: older docs reference `94e5ee04` as the scorer
  sha256; the authoritative hash is
  `3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e`
  (matches `logs/competence_matrix.json::scoring_code.eval_score.py`).
  `scar_phase0/reports/paper_run/scorer_fingerprint.txt` locks it in.
- Step 2 (trainer + 2 smokes) PASS; Step 3 (eval_all.py + 7-bench CPU
  scorer dispatch) PASS; π0 GPU smoke deferred to acquirer first action.
- Steps 4, 5 shell scripts (gpu_acquire.sh, run_matrix.sh) written +
  bash-n'd + queue-pop dry-run clean.
- fp32 AdamW budget overestimate corrected: user adjudicated bnb.AdamW8bit;
  memory still tight (~158 GB vs 141 GB) — see pre_declaration §6.

## 2026-12-16 — Paper-run round-2 patch bundle

13 patches landed in response to the full read-only audit
(`reports/paper_run/full_audit.md`). See
`reports/paper_run/full_audit_round2.md` for per-check re-verification.

**Method extension (not deviation):** paper eq. (8) language carry extended
from one language (Hindi) to four (Hindi, Bengali, Tamil, Telugu). Same
ρ = 0.9 and the same script-agnostic neutral-token set (digits, LaTeX,
punctuation). This is a method extension because the paper restricts the
carry to Hindi only.

**T_gen routing revised:** SCAR now routes T_gen via a 12th skill "gen"
(force-augmented into every R(x)), matching Phase-2 B4's uniform 1/6-per-
teacher baseline. The previous "T_gen reference-only" interpretation would
have made the SCAR-vs-baseline comparison non-apples-to-apples.

Snapshots: `snapshots/2026-12-16/pre_round2/` + `.../post_round2/`.
Patch proposals that fed the round: `snapshots/2026-12-16/audit/`.
