# Runner audit — 2026-12-15 (TASK 5)

Audit is **read-only**. No code was patched. Findings below need user review
before CHECK 11 is allowed to run; the GPU watcher has been **stopped** as a
consequence (see "Action taken" at bottom).

Audited files:
- [scar_phase0/tier3_pipeline/check7_routing_vs_label.py](../../tier3_pipeline/check7_routing_vs_label.py)
- [scar_phase0/tier3_pipeline/check10_single_teacher_kl_drop.py](../../tier3_pipeline/check10_single_teacher_kl_drop.py)
- [scar_phase0/tier3_pipeline/check11_mini_pilot.py](../../tier3_pipeline/check11_mini_pilot.py)

Criteria (verbatim):
> (a) each one actually imports from opd_train_scar.py (not from the old
>     opd_train_async.py)
> (b) each one correctly sets model dtype = bf16 (not fp32)
> (c) each one explicitly passes STOP_TOKEN_IDS = [151645, 151643] to all
>     .generate() and vllm SamplingParams
> (d) Check 11's four arms genuinely differ in only the routing: same seed,
>     same batch order, same optimizer state, same data order
> (e) all output JSONs have schema matching the reports/paper_eval expected
>     shape (so the paper tables can be auto-filled later)

---

## (a) opd_train_scar imports — **PASS**

All three runners import SCAR primitives from `opd_train_scar` and
`BASE_MODEL`/`TEACHER_PATHS`/`build_chat_prompt` from `opd_train`. **No import
of `opd_train_async`** in any of them.

| File | import source |
|---|---|
| check7  | `from opd_train_scar import build_candidate_set, counterfactual_attribution, base_de_bias, language_carry, calibrate_and_weight, rival_swaps, _load_neutral_ids` + `from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt` |
| check10 | `from opd_train_scar import build_candidate_set` + `from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt` |
| check11 | `from opd_train_scar import build_candidate_set, counterfactual_attribution, base_de_bias, language_carry, calibrate_and_weight, poe_target, rival_swaps, skill_budget, _load_neutral_ids` + `from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt` |

---

## (b) bf16 dtype — **PASS**

Every `AutoModelForCausalLM.from_pretrained(...)` call passes
`dtype=torch.bfloat16`. The `torch.bool` entries at check7:313 and check11:277
are **mask** tensors (correct — they are booleans by design; not model dtype).

| File | model load sites (line → dtype) |
|---|---|
| check7  | 176 → bf16 (student+3 teachers all loaded through the same `_load()`) |
| check10 | 172 → bf16 (student), 180 → bf16 (T_math) |
| check11 | 487 → bf16 (eval ckpt reload), 587 → bf16 (π_0), 596/602/610 → bf16 (T_math/hindi/format), 628 → bf16 (per-arm fresh student) |

---

## (c) STOP_TOKEN_IDS to generate() — **FAIL** (IMPORTANT)

None of the 5 `.generate()` call sites passes `eos_token_id=STOP_TOKEN_IDS` or
an equivalent `stop_strings=[...]`. All pass only `pad_token_id=tok.eos_token_id`
and then post-hoc truncate via `if t in STOP_TOKEN_IDS` in a Python loop.

**Consequence:** HuggingFace `generate()` defaults to stopping only on the
tokenizer's single `eos_token_id` (151643 = END_OF_TEXT). If the model emits
151645 (`<|im_end|>`), `generate()` will **not stop**; it continues up to
`max_new_tokens` (512) and the Python loop later trims. This wastes compute and
diverges from the stated codebase convention ("passes STOP_TOKEN_IDS = [151645,
151643] on all .generate()" — progress.md line 22).

| File | line | generate args (abbrev.) |
|---|---|---|
| check7  | 211 | `max_new_tokens, do_sample=False, temperature=1.0, pad_token_id=tok.eos_token_id` |
| check10 | 93  | `max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id` |
| check10 | 221 | `max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id` |
| check11 | 328 | `max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id` |
| check11 | 495 | `max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id` (eval_arm) |

No vLLM usage in the three runners; HF `generate()` only.

**Fix (NOT APPLIED):** Add `eos_token_id=list(STOP_TOKEN_IDS)` to each of the 5
calls. The post-hoc truncation can remain as a belt-and-braces check.

---

## (d) CHECK 11 four-arm identity — **FAIL** (CRITICAL)

User criterion: *"same seed, same batch order, same optimizer state, same data
order."*

### Finding d1 — CRITICAL: per-arm shuffle seed

At `check11_mini_pilot.py:306-308`:

```python
rng = random.Random(0xC11 ^ hash(arm))
order = list(range(len(train_rows)))
rng.shuffle(order)
```

Each arm (`arm in {"A_uniform", "B_displacement", "C_scar_full", "D_scar_nobudget"}`)
gets a **different** random seed because it is XORed with `hash(arm)`. The
four arms therefore see the 1000 training prompts in **four different orders**.
Routing is no longer the sole differentiator; prompt order confounds the
comparison. Verdict criteria (i) joint(C) > joint(A) and (iii) joint(C) >
joint(D) become uninterpretable: part of any delta is attributable to prompt
order, not routing.

### Finding d2 — CRITICAL: non-deterministic `hash(str)`

Python 3's `hash(str)` is randomised per process by default (`PYTHONHASHSEED=random`).
Even if the user accepts a per-arm seed, the above construction is **not
reproducible across process restarts**. A re-run of the exact same CHECK 11
would yield different results.

### Finding d3 — IMPORTANT: comment at check11:308-311 is inconsistent with code

```
# Arm C uses order too for the first pass; skill_budget optionally reshuffles
# across epochs/rollouts — we're a 1-epoch pilot so the budget call is
# dumped to metadata but prompt order stays shuffled.
```

The comment implies all arms share `order`. The code (line 306 shuffle) actually
reshuffles per arm. Comment drift from code.

### What **is** correct in (d)

- **Optimizer state**: a fresh `bnb.optim.AdamW8bit` is instantiated per arm
  (line 297) with identical `lr`, `weight_decay=0.0`. First-step moments start
  at zero in every arm. ✓
- **Student init**: `AutoModelForCausalLM.from_pretrained(BASE_MODEL, ...)` is
  called fresh per arm (line 628), so every arm starts from the identical π_0
  weights. ✓
- **Hyperparameters**: `cfg` namespace is a single object re-used across arms
  (`max_new_tokens, C, batch=16, lr=5e-6, adv_clip, grad_clip, watchdog_gnorm`).
  Same for every arm. ✓
- **Tokenizer**: single `tok` instance shared across arms. ✓

**Fix (NOT APPLIED):** Replace lines 306-308 with a single shared order
computed once outside the per-arm loop, e.g.:

```python
# in main(), before the per-arm loop
master_rng = random.Random(0xC11)
master_order = list(range(len(train_rows)))
master_rng.shuffle(master_order)
# pass master_order into train_arm instead of recomputing
```

Arm D's "uniform prompt selection" semantics in this 1-epoch pilot reduce to
the same shuffled order as C anyway (every prompt is consumed exactly once).
If a later run moves to multi-epoch and D wants genuine uniform resampling
with replacement, that should be a separate explicit CLI flag.

---

## (e) output JSON schemas vs reports/paper_eval — **PARTIAL (deferred)**

`reports/paper_eval/` does not exist on disk yet (will be created by TASK 1).
Full cross-check deferred until the manifest exists.

What is auditable now:

- Each runner's `verdict.json` schema is documented in
  `reports/scar_impl/check{7,10,11}_runner.md`. Schemas are internally
  consistent (every runner has `check`, `verdict`, `pass_criteria`, raw
  numbers) and ready for a paper-table filler to consume.
- `check11_mini_pilot.py` also emits per-arm `joint_success.json`,
  `eval_results.jsonl`, `loss.jsonl`, `meta.json`, `skill_budget.json` (C/D
  only), and top-level `mcnemar.json`, `retention` embedded in `verdict.json`.
- Field name consistency across the three runners is OK (`"verdict"`,
  `"pass_criteria"`, `"check"` always present).

**Carry-forward**: once TASK 1 creates `reports/paper_eval/manifest.json`, a
2-minute re-audit should confirm each paper-table cell maps to a file + JSON
path in these runners.

---

## Nit — statistical_helpers duplication (not a bug)

`check11_mini_pilot.py` has an inline `mcnemar_two_sided(b, c)` (line ~128)
that duplicates the math now in
[statistical_helpers.py](../../tier3_pipeline/statistical_helpers.py) `mcnemar`.
Not a correctness issue (the two implementations give the same p-value in the
regimes they share), but a code-dedup opportunity. Also, `bootstrap_ci` from
`statistical_helpers.py` is **not yet called** by check11 — the user's TASK 3
spec says it will be. That integration is a candidate for user-reviewed patch
when CHECK 11 is otherwise cleared.

---

## Summary table

| # | Criterion | Status |
|---|---|---|
| a | opd_train_scar imports | **PASS** |
| b | bf16 dtype | **PASS** |
| c | STOP_TOKEN_IDS to generate() | **FAIL (IMPORTANT)** — 5 call sites rely on post-hoc trim only |
| d | CHECK 11 four-arm identity | **FAIL (CRITICAL)** — per-arm shuffle seed, non-det hash() |
| e | output JSON schemas vs paper_eval | **DEFERRED** — paper_eval doesn't exist yet (TASK 1) |

CRITICAL blockers for an autonomous CHECK 11 run: finding **d1**, **d2**.
IMPORTANT (wastes compute, deviates from convention): finding **c**.

---

## Action taken

Per standing session rule *"STOP on failure — no silent fixes"* and the TASK 5
instruction *"If any issue is found, STOP and dump — do NOT silently patch"*,
the GPU watcher has been **stopped** so the current (bug-contaminated) CHECK 11
cannot fire while the user is offline. The three runner source files are
unchanged.

Watcher stop record will be appended to `scar_phase0/launcher/gpu_claimed.log`
along with the audit timestamp.

**User-side next action when back:** approve or modify the proposed fixes for
findings c, d1, d2, d3, then relaunch
`nohup setsid bash scar_phase0/launcher/gpu_watch.sh > scar_phase0/launcher/watch_stdout.log 2>&1 &`.

Non-GPU TASKs 4, 2, 1, 6 are unaffected and continue.
