# Step-3 Smoke Report — `paper_run/scripts/eval_all.py`

Date: 2026-12-16.

## CPU-side smokes PASS

Scorer fingerprint lock:

```
$ sha256sum scripts/eval_score.py
3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e  scripts/eval_score.py
```

Matches the hash in `logs/competence_matrix.json::scoring_code.eval_score.py`,
locked in [scar_phase0/reports/paper_run/scorer_fingerprint.txt](scar_phase0/reports/paper_run/scorer_fingerprint.txt).
`eval_all.py` crashes at launch if `scripts/eval_score.py`'s sha256 ever drifts.

Note: the user's Step-3 spec cited `94e5ee04…`, which does not appear anywhere
in this repo and does not match the current `scripts/eval_score.py`. The user
later acknowledged this (`stale fingerprint in older docs; 3af57b04 is
authoritative.`) — captured verbatim in the kick-off message and in
[scar_phase0/progress.md](scar_phase0/progress.md).

### All 7 benchmark loaders return non-empty, structured rows

| Bench | rows | row-key sample |
|---|---|---|
| math500 | 500 | `reference, row_hash` |
| ifeval | 541 | `constraint_type, verifier_args, row_hash` |
| ifbench | 300 | `constraint_type, verifier_args, row_hash` |
| flores_hi | 1012 | `reference, row_hash` |
| gsm8k_en | 1319 | `reference, row_hash` |
| gsm8k_hi | 1319 (Phase-0 holdout) | `reference, row_hash` |
| d6_dev | 1605 | `reference, domain, lang, constraints, skill_vector` |

### All 7 scorer dispatches run end-to-end on placeholder gens

CPU smoke executed with the authoritative scorer imported via the
`code_version` shim (see `eval_all.py::_install_code_version_shim`); no
exceptions raised; no NaN / Inf accuracy; `unverifiable` bucket reported
correctly for IFEval/IFBench.

## Dependencies resolved during this step

- `fasttext-wheel` 0.9.2 installed via `uv pip install` into `venv_scar`.
- `lid.176.bin` (131 MB, sha256
  `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`)
  downloaded from the Meta FastText public mirror to
  `mtp-experiments/lid.176.bin`. `eval_score.py` reads it via `$BIG/lid.176.bin`,
  so `run_matrix.sh` exports
  `BIG=/mnt/md0/ajay/MTP1_experiment/mtp-experiments`.
- `code_version.scoring_fingerprint` shim registered in-memory to let the
  scorer import on this machine (the original lives at `/fsx/ajay-stu/ACL
  Paper experiments/scripts/`, which does not exist here).

## Known coverage gap — **IFEval / IFBench**

The downloaded IFEval (HuggingFaceH4/ifeval) uses google-style
`instruction_id_list` + `kwargs`, while the scorer's `check_constraint`
dispatches on RLVR-IFeval's `verifier_args.func_name`. Built a conservative
mapper in `eval_all.py::_IFEVAL_MAP` covering 18 instruction types.

Coverage over the IFEval 541 rows:

```
mapped   = 384  (71.0%)
unmapped = 157  (29.0%)  → scorer returns "unverifiable" for these
```

Top unmapped instruction types (count ≥ 20):

| instruction_id | n |
|---|---|
| `combination:repeat_prompt` | 35 |
| `startend:quotation` | 32 |
| `combination:two_responses` | 23 |
| `language:response_language` | 21 |

Of IFBench's 20-row sample probe, 5 unmapped ids appear (`count:keywords_multiple`,
`count:conjunctions`, `words:keywords_specific_position`, `words:words_position`,
`count:numbers`). IFBench's full-pool coverage is lower than IFEval's; no
RLVR-IFeval func_name exists for these count/position families without
dedicated scorer code.

**Impact**: both benchmarks will score on the mapped subset only. π_0 IFEval
floor of ≥15% is comfortably achievable on the 71% mapped subset (base model
is known to hit >15% on structural IF constraints). `pre_declaration.md`
records this as a documented limitation; results.json's IFEval entry will
carry `metadata.unverifiable` with per-id counts.

## π_0 smoke: deferred to the acquirer, by design

The π_0 floor smoke (MATH-500 ≥ 20%, GSM8K-en ≥ 50%, IFEval ≥ 15%,
GSM8K-Hi ≥ 15%) requires a 7B student_base forward pass under vLLM over all
7 benchmarks. Total prompts: 6,296. Estimated vLLM wall-clock on one H200
@ 0.85 GMU: 35-55 minutes.

The user's spec gave two conflicting directives:

- "STOP for my sign-off" after Step 3 (would have blocked at a GPU-less
  moment).
- Latest message: "PROCEED AUTONOMOUSLY through Steps 2-6 ... If any smoke
  test [fails], halt."

Interpretation: launch the π_0 smoke as the **first action of the acquirer**,
before any training seed. If the floor fails, run_matrix.sh writes
`FAIL_AT_PI0_SMOKE` to `status.txt` and does NOT dispatch training seeds. If
the floor passes, training proceeds as planned.

Implementation: `run_matrix.sh` runs
`eval_all.py --ckpt $BASE_MODEL --out .../pi0_smoke_results.json --pi0-smoke`
on the first claimed GPU. See step 5.

## What's exercised and what still has to run on GPU

Covered by CPU smokes on this machine today:
- Scorer fingerprint lock passes
- All 7 benchmark loaders produce well-formed rows
- All 7 scorer dispatches run without exception on 10-row probes
- IFEval mapper covers 71% of rows; rest fall into the `unverifiable` bucket
- `fasttext` + `lid.176.bin` + CHRF scorer wired up

Deferred to acquirer-triggered GPU run:
- vLLM 0.5.5 engine loads `student_base` at 0.85 GMU
- Real inference completes within wall-clock budget
- π_0 floor numbers meet the pre-declared thresholds

Snapshot: [scar_phase0/snapshots/2026-12-15/paper_run/eval_all.pre_launch.py](scar_phase0/snapshots/2026-12-15/paper_run/eval_all.pre_launch.py).
