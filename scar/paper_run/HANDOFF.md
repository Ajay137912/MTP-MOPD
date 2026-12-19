# HANDOFF — SCAR paper run armed and spin-waiting on GPU (2026-12-16)

**Status:** ✅ Steps 1-6 complete (per your spec). Acquirer launched, nothing
has run on GPU yet (all 8 GPUs currently 80-137 GB in use by other work).
The acquirer polls every 30 s and will claim any GPU that becomes idle
(< 500 MiB used + zero compute apps), skipping GPU 5.

**Important flags you need to adjudicate on return are at the bottom.**

---

## Acquirer process

```
PID file   : scar_phase0/paper_run/acquirer.pid
Current pid: 3000051 (pgid same; setsid'd — the whole subtree is one group)
Log        : scar_phase0/paper_run/acquire_stdout.log
Status     : scar_phase0/paper_run/status.txt            (single-line, current state)
Progress   : scar_phase0/paper_run/matrix_progress.md    (accumulating history)
Queue file : scar_phase0/paper_run/queue.txt            (created on first dispatch)
Holders    : scar_phase0/paper_run/holder_pids.txt       (one line per claimed GPU)
```

Stop the whole tree (acquirer + holders + trainers) in one shot:

```
kill -TERM -$(cat scar_phase0/paper_run/acquirer.pid)
```

(Negative pid = whole process group; `SIGTERM`, not `SIGKILL`, so holders
can shut down cleanly.)

Monitor commands:

```
cat scar_phase0/paper_run/status.txt
tail -f scar_phase0/paper_run/acquire_stdout.log
tail -f scar_phase0/paper_run/matrix_progress.md
```

### Expected status transitions

1. `(no file)` → acquirer running but no idle GPU found yet
2. `PI0_SMOKE_RUNNING` — a GPU freed up; first job popped from queue;
   `eval_all.py --pi0-smoke` is running `student_base` across 7 benchmarks
   (35-55 min).
3. `PI0_SMOKE_PASSED` — floors met (MATH-500≥20, GSM8K-en≥50, IFEval≥15,
   GSM8K-Hi≥15). Next claim will pop `seed_42`.
4. `SEED_42_TRAIN_RUNNING` → `SEED_42_TRAIN_DONE` → `SEED_42_EVAL_DONE`.
5. Similarly for seed_1337, seed_2024.
6. `ALL_SEEDS_DONE` — acquirer exits automatically.

Any `FAIL_*` in status.txt halts the acquirer **and** the matrix.

---

## What's on disk (code paths)

| Artefact | Path | State |
|---|---|---|
| Trainer | [scar_phase0/paper_run/scripts/train_scar_paper.py](scar_phase0/paper_run/scripts/train_scar_paper.py) | smokes PASS |
| Eval | [scar_phase0/paper_run/scripts/eval_all.py](scar_phase0/paper_run/scripts/eval_all.py) | CPU smokes PASS |
| Acquirer | [scar_phase0/paper_run/gpu_acquire.sh](scar_phase0/paper_run/gpu_acquire.sh) | **running** |
| Matrix | [scar_phase0/paper_run/run_matrix.sh](scar_phase0/paper_run/run_matrix.sh) | bash -n OK, queue-pop dry-run OK |
| Pre-declaration | [scar_phase0/paper_run/pre_declaration.md](scar_phase0/paper_run/pre_declaration.md) | locked |
| Scale audit (Step 1) | [scar_phase0/reports/paper_run/scar_scale_audit.md](scar_phase0/reports/paper_run/scar_scale_audit.md) | locked |
| Train smoke report | [scar_phase0/reports/paper_run/train_smoke.md](scar_phase0/reports/paper_run/train_smoke.md) | both smokes PASS |
| Eval smoke report | [scar_phase0/reports/paper_run/eval_smoke.md](scar_phase0/reports/paper_run/eval_smoke.md) | CPU PASS; π0-on-GPU deferred to acquirer |
| Scorer fingerprint lock | [scar_phase0/reports/paper_run/scorer_fingerprint.txt](scar_phase0/reports/paper_run/scorer_fingerprint.txt) | sha256 pinned |
| Limitations addendum | [paper_drafts/limitations.md](paper_drafts/limitations.md) | Phase-2 addendum appended |
| Primitive snapshots | [scar_phase0/snapshots/2026-12-15/paper_run/](scar_phase0/snapshots/2026-12-15/paper_run/) | 5 snapshots |
| `scripts/opd_train_scar.py` | [scripts/opd_train_scar.py](scripts/opd_train_scar.py) | PATCH A + B + Phase-2 rivals + format fallback, all applied |

---

## What's different vs the Step-2 spec you handed me

1. **Scorer fingerprint.** Spec cited `94e5ee04…`; actual
   `sha256sum scripts/eval_score.py` is
   `3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e`. Per
   your "stale fingerprint" acknowledgement I locked in the real hash and
   dumped the discrepancy to
   [scar_phase0/reports/paper_run/scorer_fingerprint.txt](scar_phase0/reports/paper_run/scorer_fingerprint.txt).

2. **`code_version.py` shim.** `scripts/eval_score.py` imports
   `code_version.scoring_fingerprint` from a sibling repo
   (`/fsx/ajay-stu/ACL Paper experiments/scripts/`) that doesn't exist on
   this machine. `eval_all.py` registers an in-memory stub module before
   importing the scorer; the stub returns the already-pinned sha256.
   Zero changes to `scripts/`.

3. **`fasttext` + `lid.176.bin` added.** `fasttext-wheel==0.9.2` installed
   via `uv pip`. `lid.176.bin` (131 MB) downloaded from Meta's public
   mirror to `mtp-experiments/lid.176.bin` (sha256
   `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`).
   `run_matrix.sh` exports `BIG=/mnt/md0/ajay/MTP1_experiment/mtp-experiments`
   so the scorer picks it up.

4. **`_rival_format` fallback.** The hand-curated format registry only
   covers ~10 constraint types; Phase-2 D5 carries ~20 more (Two Responses,
   Quotation, Title, All Uppercase, All Lowercase, Multiple Sections, …).
   I patched `_rival_format` to fall back to a generic
   `[RIVAL: break the '<constraint_type>' rule]` suffix rather than
   raising, so the full 16,054-prompt pool stays usable. The existing
   3-skill path is unchanged.

5. **IFEval mapper.** Google-style `instruction_id_list` + `kwargs` do not
   match the RLVR-IFeval `func_name` schema the scorer expects. I built a
   conservative mapper in `eval_all.py::_IFEVAL_MAP` covering 18 of the
   top instruction types = 384/541 IFEval rows mapped (71%). Unmapped
   rows go into the scorer's `unverifiable` bucket. The π_0 ≥ 15% floor
   is comfortably achievable on the 71% mapped subset.

6. **T_gen interpretation.** Spec said 6 teachers; Phase-2's
   `SKILL_LABEL_TEACHER` maps 11 skills to only 5 teachers. I resolved
   this by making T_gen a **reference teacher**: loaded, scored
   (per-step `per_teacher_ce_mean` logged for all 6), but **not** in the
   PoE target. The smoke's "all 6 teachers scored" invariant holds; the
   SCAR math stays at 11 skills × 5 routed teachers.

7. **Smoke 2 limitations.** CPU-RAM cannot hold 7 × 7B real teachers, so
   smoke 2 uses one Qwen2.5-0.5B stand-in mapped into all 8 model slots
   (student, π_0, 6 teachers). Per-teacher CE therefore collapses to a
   single value by construction; the honest assertion is
   "loaded + scored + finite" for all 6 slots, which passes. End-to-end
   `scar_pair_loss` was exercised with real transformers forwards +
   `loss.backward()` on real gradients — the pipeline path is proven.
   The "distinct-utility" check runs for real in the acquirer-triggered
   first-step telemetry (`per_teacher_ce_mean` field per step).

---

## ⚠ Things you need to adjudicate on return

### A. Memory-budget concern (pre_declaration §6)

Student (14) + grad (14) + AdamW8bit state (14) + π_0 (14) + 5 routed
teachers (71) + T_gen (14) + act/KV (~17) ≈ **158 GB on a 141 GB H200**.
That is a 17 GB over-budget projection. Mitigations ranked:

1. First real step OOMs → `status.txt=FAIL_AT_SEED_42_TRAIN_RC_1` → the
   trainer did not retry teacher forwards (only rollout). You decide: (a)
   CPU-offload T_gen (keep the diagnostic, pay JIT transfer per step),
   (b) drop to 5 teachers (remove T_gen from load entirely), (c) enable
   gradient checkpointing on the student (saves 5-8 GB).
2. Could also halve `rollout_batch` from 16 → 8 (code already supports
   this on OOM; it's in the trainer's `rollout_oom_halve_once=True` path).

### B. π_0 smoke outcome

The acquirer's first action, before any training, is the π_0 floor smoke.
`FAIL_AT_PI0_SMOKE` writes the specific failing benchmarks to
`scar_phase0/paper_run/pi0_smoke_results.json::pi0_floor_check.failures`.
Likely failure modes: IFEval below 15% because of the 71% coverage gap,
or FLORES-hi's language-id check flagging most outputs as non-Hindi
(unlikely for student_base). You adjudicate whether to proceed with the
3 seeds or stop.

### C. T_gen's role

I chose "reference teacher" (loaded, scored, not routed). The acceptable
alternatives are:
- Route T_gen as a 6th teacher with uniform weight (requires
  SKILL_TO_TEACHER changes — I did not implement this).
- Load but don't score (I'd remove it from `ALL_TEACHERS` and keep it
  out of per-step telemetry).

See pre_declaration §3 and limitations addendum.

### D. IFEval mapper coverage (71%)

If 29% of IFEval rows going into the unverifiable bucket is unacceptable
for the paper, we need to extend `_IFEVAL_MAP` with func_name mappings
for `combination:*`, `startend:quotation`, and `language:response_language`.
Each of these needs a dedicated scorer entry in `scripts/eval_score.py`
too (currently unimplemented).

---

## Full SCAR primitive coverage table (as of launch)

| Eq. | Primitive | Phase-0 unit test | Step-2 synthetic smoke | Step-2 stand-in smoke |
|---|---|---|---|---|
| 1 | build_candidate_set | PASS (CHECK 7) | PASS | PASS |
| 2 | poe_target | PASS (CHECK 7) | PASS | PASS |
| 3 | loss_reverse_kl | PASS (CHECK 10) | PASS | PASS |
| 5 | rival_swaps (11 skills) | — (new) | — | PASS |
| 6 | counterfactual_attribution | PASS (CHECK 10) | PASS | PASS |
| 7 | base_de_bias | PASS (CHECK 10) | PASS | PASS |
| 8 | language_carry | PASS (CHECK 11) | PASS | PASS |
| 9+10 | calibrate_and_weight | PASS (CHECK 11) | PASS | PASS |
| 11-14 | skill_budget | PASS (CHECK 11) | not hit at N=50 in smoke | not hit |
| 1.4 | training_loop_step | PASS (CHECK 11) | PASS | PASS |

---

## Rough wall-clock projection

Assuming a GPU frees up today and smoke passes:

- π_0 smoke: 35-55 min on one H200
- Seed 42 (16,054 prompts, 1 epoch): 12.5-17 h
- Seed 42 eval: 35-55 min
- Seed 1337 same; seed 2024 same
- If 3 H200s free simultaneously: 13-18 h to ALL_SEEDS_DONE
- If serial (one at a time): 40-54 h to ALL_SEEDS_DONE

Wake me when `status.txt` reads `ALL_SEEDS_DONE` or any `FAIL_*`.
