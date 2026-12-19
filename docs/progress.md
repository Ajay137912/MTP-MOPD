# Experiment Progress & Tracking

**Date**: November 9, 2026  
**Workspace**: `/mnt/md0/ajay/MTP1_experiment/mtp-experiments` (historical FSx paths below are retained as history)

<!-- PERMANENT_BASELINE4_STORAGE_NOTE_DO_NOT_REMOVE -->
> **IMPORTANT — PERMANENT BASELINE 4 STORAGE HISTORY AND LOCATION: DO NOT REMOVE IN FUTURE UPDATES.**
> The user first selected **`/mnt/fs1`** and explicitly required that fact to be kept permanently. Creating `/mnt/fs1/ajay` was denied by OS permissions. The user then directed: **"show me my files, let us try in our space instead"**, superseding the earlier location choice. Current baseline4 checkpoint path is therefore **`/mnt/md0/ajay/MTP1_experiment/mtp-experiments/baseline4/checkpoints/`** on the local project disk. Preserve this history and the current physical location in all future updates; do not delete this note.
<!-- END_PERMANENT_BASELINE4_STORAGE_NOTE -->

---

## 1. Executive Summary

| Experiment | Role | Status | Completed At / Stopped At | Prompts Processed | Ready Checkpoint on FSx |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`single_generalist_async`** | Baseline 1 (Single Generalist Policy) | **COMPLETED (EXIT 0)** | Nov 3, 2026, 07:42:28 IST | **8,000 / 8,000** (498 steps) | [`checkpoints/phase2/single_generalist_async_final`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/single_generalist_async_final) (15 GB) |
| **`hard_routing_competence_async`** | Baseline 2 (Hard Routing with Competence) | **FAILED (EXIT 134)** | Nov 3, 2026, 03:32:23 IST | **6,104 / 8,000** (batch 763, step 347) | [`checkpoints/phase2/hard_routing_competence_async_best`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/hard_routing_competence_async_best) (15 GB, p0002000) |
| **`hard_routing_label_async`** | Baseline 3 (Hard Routing by Label) | **TRAINING + EVALUATION COMPLETE** (corrected 2026-11-12; see §6) | training 2026-11-10T17:48; eval 2026-11-12T22:27 | **16054 / 16054** | `baseline3/checkpoints/phase2/hard_routing_label_async/final` |
| **`uniform_async`** | Baseline 4 (Uniform 1/6 over six teachers) | **TRAINING + EVALUATION COMPLETE** (corrected 2026-11-12; see §6) | training 2026-11-10T18:53; eval 2026-11-12T22:44 | **16054 / 16054** | `baseline4/checkpoints/phase2/uniform_async/final` |

---

## 2. Baseline 1: `single_generalist_async` (Option 1 Selected)

- **Execution Host**: Compute node `ip-10-0-226-140`
- **Configuration**:
  - `exp`: `single_generalist`
  - `lag`: 1
  - `epochs`: 1
  - `student_gpus`: `(0, 6, 7)`
  - `gen_batch`: 8
  - `max_gen`: 1024
  - `SMOKE_MAX_PROMPTS`: 8000
  - `student_init`: `/fsx/ajay-stu/ML_ACL_conference/models/student_sft_warmup`
- **Execution Summary**:
  - Started: Mon Nov 2, 2026 at 16:33:43 IST
  - Finished: Tue Nov 3, 2026 at 07:42:28 IST
  - Result: `EXIT 0` (Clean finish across all 8,000 prompts / 498 steps)
- **Checkpoints Saved**:
  - **Final Model on FSx**: [`checkpoints/phase2/single_generalist_async_final`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/single_generalist_async_final) (15.2 GB copied from node NVMe `rolling/p0008000`). Contains full Hugging Face weights, tokenizer, config, and `rolling_state.json`.
  - Node NVMe full archive: `ip-10-0-226-140:/opt/dlami/nvme/ajay-stu_ckpt/single_generalist_async` (171 GB total with all intermediate 500-step rolling & resume states).
- **Logs**:
  - Stdout: [`logs/phase2/single_generalist_async/stdout_20261102_1633.log`](file:///fsx/ajay-stu/ML_ACL_conference/logs/phase2/single_generalist_async/stdout_20261102_1633.log)
  - Telemetry: [`logs/phase2/single_generalist_async/telemetry.jsonl`](file:///fsx/ajay-stu/ML_ACL_conference/logs/phase2/single_generalist_async/telemetry.jsonl)

---

## 3. Baseline 2: `hard_routing_competence_async` (Detailed Failure Analysis)

- **Configuration**:
  - `exp`: `hard_routing_competence`
  - `lag`: 1
  - `epochs`: 1
  - `student_gpus`: `(0, 6, 7)`
  - `SMOKE_MAX_PROMPTS`: 8000
- **Execution Summary**:
  - Started: Mon Nov 2, 2026 at 15:37:37 IST
  - Terminated: Tue Nov 3, 2026 at 03:32:23 IST
  - Final reached point: Batch 763, Global Step 347, Prompts Done: 6,104 / 8,000.
- **Best Available Checkpoint**:
  - Preserved in: [`checkpoints/phase2/hard_routing_competence_async_best`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/hard_routing_competence_async_best) (15 GB; step `p0002000`, before instability began).

### Detailed Root Cause & Error Traceback

#### A. Watchdog Mechanism
In `scripts/opd_train_async.py` (lines 844–858), a training watchdog monitors the gradient norm:
```python
if (not math.isfinite(last_gnorm) or last_gnorm > cfg.watchdog_gnorm):
    print(f"[async] WARN gnorm={last_gnorm:.1f} > {cfg.watchdog_gnorm} — skipping step", flush=True)
    optim.zero_grad(set_to_none=True)
    accum_box[0] = 0
    bad.append(1)
    if sum(bad) >= cfg.watchdog_streak:
        raise RuntimeError(f"watchdog: {cfg.watchdog_streak} bad steps (gnorm={last_gnorm:.2f})")
    continue
```
Thresholds:
- `cfg.watchdog_gnorm = 100.0`
- `cfg.watchdog_streak = 10` consecutive steps exceeding threshold.

#### B. Gradient Norm Explosion Timeline
Instability escalated between prompt 5,500 and 6,104:
1. **Early warnings (around prompt 5,500)**: Gradient norms started exceeding 100: `119.5`, `146.0`, `828.0`.
2. **First severe spike (around prompt 6,000)**: `gnorm` spiked to **`5792.0`**.
3. **Fatal Streak (Prompts 6,000 to 6,104)**: 10 consecutive steps exceeded the 100.0 limit:
   - Step 1: `gnorm = 2256.0`
   - Step 2: `gnorm = 964.0`
   - Step 3: `gnorm = 366.0`
   - Step 4: `gnorm = 4992.0`
   - Step 5: `gnorm = 490.0`
   - Step 6: `gnorm = 1512.0`
   - Step 7: `gnorm = 1376.0` (accumulated streak hit 10 bad steps)

#### C. Exact Crash Traceback
```text
Traceback (most recent call last):
  File "/fsx/ajay-stu/ML_ACL_conference/scripts/opd_train_async.py", line 927, in <module>
    main()
  File "/fsx/ajay-stu/ML_ACL_conference/scripts/opd_train_async.py", line 919, in main
    train(AsyncCfg(exp=args.exp, lag=args.lag, epochs=args.epochs,
  File "/fsx/ajay-stu/ML_ACL_conference/scripts/opd_train_async.py", line 637, in train
    n_steps, telem = _score_and_update(
  File "/fsx/ajay-stu/ML_ACL_conference/scripts/opd_train_async.py", line 854, in _score_and_update
    raise RuntimeError(
RuntimeError: watchdog: 10 bad steps (gnorm=1376.00)
terminate called without an active exception
EXIT 134 at Tue Nov  3 03:32:23 IST 2026
```

#### D. Metric Behavior Prior to Crash
From `telemetry.jsonl` right before the crash:
- **Loss**: Diverged negatively from `-0.013` to `-0.618`.
- **Policy Ratio (`ratio_mean`)**: Collapsed from `0.988` down to `0.805`.
- **Reward Mean**: Dropped from `-0.404` to `-1.179`.
- **Summary**: Under hard competence routing, the student received abrupt policy gradient updates from domain teachers that were incompatible with its current distribution, causing policy collapse and massive gradient spikes.

---

## 4. Baseline 3: `hard_routing_label_async` (Hard Routing by Label)

- **Configuration** (same uniform config as baselines 1 & 2, fixes A/B/C already in `opd_train_async.py`):
  - `exp`: `hard_routing_label`, `lag`: 1, `epochs`: 1
  - `student_gpus`: `0` (single GPU, visible GPU 0 = physical GPU 4); `CUDA_VISIBLE_DEVICES`: `4,3`
  - `teachers_per_gpu`: 6 (all 6 teachers on physical GPU 3), `gen_batch`: 4, `max_gen`: 1024
  - `student_init`: `baseline3/models/student_init` = hard-linked copy of `AjayRangoji/Qwen2.5-7B-Student-SFT-Warmup` (same weights baselines 1 & 2 started from)
  - `lr`: 5e-6 (**peak**), `adv_clip`: 5.0, `grad_clip`: 0.5, `watchdog_streak`: 100
  - **LR schedule**: handled automatically by `opd_train_async.py` (lines 558–571) for every experiment incl. this one — linear warmup for `warmup_frac`=3% of total steps, then **cosine decay from peak 5e-6 down to 10% of peak (5e-7)** over the rest of training. No extra flag needed; do not pass a flat/constant `--lr` override elsewhere — the decay is built into the training loop itself, same as it was for baselines 1 & 2.
- **Files created**: `baseline3/{models,logs,checkpoints,eval_results}/`, `smoke_baseline3.sh`, `launch_baseline3.sh`, `run_baseline3_pipeline.sh` (train → eval 5 benchmarks → sanity check ≥2/5 → `results.json` + `results_summary.md`).

### Status — DONE
- [x] `baseline3/` folder structure created (own `models/`, `logs/`, `checkpoints/`, `eval_results/`)
- [x] `baseline3/models/student_init/` populated (hard-linked from baseline1's identical SFT-warmup copy — same model as the HF repo)
- [x] Verified `data/student_eval/` (mathif, indicqa, xhotpotqa, mhumaneval_expert, constructed_4k) already exists — reused, not rebuilt
- [x] `smoke_baseline3.sh` written (64-prompt smoke test, lr 5e-6 / adv_clip 5.0 / grad_clip 0.5 / watchdog_streak 100)
- [x] `launch_baseline3.sh` written (full 16,054-prompt epoch, same knobs, ckpt every 500 prompts / milestone every 4000)
- [x] `run_baseline3_pipeline.sh` written (train → eval all 5 benchmarks → sanity check trained≥base on ≥2/5 → write `baseline3/results.json` + `baseline3/results_summary.md`)

### Status — TO DO (next steps, in order)
1. [x] Run smoke test: `bash smoke_baseline3.sh` — confirm 64 prompts complete cleanly, resume checkpoint written, no watchdog aborts
2. [x] Smoke verified clean; full run launched in tmux `baseline3` on November 9 at 02:16 IST: `tmux new -s baseline3` then `bash launch_baseline3.sh` (or run `bash run_baseline3_pipeline.sh` in tmux to auto-chain training + eval)
3. [x] Training completed 2026-11-10 (16,054/16,054 prompts, 992 optimizer updates). The in-process `run_baseline3_pipeline.sh` eval stage crashed partway (GPU OOM after MathIF — see 2026-11-10T17:52:34 entry below). A separate queued retry (`queue_baseline4_eval.sh`-style GPU-polling job) completed the remaining four benchmarks later; **all 5 benchmarks confirmed complete as of 2026-11-12T22:27** (see §6 below) — this was not reflected in progress.md until this update.
4. [x] Sanity check: trained ≥ base on 4/5 benchmarks (MathIF, IndicQA, XHotpotQA, mHumanEval); Constructed-4K slightly below base (−1.90pp). Passes the ≥2/5 bar.
5. [~] Results were written as a **top-level consolidated file** `results_baselines.md` (covering all 4 baselines together) instead of a separate `baseline3/results.json` + `baseline3/results_summary.md`. Per-benchmark raw JSON is in `baseline3/eval_results/{mathif,indicqa,xhotpotqa,mhumaneval,constructed}_baseline3.json`. If a dedicated `baseline3/results.json` + `results_summary.md` is still wanted, that step remains open.
6. [x] Executive Summary row updated above (this edit) to TRAINING + EVALUATION COMPLETE.
7. [x] No further experiment was launched **for baseline 3 specifically**. Note: baseline 4 was separately authorized by the user to run in parallel (see §Baseline 4 section), and a further, unrelated "utility routing" research track (Tier 0–3) was also later authorized and is tracked independently in `utility_routing_sanity/progress.md` — see §6 below.

---

## 5. Storage Actions Completed

1. **Cleaned Sanskrit Experiments**:
   - `/fsx/ajay-stu/Sanskrit-exp` (**98 GB freed**)
   - `/fsx/ajay-stu/sanskrit_exp` (**6.6 GB freed**)
2. **Copied Baseline 1 Checkpoint to FSx**:
   - Copied 15.2 GB from node `ip-10-0-226-140` to [`checkpoints/phase2/single_generalist_async_final`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/single_generalist_async_final).
3. **Linked Baseline 2 Best Checkpoint**:
   - Stored at [`checkpoints/phase2/hard_routing_competence_async_best`](file:///fsx/ajay-stu/ML_ACL_conference/checkpoints/phase2/hard_routing_competence_async_best) (15 GB).

---

## 6. Correction & catch-up update — 2026-12-10 (fills the gap since the last progress.md edit on 2026-11-10)

This file's chronological log (§"Baseline 3 execution" / §"Baseline 4" below) ends on **2026-11-10T18:53:15**, with both Baseline 3 and Baseline 4 marked `EVALUATION_FAILED` (pipeline crashed after MathIF due to no free GPU memory for the next benchmark, no auto-retry). **That status was stale.** Re-checking the actual files on disk (not just this log) shows the remaining evaluations were re-run later via a GPU-polling queue script (`queue_baseline4_eval.sh`) and **completed successfully on 2026-11-12**, but this file was never updated to say so. Corrected as of now:

- **Baseline 3** (`hard_routing_label`): all 5 benchmark result files present and complete in `baseline3/eval_results/{mathif,indicqa,xhotpotqa,mhumaneval,constructed}_baseline3.json`, timestamped 2026-11-12 21:59–22:27. (A stray earlier partial file, `mathif_trained.json` from the 2026-11-10 failed attempt, is still sitting in that folder — superseded, not deleted.)
- **Baseline 4** (`uniform`): all 5 benchmark result files present and complete in `baseline4/eval_results/{mathif,indicqa,xhotpotqa,mhumaneval,constructed}_baseline4.json`, timestamped 2026-11-12 22:07–22:44.
- **No live training or evaluation process is currently running** for either baseline (checked `ps aux` and the `pipeline` tmux session — both idle/finished as of this update).
- A **top-level consolidated results file**, `results_baselines.md`, was produced instead of the originally-planned per-folder `baseline3/results.json` + `results_summary.md` / `baseline4/results.json` + `results_summary.md`. Those per-folder files were never written — if they're still wanted, that's an open task, not a failure.

### All 4 baselines: final consolidated results (from `results_baselines.md`; base = untrained Qwen2.5-7B)

| Benchmark | B1 (`single_generalist`) Δ | B2 (`hard_routing_competence`) Δ | B3 (`hard_routing_label`) Δ | B4 (`uniform`) Δ |
|---|---:|---:|---:|---:|
| MathIF — joint success | **+5.00pp** (9.29% vs 4.29%) | +2.38pp (6.67% vs 4.29%) | +0.71pp (5.00% vs 4.29%) | +2.61pp (6.90% vs 4.29%) |
| IndicQA — accuracy | **+33.25pp** (59.28% vs 26.03%) | +27.34pp (53.37% vs 26.03%) | +20.04pp (45.99% vs 25.95%) | +4.81pp (30.84% vs 26.03%) |
| XHotpotQA — accuracy | +4.64pp (11.50% vs 6.86%) | +2.13pp (8.99% vs 6.86%) | **+6.66pp** (17.31% vs 10.65%) | +1.26pp (11.91% vs 10.65%) |
| mHumanEval-Expert — joint success | **+3.35pp** (9.45% vs 6.10%) | +2.59pp (8.69% vs 6.10%) | +1.22pp (7.47% vs 6.25%) | +1.67pp (7.77% vs 6.10%) |
| Constructed-4K — joint success | **+4.52pp** (20.12% vs 15.60%) | −0.03pp (15.57% vs 15.60%) | −1.90pp (13.70% vs 15.60%) | −1.08pp (14.52% vs 15.60%) |

Notes carried over from `results_baselines.md`:
- Baseline 3/4 XHotpotQA uses the corrected 7,405-row evaluation set (a dedup bug in the old loader double-counted 14,810 rows for B1/B2's original run); B1/B2 XHotpotQA numbers above are from the older, not-directly-comparable protocol.
- **Sanity check result**: all 4 baselines beat base on ≥2/5 benchmarks (4/5 for B2–B4, 5/5 for B1). Only Constructed-4K is below base, and only for B2/B3/B4.
- Baseline 1 (single generalist, T_gen only) is the strongest baseline across the board. The multi-teacher strategies (B2 hard-competence, B3 hard-label, B4 uniform) each beat base on the other 4 benchmarks but underperform B1, and all three dip slightly below base specifically on the hand-constructed multi-skill composite set.

### Separate, out-of-scope follow-on work discovered: `utility_routing_sanity/`

Beyond the 4 baselines, a **different, later-authorized research track** exists on disk at `utility_routing_sanity/` with its own `progress.md`, testing a gradient-cosine "utility routing" method (Tiers 0–3) against the uniform baseline on small synthetic Math/Hindi data. This is unrelated to baselines 1–4 and not part of the original baseline plan. Current state per its own log (as of 2026-11-13T12:25):
- Tier 0 (unit sanity check): originally failed on an autograd bug (`grad` called inside `no_grad()`), fixed, then passed (20/20).
- Tier 1 (small synthetic run): **FAIL** — after fixing a validation-gradient warmup timing bug, the rerun showed real, varied per-teacher weights, but the required pass gates did not clear (median noise-teacher weight stayed ≥0.15 on both skills, and utility-routing did not beat uniform on either skill — both tied at 0%).
- Tier 2 / Tier 3: **gated and not launched**, per the Tier 1 fail-stop rule.
- A further "Tier 1 scaled" rerun (500 prompts/epoch, 3 epochs) was authorized and run once; see `utility_routing_sanity/progress.md` for its result.
- This track awaits an explicit decision from the experiment owner on whether to keep investigating Tier 1 or stop — it is not tracked further in this file.

---

## Baseline 3 execution — November 9, 2026

- Read this file and inspected the actual launchers, trainer, evaluation code, and later training history. No baseline 3 training or evaluation has been launched.
- User-requested configuration takes precedence: hard_routing_label; SFT-warmup init; lr 5e-6; adv_clip 5.0; grad_clip 0.5; watchdog_streak 100; one epoch; fixes A/B/C retained; existing warmup/cosine schedule retained. Later baseline 1/2 reruns actually used 3e-6 (see training_progress.md); this discrepancy is recorded, not silently copied.
- Current training data contains 16,054 prompts, so a full epoch is 16,054 prompts. The earlier 8,000-prompt description is historical. Smoke remains exactly 64 prompts.
- Local SFT-warmup model is complete at baseline3/models/student_init and shares hard-linked shard files with baseline1/models/student_init. No HF download is needed. Baseline2 also has a local copy.
- Existing data/student_eval/ will be reused without rebuilding. MathIF currently has 420 rows and constructed_4k has 3,629 rows.
- Preflight resource blockers: GPU 6 has about 48 GB free, insufficient for six 7B teachers (~86 GB weights). All GPUs have other users' workloads. Disk has about 58 GB free, insufficient for the full checkpoint retention plan. Asked user which GPU allocation/storage or cleanup to use. No existing checkpoints have been deleted.
- Existing disk_watchdog tmux session can delete old baseline1 resume checkpoints when disk space falls below 40 GB; do not trigger this by launching while storage is unresolved.
- Preparation: correct pipeline sanity check to compare trained >= base on at least 2/5 benchmarks, isolate smoke checkpoints from the full run, keep all baseline3 outputs under baseline3/, require complete checkpoint saves, and update this file at each pipeline transition.
- Required sequence remains: update progress -> clean 64-prompt smoke -> full run in tmux baseline3 -> all five composite evaluations including base -> sanity check -> results.json and results_summary.md -> final progress -> STOP. No other experiment launches are authorized.

- Preparation completed: baseline3 scripts now write checkpoints and telemetry only under baseline3/, isolate the smoke run with a _smoke suffix, verify complete local shards and 64-prompt optimizer state, and refuse an implicit smoke resume or repeat full launch. The full run retains the requested lr=5e-6 and watchdog_streak=100.
- Pipeline now evaluates trained and local base in separate processes for all five benchmarks, compares actual paired metrics (including equal scores), requires matching nonempty sample counts, writes both requested result files, and updates progress at each stage. It stops on training failure and never launches another experiment.
- Validation: shell syntax and Python compilation passed. Isolated /tmp report checks passed for below-base scores despite exceeding 5%, exactly two ties, missing benchmark, and mismatched per-sample IDs. These were synthetic verification fixtures; no experimental evaluation results have been produced.
- Read-only model preflight verified headers and all indexed shards of local SFT-warmup, base, and six teachers. It correctly refused the smoke checkpoint plan: 57.7 GiB free versus 95.1 GiB required for two complete smoke resume states plus reserve. Full retention including smoke requires approximately 336 GiB available before training. These checks launched no training or inference.
- Corrected placement note: with two visible GPUs, the trainer's generation replica falls back to visible GPU 0 (student GPU); six teachers occupy visible GPU 1. Earlier comments saying the replica lives with the teachers were inaccurate.
- **Awaiting user clarification on GPU allocation and storage/cleanup.** No baseline3 smoke, full training, or eval was launched. Existing models/checkpoints and the already-running disk watchdog were left untouched.

- **2026-11-09T01:48:39+05:30 — AWAITING_RESOURCES**: Prepared and checked automation. Smoke not launched: 57.7 GiB disk free vs 95.1 GiB smoke requirement; GPU 6 free 47.3 GiB vs ~99 GiB required. Awaiting user GPU allocation and storage/cleanup choices. No further experiment launches.


## Baseline 3 resource clearance — November 9, 2026

- User authorized deletion of all baseline1/baseline2 checkpoints, with cushion space used only if checkpoint cleanup is insufficient.
- Deleted only checkpoints/phase2/single_generalist_async, checkpoints/phase2/hard_routing_competence_async, and their empty baseline1/checkpoints and baseline2/checkpoints directories (empty directories recreated). Reclaimed 213,366,042,624 bytes (~198.7 GiB); now ~256.4 GiB free. Inventory and exact cleanup scope recorded in baseline3/logs/authorized_checkpoint_cleanup.json. Local SFT-warmup/base/teacher models, prior evaluation results and logs preserved.
- Cushion .disk_balloon_50G remains allocated and untouched. Stop the legacy B1 disk_watchdog session to prevent its automatic balloon deletion at the old 40 GiB threshold during baseline3; no active B1/B2 training processes remain.
- Rechecked GPUs: selected CUDA_VISIBLE_DEVICES=4,3, each ~120 GiB free; visible0/physical4=student+replica, visible1/physical3=six teachers. GPU6 remains insufficient.
- Corrected the earlier 336 GiB conservative full-run estimate: retaining smoke scratch and double-counting already-allocated files was unnecessary. After smoke verification, discard only the newly generated smoke model/optimizer scratch (retain telemetry/logs/verification). Full-run peak requires a conservative 17 model copies plus 10 GiB reserve (~251 GiB); confirmed Adam state is 28.371 GiB (2x model weights) from the deleted B1 checkpoint inventory. The ~256.4 GiB reclaimed free space is sufficient without using the cushion. Checkpoint cadences/retention for the full run are unchanged.

- **2026-11-09T01:54:44+05:30 — RESOURCES_READY**: Authorized B1/B2 checkpoint cleanup reclaimed ~198.7 GiB; ~256.4 GiB free. Cushion untouched; legacy disk_watchdog stopped. GPUs 4,3 selected. Local models verified; ready for 64-prompt smoke.

- **2026-11-09T01:54:58+05:30 — SMOKE_RUNNING**: Starting exactly 64 prompts from local SFT-warmup; isolated smoke checkpoints.

- Smoke midway: 32/64 prompts, 2 optimizer steps; observed gradient norms 4.9375 and 4.28125, no skips or numerical failures. First resume checkpoint being written.
- Offline evaluation imports and cached/local tokenizers verified. Existing dataset counts: MathIF 420; IndicQA 4,990; mHumanEval 656; constructed 3,629. XHotpotQA raw.jsonl and test.jsonl are byte-identical copies of 7,405 samples (same SHA256); the old loader counted both, as did B2's old evaluation (14,810). Corrected the loader to evaluate prepared test.jsonl once. No evaluation data files were modified or rebuilt; trained/base will both use the same 7,405 samples.

- XHotpotQA context schema inspection found passages stored in candidates[].sentences (translated text) rather than text/paragraph_text. Corrected sentence extraction and bounded passage context to the evaluator's 4096-token window while preserving the question and generation budget. Both trained/base will use identical prompts. No data rebuild or file modification. This corrects an existing evaluation bug; previous B1/B2 XHotpotQA scores are not directly comparable to the corrected protocol.

- **2026-11-09T02:15:19+05:30 — SMOKE_PASSED**: 64 prompts verified; finite telemetry and complete optimizer resume state; full run may start from SFT-warmup.

- Verified final smoke result: 64/64 prompts, 4 optimizer steps, gradient norms [4.9375, 4.28125, 2.734375, 6.59375], no watchdog skips, no numerical failures, both resume checkpoints saved and final optimizer state successfully reloaded. Smoke verification marker baseline3/smoke_passed.json records the checked training configuration fingerprint.
- Full pipeline will run in tmux baseline3 with CUDA_VISIBLE_DEVICES=4,3. Periodic monitor records stage, prompt counts, finite metrics, GPU memory and free disk to baseline3/logs/health.jsonl. It never launches/restarts training or eval. Cushion remains untouched unless actual free disk falls below 10 GiB, which would establish that checkpoint cleanup no longer suffices on the shared disk; this fallback is user-authorized.

- **2026-11-09T02:16:32+05:30 — SMOKE_SCRATCH_RELEASED**: Verified smoke optimizer/model checkpoints pruned before full run; smoke logs, telemetry and verification record retained. Cushion untouched.

- **2026-11-09T02:16:37+05:30 — TRAINING_RUNNING**: Full epoch from SFT-warmup; no smoke resume; lr=5e-6 and watchdog_streak=100.

- Full training process independently verified against /proc: exact requested hyperparameters and local init, CUDA_VISIBLE_DEVICES=4,3, offline mode, no SMOKE_MAX_PROMPTS cap, no smoke run suffix, and exactly one baseline3 trainer. baseline3/run_manifest.json stores safe selected environment values, command arguments, and SHA256/counts for each reused evaluation input.

- **2026-11-09T02:23:21+05:30 — TRAINING_RUNNING**: Full run healthy in tmux baseline3 on GPUs 4,3: 24/16054 prompts, 1 optimizer step(s), last gradient norm 44.5; finite telemetry, no watchdog warnings. Smoke passed 64/64. Cushion untouched. Health checks every minute in baseline3/logs/health.jsonl. Automatic five-benchmark trained/base evaluation -> >=2/5 sanity check -> results.json and results_summary.md -> final progress -> STOP. Results pending until training/evaluation complete; no other experiments or automatic training relaunches.


## Baseline 4: uniform — independent execution status

- User explicitly authorized baseline4 in parallel with baseline3, superseding the earlier instruction to launch no experiments after baseline3. No further experiments beyond these two are authorized.
- Configuration: exp=uniform; fixed weights 1/6 for each of T_gen/T_IF/T_language/T_evidence/T_math/T_code, independent of labels or competence; SFT-warmup init; lr=5e-6; adv_clip=5; grad_clip=0.5; watchdog_streak=100; epochs=1; existing fixes A/B/C and warmup/cosine retained.
- Created baseline4/models, logs, checkpoints, eval_results. Initial weights are hard-linked from the already-verified baseline3 SFT-warmup init, consuming no extra model weight blocks and requiring no HF download.
- Prepared separate smoke/launch/pipeline/controller/monitor files for baseline4. Full launch is gated on clean 64-prompt smoke, separate storage, sufficient GPU memory and matching configuration fingerprint. Checkpoints, logs, telemetry, evaluations and reports are scoped to baseline4. Evaluation reuses existing data/student_eval and restricts GPU selection to baseline4's allocation (candidate 0,7).
- GPU preflight: node has 8 H200 GPUs, all with existing workloads. A literal six-GPU-per-experiment layout is unavailable concurrently. Actual trainer supports packing all six teachers on one H200 and student+replica on another (as verified in B3); GPUs 0 and 7 each have ~120 GiB free and could accommodate that layout without using B3 GPUs 3/4. Availability must be rechecked before any launch. No other process stopped, moved or modified.
- Storage blocker: /mnt/md0 has ~256.4 GiB free, needed by baseline3's checkpoint plan. Two unchanged checkpoint plans cannot fit; the 50 GiB cushion does not resolve both plans. /mnt/fs1 has ~113 TiB free, but no unambiguous user storage directory was found. Asked user for a baseline4 checkpoint path. Do not create data in another user's directory or consume baseline3's reserved space.
- Current status: AWAITING_CHECKPOINT_STORAGE. Smoke 0/64; full 0/16,054. No baseline4 training/inference launched. Cushion untouched.
- Required sequence after storage is specified and GPU capacity reverified: update progress -> 64-prompt smoke -> full run in tmux baseline4 -> paired trained/base eval on all five composite benchmarks -> trained>=base on >=2/5 -> baseline4/results.json + results_summary.md -> final progress -> stop. Baseline3 continues independently.

- **2026-11-09T02:36:02+05:30 — TRAINING_RUNNING**: Independent B3 verification during B4 preflight: 84/16054 prompts; 5 optimizer updates; recorded telemetry finite. Existing tmux baseline3 and GPUs 4,3 unchanged. B4 has not launched; awaiting separate checkpoint storage.

- **2026-11-09T02:36:02+05:30 — AWAITING_CHECKPOINT_STORAGE**: Prepared and syntax-checked separate B4 automation; confirmed uniform weights 1/6 across all six teachers and domains. No training/inference launched. Candidate GPUs 0,7 require recheck; GPUs 3,4 reserved for B3. Need user-specified separate checkpoint storage on /mnt/fs1; local disk is budgeted for B3. Cushion and other processes untouched.

- User selected /mnt/fs1 for baseline4 checkpoints and explicitly instructed that this important storage fact must never be deleted from progress.md in future. Added a prominent permanent note near the top, with a stable DO_NOT_REMOVE marker.
- Storage setup attempted only in a new dedicated namespace: mkdir -p /mnt/fs1/ajay/MTP1_experiment/baseline4/checkpoints returned Permission denied. sudo -n reports that a password is required. No shared-mount files or existing processes changed. The only top-level directory owned by local UID 1031 is named /mnt/fs1/samarth-pradhan; its name does not unambiguously identify it as the user's allocation, so did not create files there. Asked user to identify the allocated writable path.
- Baseline4 remains unlaunched pending a writable /mnt/fs1 path. Candidate GPUs 0/7 still have ~120 GiB free at recheck; baseline3 retains 3/4. Recheck immediately before any eventual smoke launch.

- **2026-11-09T02:37:31+05:30 — AWAITING_WRITABLE_FS1_PATH**: User selected /mnt/fs1; permanent DO_NOT_REMOVE storage note recorded near top of progress.md. Creation of /mnt/fs1/ajay denied by filesystem permissions; sudo requires password. Awaiting allocated writable path; no B4 smoke/full/eval launched. Prepared configuration is uniform 1/6 over all six teachers. B3 and all other processes untouched.

- **2026-11-09T02:37:31+05:30 — TRAINING_RUNNING**: Independent B3 check: 92/16054 prompts, 5 optimizer steps; latest telemetry finite. B3 tmux, GPUs 4/3, checkpoints and pipeline unchanged while B4 awaits a writable /mnt/fs1 path. Permanent baseline4 storage note preserved.


## Baseline4 local-space plan (supersedes pending /mnt/fs1 setup)

- User redirected the task to local user space. Inventory written to baseline4/local_storage_inventory.md; exact size proof in baseline4/storage_plan.json. Earlier /mnt/fs1 request and its permission failure remain permanently recorded above.
- Baseline3 checkpoint policy remains unchanged. Baseline4 uses a process-local wrapper around the same trainer: latest complete optimizer resume checkpoint every 500 prompts plus final model; extra milestone/time-based rolling copies disabled. Smoke saves one optimizer resume checkpoint at prompt 64. Requested learning/generation settings, teacher weights and fixes A/B/C are unchanged; no shared trainer source modified.
- Exact conservative concurrent bound: B3 198.844 GiB (three resume states during atomic save, three previous milestones, two rolling checkpoints); B4 85.174 GiB (old+new resume during atomic save); 20 GiB shared reserve; total 304.018 GiB. Other B3 save operations/final model have lower peaks because writes are sequential. This refines the earlier 251 GiB single-run bound using the actual checkpoint cadence and measured optimizer file size.
- Current free is 256.399 GiB; releasing only the previously authorized 50 GiB cushion yields ~306.399 GiB, sufficient for that bound. All teacher models, student init files, HF cache, data and existing results remain intact.
- New B4 preflight accounts for B3's remaining checkpoint growth on the shared disk, refuses use of GPUs 3/4, and checks GPU memory again. No B4 launch until these gates pass.

- **2026-11-09T02:55:58.109449+05:30 — LOCAL_STORAGE_READY**: Released only the user-authorized 50 GiB cushion because two local runs require it under compact B4 retention. Free space after release: 306.398 GiB; combined bound including 20 GiB reserve: 304.018 GiB. No model, HF cache, data, logs, or running checkpoint deleted. B3 trainer/GPU allocation/retention unchanged; progress writers now use a shared file lock to preserve independent updates.

- **2026-11-09T02:56:06+05:30 — READY_FOR_LOCAL_SMOKE**: User redirected to local project space. Permanent storage history retained. Authorized cushion released; combined compact B4 + unchanged B3 checkpoint budget passed with 20 GiB reserve. Candidate GPUs 0,7 pass free-memory checks and exclude B3 GPUs 3,4. Starting 64-prompt smoke; full pipeline remains gated on verification.

- **2026-11-09T02:56:14+05:30 — SMOKE_RUNNING**: Starting exactly 64 prompts from local SFT-warmup; isolated smoke checkpoints.

- **2026-11-09T03:02:26+05:30 — SMOKE_RUNNING**: Local-space smoke healthy: 20/64 prompts, 1 optimizer update(s); last measured gradient norm 2.265625; finite telemetry, no watchdog warnings. Physical GPUs 0/7 exclude B3 3/4. tmux baseline4 driver will start full pipeline ONLY after all 64 prompts and optimizer checkpoint verify clean. Compact checkpoint storage + unchanged B3 budget verified; 50 GiB cushion released under prior authorization. See baseline4/local_storage_inventory.md; permanent storage history preserved.

- **2026-11-09T03:02:27+05:30 — TRAINING_RUNNING**: Independent check after B4 local launch: 204/16054 prompts, 12 optimizer steps, latest metrics finite. Original trainer PID, GPUs 4/3, hyperparameters and checkpoint retention unchanged. B4 smoke is isolated on 0/7 with compact storage; shared 20 GiB budget reserve accounted for. Cushion has now been released as authorized for the parallel local-space plan.

- **2026-11-09T03:14:49+05:30 — SMOKE_PASSED**: 64 prompts verified; finite telemetry and complete optimizer resume state; full run may start from SFT-warmup.

- **2026-11-09T03:14:50+05:30 — SMOKE_SCRATCH_RELEASED**: Verified smoke optimizer/model checkpoints pruned before full run; smoke logs, telemetry and verification record retained. Cushion untouched.

- **2026-11-09T03:14:54+05:30 — TRAINING_RUNNING**: Full epoch from SFT-warmup; no smoke resume; lr=5e-6 and watchdog_streak=100.

- **2026-11-09T11:17:01+05:30 — TRAINING_RUNNING**: Live verification: 3748/16054 prompts (23.3%), 229 optimizer updates. Recent telemetry finite. 5 gradient-threshold skips recorded so far; no traceback or watchdog abort. Latest complete resume checkpoint verified: baseline3/checkpoints/phase2/hard_routing_label_async/resume/e1_p0003500. Existing GPU allocation and training process unchanged.

- **2026-11-09T11:17:01+05:30 — TRAINING_RUNNING**: Live verification: 2772/16054 prompts (17.3%), 170 optimizer updates. Recent telemetry finite. 3 gradient-threshold skips recorded so far; no traceback or watchdog abort. Latest complete resume checkpoint verified: baseline4/checkpoints/phase2/uniform_async/resume/e1_p0002500. Existing GPU allocation and training process unchanged.

- **2026-11-09T17:52:39+05:30 — TRAINING_RUNNING**: Health review 2026-11-09T17:52:37+05:30: 6104/16054 prompts (38.0%), 370 optimizer updates; latest 500 prompts finite, max gradient norm 95.0, 0 threshold skips in that window. Historical gradient skips=11; no fatal/nonfinite/checkpoint-save errors. Latest complete resume e1_p0006000 shard headers verified. Disk currently within concurrent-growth budget; teacher GPUs have only about 6-7 GiB free due to shared load, so retain monitoring. Training parameters and processes unchanged.

- **2026-11-09T17:52:39+05:30 — TRAINING_RUNNING**: Health review 2026-11-09T17:52:37+05:30: 4788/16054 prompts (29.8%), 295 optimizer updates; latest 500 prompts finite, max gradient norm 29.75, 0 threshold skips in that window. Historical gradient skips=4; no fatal/nonfinite/checkpoint-save errors. Latest complete resume e1_p0004500 shard headers verified. Disk currently within concurrent-growth budget; teacher GPUs have only about 6-7 GiB free due to shared load, so retain monitoring. Training parameters and processes unchanged.

- **2026-11-09T17:54+05:30 — ETA estimate (training only)**: Based on recent 1/2/4-hour measured throughput, B3 remaining ~20–28 h (Nov 10, ~14:20–22:00 IST; 2-hour point estimate ~21:00 IST); B4 remaining ~41–45 h (Nov 11, ~11:15–15:00 IST; 2-hour point estimate ~14:45 IST). Estimates are conditional on recent shared-GPU throughput, not guarantees. Automatic five-benchmark evaluation, checkpoint finalization, result writing and final status follow training; their time is not included. No run configuration or process changed.

- **2026-11-09T18:12+05:30 — Throughput explanation verified from code and telemetry**: Training rollout engine is Hugging Face Transformers model.generate(), not vLLM. Existing evaluation scripts use vLLM. Generation batches contain 4 prompts; teacher scoring and student backward run one prompt at a time; 16 prompts accumulate per optimizer update. Uniform scores all six teachers sequentially per prompt; label routing selects one. Last-hour averages: B3 generation stage ~28.0 s/4 prompts vs scoring/update ~3.35 s; B4 ~49.6 s vs ~6.21 s. Stages overlap; do not add those times or queue-wait times as independent costs. B4 ~55% of prompts reach the 1024-token cap, versus B3 ~23%; generation is the dominant measured stage. Existing HF code retains full vocabulary scores and computes behavior token logprobs after generation. Shared GPU load and checkpoint writes add overhead. No training code, config or running process changed by this inspection.

- **2026-11-09T18:22+05:30 — Mid-run optimization feasibility review**: Documented in baseline_optimization_review.md. vLLM rollout integration may improve the dominant generation stage, but no speed multiplier is measured. Live replacement is not supported; current async checkpoints omit EMA/partial-gradient/in-flight-rollout state and the loader does not restore saved RNG states. Existing checkpoints cannot guarantee identical continuation. Matching vLLM processed sampling logprobs, weight synchronization, stop rules, batch loss semantics, memory and explicit resume orchestration is required before any change. Both running jobs remain unchanged; no GPU benchmark, restart, new training launch or package upgrade performed.

- **2026-11-10T00:17:22+05:30 — TRAINING_RUNNING**: Live status check: 9000/16054 prompts (56.1%), 551 optimizer updates. Original training PID alive and tmux session present; telemetry updated within the last minute. Running configuration and processes unchanged, as requested; automatic evaluation remains pending training completion.

- **2026-11-10T00:17:22+05:30 — TRAINING_RUNNING**: Live status check: 6840/16054 prompts (42.6%), 423 optimizer updates. Original training PID alive and tmux session present; telemetry updated within the last minute. Running configuration and processes unchanged, as requested; automatic evaluation remains pending training completion.

- **2026-11-10T10:51:15+05:30 — TRAINING_COMPLETED**: Full epoch and final model verified; beginning all five composite benchmarks with paired base evaluations.

- **2026-11-10T10:51:16+05:30 — EVALUATING**: Starting mathif: trained and base, existing data only.

- **2026-11-10T10:51:52+05:30 — EVALUATION_FAILED**: Pipeline exit 1 at EVALUATION. Stopped; no automatic retry or further launches. See baseline3/logs/pipeline.log.

- **2026-11-10T17:47:43+05:30 — TRAINING_RUNNING**: Live status check: 16054/16054 prompts (100.0%), 992 optimizer updates; telemetry age 25010s. Trainer/process check performed.

- **2026-11-10T17:47:43+05:30 — TRAINING_RUNNING**: Live status check: 15428/16054 prompts (96.1%), 960 optimizer updates; telemetry age 3s. Trainer/process check performed.

- **2026-11-10T17:48:04+05:30 — EVALUATION_FAILED**: Training completed successfully: 16054/16054 prompts, 992 optimizer updates, final model saved. Automatic evaluation started but stopped after MathIF trained evaluation because no GPU had sufficient free memory for the next evaluation process; pipeline exited without retry. Results for all five benchmarks are not available yet. See logs/pipeline.log. No training process remains.

- **2026-11-10T17:48:04+05:30 — TRAINING_RUNNING**: Live status check 2026-11-10T17:47 IST: 15428/16054 prompts (96.1%), 960 optimizer updates; latest telemetry updated within seconds and numeric metrics are finite. Trainer PID 4119853 and tmux baseline4 are alive. No restart or configuration change.

- **2026-11-10T17:52:34+05:30 — EVALUATION_FAILED**: GPU availability check 2026-11-10 17:49 IST: training remains complete (16054/16054, 992 updates). The trained MathIF evaluation completed on GPU 4, then the five-benchmark pipeline stopped when its next evaluation could not find adequate free memory on its allowed evaluation GPUs; no automatic retry. No new GPU currently appears idle/available for the remaining evaluation. Full results are pending.

- **2026-11-10T17:52:34+05:30 — TRAINING_RUNNING**: GPU availability check 2026-11-10 17:49 IST: baseline4 trainer remains on GPUs 0 (student) and 7 (teachers). Last verified training telemetry at 17:47 was 15428/16054 prompts (96.1%), 960 updates; trainer PID 4119853 and tmux baseline4 were alive. Other GPUs show active workloads; GPUs 1, 4 and 6 report 100% utilization despite some free memory, so no GPU appears available for another experiment. No process/configuration changes.

- **2026-11-10T18:35:31+05:30 — UTILITY_ROUTING_PREPARATION**: Utility trainer and Tier 0/1/2/3 launchers were prepared and passed their CPU/shell/Python selftests. No utility tier has launched. Baseline 3 final weights passed full verification; only its resume/rolling checkpoints were deleted under the user's authorization, reclaiming 172 GiB. Baseline 4 remains active; its final model is not yet available for verification. The requested same-pane handoff cannot be safely appended because the live tmux pane runs a non-interactive pipeline through five evaluations and then exits; asked user whether to auto-start in a fresh session after that pipeline or stop before tiers. Permanent `/mnt/fs1` storage note above remains unchanged.
- **2026-11-10T18:42:21+05:30 — UTILITY_HANDOFF_QUEUED**: User selected automatic startup after the full Baseline 4 pipeline. A watcher monitors the live wrapper; after it exits, the watcher verifies the final model, removes only authorized Baseline 4 non-final checkpoints, and starts the tier chain in a fresh tmux session. B4 remains healthy at 15932/16054 prompts; no process changes. Tier 3 can recover missing Baseline 4 benchmark results using the verified final and existing test data.
- **2026-11-10T18:55:37+05:30 — UTILITY_SANITY_STOPPED**: Baseline 4 training completed at 16054/16054 (999 steps) and its final model was verified. Its existing evaluation pipeline stopped before MathIF because no allocated GPU had enough free memory. After the approved B4 non-final checkpoint cleanup, the utility handoff started Tier 0/1; Tier 0 hit GPU 0 CUDA OOM (4 MiB free) during synthetic teacher SFT and Tier 1 produced no result during initialization under GPU memory pressure. No Gamma/utility pass criteria were measured. Tier 2/3 were not launched under the stop-on-failure rule; no other process was touched.

- **2026-11-10T18:53:14+05:30 — TRAINING_COMPLETED**: Full epoch and final model verified; beginning all five composite benchmarks with paired base evaluations.

- **2026-11-10T18:53:14+05:30 — EVALUATING**: Starting mathif: trained and base, existing data only.

- **2026-11-10T18:53:15+05:30 — EVALUATION_FAILED**: Pipeline exit 1 at EVALUATION. Stopped; no automatic retry or further launches. See baseline4/logs/pipeline.log.
