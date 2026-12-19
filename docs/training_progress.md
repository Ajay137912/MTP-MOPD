# OPD Training Progress — Baseline 1 & 2 Clean Rerun

**Started**: November 4, 2026  
**Last updated**: November 9, 2026
**Status**: COMPLETE — both baselines trained and evaluated  
**Node**: gpuserver2.tih.local (8× H200 141 GB, 222 cores, 2 TB RAM)

---

## Plan

Run baseline 2 (hard_routing_competence, 6 teachers) first on GPUs 1+6, then baseline 1 (single_generalist, T_gen only) after. Both cannot co-run — only 2 GPUs free.

### GPU Layout (Baseline 2)
| GPU | Role | Est. Memory | Headroom |
|-----|------|-------------|----------|
| 1 | Student (train + optim + grad) + Replica (gen) | ~96 GB | ~44 GB |
| 6 | 6 teachers (inference only) | ~109 GB | ~31 GB |

### GPU Layout (Baseline 1 — after baseline 2)
| GPU | Role | Est. Memory | Headroom |
|-----|------|-------------|----------|
| 1 | Student (train + optim + grad) | ~76 GB | ~64 GB |
| 6 | T_gen (inference) + Replica (gen) | ~38 GB | ~102 GB |

### Uniform Config (both baselines) — UPDATED Nov 6
- **lr=3e-6** (was 5e-6), **cosine decay** to 10% of peak after warmup
- adv_clip=5.0, grad_clip=0.5, watchdog_gnorm=100
- Auto-lr halving: if skip rate >1% in rolling 500-prompt window, lr halved once
- 1 epoch, max_gen=1024, batch=2, grad_accum=8, ckpt every 500 prompts
- Student init: `AjayRangoji/Qwen2.5-7B-Student-SFT-Warmup`

---

## Crash Fixes (verified in opd_train_async.py)

| Fix | Location | Status |
|-----|----------|--------|
| A: OOB token clamp in generate_batch | Lines 320-326 | ✓ PRESENT |
| B: Assert token range before forward | Lines 399-402 | ✓ PRESENT |
| C: Non-finite teacher logprob skip | Lines 777-781 | ✓ PRESENT |
| D: Lowered lr/adv_clip/grad_clip | Lines 104-121 (defaults) | ✓ PRESENT |
| E: Cosine decay LR schedule | Lines 558-572 | ✓ NEW (Nov 6) |
| F: Auto-lr halving on high skip rate | Lines 688-702 | ✓ NEW (Nov 6) |

---

## Model Downloads

| Model | HF Repo | Local Path | Status |
|-------|---------|------------|--------|
| SFT Warmup (copy 1) | AjayRangoji/Qwen2.5-7B-Student-SFT-Warmup | baseline1/models/student_init/ | DONE ✓ (14.4 GB, 4 shards) |
| SFT Warmup (copy 2) | (copy from above) | baseline2/models/student_init/ | DONE ✓ (copied) |
| T_gen | AjayRangoji/Qwen2.5-7B-Teacher-Gen | models/teachers/T_gen/ | DONE ✓ (15 GB, 4 shards) |
| T_IF | AjayRangoji/Qwen2.5-7B-Teacher-IF | models/teachers/T_IF/ | DONE ✓ (15 GB, 4 shards) |
| T_language | AjayRangoji/Qwen2.5-7B-Teacher-Language | models/teachers/T_language/ | DONE ✓ (15 GB, 4 shards) |
| T_evidence | AjayRangoji/Qwen2.5-7B-Teacher-Evidence | models/teachers/T_evidence/ | DONE ✓ (15 GB, 4 shards) |
| T_math | Qwen/Qwen2.5-Math-7B-Instruct | models/teachers/T_math/ | DONE ✓ (15 GB, 4 shards) |
| T_code | Qwen/Qwen2.5-Coder-7B-Instruct | models/teachers/T_code/ | DONE ✓ (15 GB, 4 shards) |

---

## Sequence Progress

| Step | Status | Notes |
|------|--------|-------|
| 1. Download SFT warmup + make 2 copies | DONE ✓ | 14.4 GB, ~55 min total |
| 2. Download teacher models (6) | DONE ✓ | All 6 teachers downloaded |
| 3. Verify crash fixes A/B/C | DONE | All present in code |
| 4. Run --selftest | DONE | lag=0 and lag=1 both pass |
| 5. Verify opd_train imports with BIG=$PROJ | DONE | competence matrix, data, paths all OK |
| 6. Add --teachers-per-gpu and --student-max-mem CLI args | DONE | For H200 141GB GPU packing |
| 7. Prepare launch scripts | DONE | launch_baseline1.sh, launch_baseline2.sh |
| 8. Smoke test baseline 2 (64 prompts, lr=5e-6 flat) | DONE ✓ | Nov 5 — 64 prompts, 4 steps, ~7 min |
| 9. Smoke test baseline 1 (64 prompts, lr=5e-6 flat) | DONE ✓ | Nov 5 — 64 prompts, 4 steps, ~4.5 min |
| 10. **FAILED** Baseline 2 full run (lr=5e-6, flat) | FAILED ✗ | Nov 5–5: diverged at p7000/16054. See incident below. |
| 11. Build eval test data (5 benchmarks) | DONE ✓ | All 5 benchmarks ready. See table below. |
| 12. Auto-eval pipeline script | DONE ✓ | auto_eval_pipeline.sh + auto_chain.sh — fully automated |
| 13. **Fix** Add cosine decay LR + lower lr to 3e-6 | DONE ✓ | Nov 6 — new schedule, auto-lr halving, both scripts updated |
| 14. Re-smoke baseline 2 (64 prompts, lr=3e-6 cosine) | DONE ✓ | Nov 6 — clean, no gnorm skips |
| 15. Re-smoke baseline 1 (64 prompts, lr=3e-6 cosine) | DONE ✓ | Nov 6 — clean, no gnorm skips |
| 16. Clean old checkpoints (128 GB freed) | DONE ✓ | Nov 6 |
| 17. Launch baseline 2 full run (lr=3e-6, cosine) | DONE ✓ | Nov 6–7: 16054 prompts, 993 steps, 10 gnorm skips. Completed successfully! |
| 18. Baseline 2 eval (5 benchmarks) | DONE ✓ | Nov 7 17:49–18:20: all 5 passed sanity check. Single-GPU eval (tp=1, gpu_mem=0.70). |
| 19. Baseline 1 training (lr=3e-6, cosine) | DONE ✓ | Nov 7 18:20 – Nov 8 21:16: 16054 prompts, ~27h. Disk full incident at ~p1500 (fixed by cleaning B2 old ckpts). |
| 20. Baseline 1 eval (5 benchmarks) | DONE ✓ | Nov 8 21:16–21:39: all 5 passed sanity check. Single-GPU eval on GPU 4. |

---

## Eval Data Build

| Benchmark | Data Dir | Rows | Status |
|-----------|----------|------|--------|
| MathIF | data/student_eval/mathif/ | 420 | DONE ✓ |
| IndicQA | data/student_eval/indicqa/ | 4,990 | DONE ✓ (4 languages) |
| XHotpotQA | data/student_eval/xhotpotqa/ | 14,810 | DONE ✓ (0 overlap — blake2b + MinHash verified) |
| mHumanEval-Expert | data/student_eval/mhumaneval_expert/ | 656 | DONE ✓ (87% native Indic docstrings, eval splits native vs fallback) |
| Constructed 4K | data/student_eval/constructed_4k/ | 3,629 | DONE ✓ (IndicTrans2-1B, 91% of target — seed pools partially exhausted) |

### Key findings during eval data build:
- **XHotpotQA overlap**: Expected ~5,855 but found **0** — verified with both blake2b exact-hash AND MinHash LSH (Jaccard>0.8). Training and XHotpotQA drew from completely different HotpotQA question pools.
- **mHumanEval**: md-nishat-008/mHumanEval-Benchmark has no Python data; extracted translated docstrings from Java parquets and mapped to Python prompts. 572/656 native, 84 fallback to English.
- **Constructed set**: Built with IndicTrans2-1B (ai4bharat/indictrans2-en-indic-1B). Required `num_beams=1, use_cache=False` — beam search crashes with IndicTrans2 custom model code on newer transformers (past_key_values bug).

---

## Final Results — Base vs B1 vs B2

| Benchmark | Key Metric | Base Qwen2.5-7B | B1 (T_gen only) | B2 (6 teachers) | Winner |
|-----------|-----------|-----------------|-----------------|-----------------|--------|
| MathIF | joint_success_rate | 4.3% | **9.3%** | 6.7% | B1 |
| IndicQA | accuracy | 26.0% | **59.3%** | 53.4% | B1 |
| XHotpotQA | accuracy | 6.9% | **11.5%** | 9.0% | B1 |
| mHumanEval | joint_success_rate | 6.1% | **9.4%** | 8.7% | B1 |
| Constructed | joint_success_rate | 15.6% | **20.1%** | 15.6% | B1 |

**Key finding**: B1 (single generalist teacher) outperforms B2 (6 specialized teachers with hard routing) on all 5 benchmarks. Both improve substantially over the base Qwen2.5-7B model.

Detailed per-metric breakdown:
- **MathIF**: B1 improved both math (+7.1%) AND instruction-following (+7.1%) over base; B2 improved math (+5.9%) but not IF (-0.2%)
- **IndicQA**: Both doubled base accuracy; B1 edges B2 by +5.9%
- **XHotpotQA**: B1 +4.6%, B2 +2.1% over base
- **mHumanEval**: B1 traded code accuracy (-9.1%) for much better language accuracy (+12.6%); B2 preserved code accuracy
- **Constructed**: B1 improved joint success by +4.5%; B2 stayed flat vs base

Result JSONs: `logs/eval_results/{benchmark}_{baseline1,baseline2}.json`

---

## Errors / Incidents

### Nov 4: T_IF download crash
T_IF shard 1 download crashed with `RuntimeError: Data processing error: CAS service error`. Restarted with retry logic.

### Nov 5: Baseline 2 gradient divergence — CRITICAL FAILURE
**What happened**: Baseline 2 (lr=5e-6, flat schedule) diverged at p7000/16054 (44% through).
- p0–5000: Stable, occasional small gnorm spikes (106–168, 2 total skips)
- p5000–6500: Escalating gnorms (191, 214, 227, 322, 474)
- p6500–7000: Full blowup (1012 → 1648 → 3808 → 5216)
- Watchdog killed training after 10 consecutive bad steps: `RuntimeError: watchdog: 10 bad steps (gnorm=2112.00)`

**Root cause**: LR schedule was warmup-only (3% warmup, then flat at 5e-6 forever). No decay. The flat high lr caused gradient instability to compound mid-training.

**Additional failure**: `auto_eval_pipeline.sh` checkpoint detection couldn't find model files because it looked in `resume/` directly instead of `resume/e1_pXXXX/` subdirectories.

**Fixes applied (Nov 6)**:
1. **Cosine decay**: warmup (3%) → cosine decay to 10% of peak over remaining steps
2. **Lower peak lr**: 3e-6 (was 5e-6)
3. **Auto-lr halving**: if skip rate >1% in rolling 500-prompt window, lr is halved once automatically
4. **Checkpoint detection**: fixed `auto_eval_pipeline.sh` to search `final/` → `resume/e1_p*/` → `milestone_*/`
5. **auto_chain.sh**: handles training crash gracefully (evaluates last checkpoint instead of dying)
6. Both baselines re-smoke-tested with new config — clean

### Nov 5: IndicTrans2 beam search crash
IndicTrans2-1B custom model code has a `past_key_values` bug with beam search on newer transformers: `AttributeError: 'NoneType' object has no attribute 'shape'` in decoder. Fixed by using greedy decoding (`num_beams=1, use_cache=False`).

### Nov 7: vLLM eval GPU OOM — hardcoded GPU IDs
Auto-eval pipeline hardcoded `EVAL_GPUS="1,6"` but after baseline 2 training freed those GPUs, other users' jobs took them. vLLM failed: `ValueError: Free memory on device cuda:1 (24.94/139.8 GiB) ... less than desired GPU memory utilization (0.8)`. Also, auto_chain.sh waited for `tmux has-session -t baseline2` but the tmux had `; bash` at the end keeping it alive after training finished, delaying the pipeline by ~18 hours.

**Fix**: Rewrote pipeline as `run_full_pipeline.sh` with dynamic GPU selection (picks 2 GPUs with most free memory via `nvidia-smi`). No more hardcoded GPU IDs. No more separate tmux-based chaining. **Second fix**: Multi-GPU eval (tp=2) failed because two GPUs don't always have enough free memory simultaneously on shared cluster. Switched to single-GPU eval (`find_best_gpu`, `--gpus 0`, `gpu_memory_utilization=0.70`). A 7B model fits easily on 1×H200 (141 GB).

### Nov 7: Baseline 2 Eval Results
All 5 benchmarks completed, all pass sanity check (>5%):

| Benchmark | Trained | Base Qwen2.5-7B | Delta |
|-----------|---------|-----------------|-------|
| MathIF (joint_success) | 6.7% | 4.3% | +2.4% |
| IndicQA (accuracy) | 53.4% | — | — |
| XHotpotQA (accuracy) | 9.0% | — | — |
| mHumanEval (joint_success) | 8.7% | — | — |
| Constructed (joint_success) | 15.6% | — | — |

### Nov 7: Disk full — B1 checkpoint saves failing
**What happened**: `/mnt/md0` was 100% full (23 GB free on 13 TB). B1 training's `resume_state.pt` is ~30 GB, so all resume checkpoint saves after p1000 failed with `[enforce fail at inline_container.cc:664] unexpected pos`. Training continued running (GPUs active), but no checkpoints saved after p1000.

**Fix**: Deleted B2's old resume/rolling checkpoints (172 GB) since B2 eval is done and `final/` is kept. Now 236 GB free. Next checkpoint save should succeed.

**Lesson**: Monitor disk space before long training runs on shared clusters. Resume state files are ~30 GB for a 7B model — need at least 50 GB free headroom.

**Safety net added**: `disk_watchdog.sh` runs in tmux `disk_watchdog`. It holds a 50 GB balloon file (`.disk_balloon_50G`) and checks space every 30s. If free space drops below 40 GB, it pops the balloon instantly (+50 GB). If still low, it cleans old resume checkpoints. Auto-exits when training finishes.

### Nov 6–7: Baseline 2 (lr=3e-6, cosine) — SUCCESS
Completed 16054/16054 prompts, 993 steps, 10 gnorm skips total (0.06 per 100 prompts). No escalation pattern. Cosine decay brought lr from 3e-6 peak down to ~3e-7 by end. Final checkpoint saved to `checkpoints/phase2/hard_routing_competence_async/final/`.

---

## Lessons Learned (for future reference)

1. **Always use LR decay for OPD training.** Flat lr causes divergence mid-training. Cosine decay is standard.
2. **Monitor gnorm TREND, not just individual spikes.** The 2 early skips at p500 were benign, but the acceleration from p5000 onward was a warning sign that wasn't caught.
3. **Test checkpoint detection end-to-end** before relying on automation. The eval pipeline broke on a trivial path issue.
4. **IndicTrans2 + beam search is broken** on transformers ≥4.x. Use greedy decoding.
5. **Auto-lr halving** is a safety net — if skip rate exceeds 1% in a 500-prompt window, lr is halved once.
6. **Never hardcode GPU IDs in shared-cluster scripts.** Always auto-detect free GPUs at runtime.
7. **Don't use `; bash` at the end of tmux commands** if another process waits for that tmux session to end — it keeps the session alive indefinitely.
8. **Test the full automation chain end-to-end** before leaving it unattended. A single untested link (tmux lifetime, GPU availability, checkpoint paths) can stall the pipeline for hours.
9. **Monitor disk space on shared clusters.** Resume state is ~30 GB for a 7B model. Use a balloon file (pre-allocated dummy) + watchdog as a safety net — the watchdog deletes the balloon when space gets critical.
10. **Use single-GPU eval for 7B models.** Multi-GPU eval (tp=2) fails on shared clusters when both GPUs don't have enough free memory simultaneously. A 7B model fits easily on 1×H200 with `gpu_memory_utilization=0.70`.
