# Full read-only audit — SCAR paper-run Steps 2-6
_Written 2026-12-16; conducted while the acquirer spin-waits with queue narrowed to `pi0_smoke` only._

**Scope:** `scripts/opd_train_scar.py` (edited files only), `scar_phase0/paper_run/scripts/{train_scar_paper,eval_all}.py`, `scar_phase0/paper_run/{gpu_acquire,run_matrix}.sh`, `scar_phase0/paper_run/pre_declaration.md`. Read-only; no edits applied. Every FAIL has a proposed-patch dumped under `scar_phase0/snapshots/2026-12-16/audit/`.

**Summary:** 7 PASS / 11 FAIL / 2 NEEDS-DECISION across ~30 sub-checks. Of the FAILs, **four are blocking** for a trustworthy run (2-h missing budget/kl_history update; 2-i missing validation pass; 1-a language_carry Phase-2 gap; 5-b holder kill-then-allocate race) — the rest are correctness/robustness bugs that should be fixed before seed launch but are not individually fatal.

**Independent of this audit, Flag 3 (T_gen routing under B4) is still pending user sign-off and takes precedence over patching.**

---

## §1 — `scripts/opd_train_scar.py` (10 primitives + 11 rivals)

| Check | Verdict | Note |
|---|---|---|
| 1-a `language_carry` extended to bengali/tamil/telugu | **FAIL** | hard-coded `if skill != "hindi": return A_db` at lines 1136-1138; Phase-2 skills silently drop eq. (8) carry |
| 1-b No silent edits to 10 paper primitives vs post-paper-scale snapshot | PASS | `diff` shows only additive rival extensions + `_rival_format` fallback |
| 1-c `calibrate_and_weight` eq. (10) tri-case sums to 1 | PASS | all three branches normalise over \|R_x\| |
| 1-d μ_k keyed by skill (not teacher) | PASS | paper eq. (9) keys attribution per-skill even when teachers are shared |
| 1-e PoE weight-sum per teacher recovered from skill-level w_s | PASS | eq. (2) naturally collapses shared-teacher contributions |
| 1-f 11 rivals in `_RIVAL_FN` | PASS | 3 original + 8 new; `_rival_format` has Phase-2 fallback path |
| 1-g PATCH A deterministic | PASS | sha256 per-row + fixed-order write |
| 1-h PATCH B schema_version=1; round-trip exact | PASS | smoke-1 round-trip verified |

**FAIL 1-a** — patch dumped to `snapshots/2026-12-16/audit/opd_train_scar.language_carry.patch_proposal`

## §2 — `scar_phase0/paper_run/scripts/train_scar_paper.py`

| Check | Verdict | Note |
|---|---|---|
| 2-a `bnb.AdamW8bit` primary + fp32 fallback | PASS | line 551 |
| 2-b No teacher param ends with `requires_grad=True` | PASS | `p.requires_grad_(False)` in loader, no train-time unfreeze |
| 2-c fix-A clamp (`eos_token_id=list(STOP_TOKEN_IDS)`) on every `generate()` | PASS | 3 call sites; all have it |
| 2-d Resume state includes all stipulated seven items (student, optim, scheduler, RNG torch/cuda/python/numpy, μ_k, kl_history, S_k buffer) | **FAIL** | numpy RNG state not saved; no scheduler (acceptable — none defined); line 769-781 saves 6 of 7 |
| 2-e Resume picks NEWEST ckpt (not alphabetic first) | **FAIL** | resume via `latest.pt` symlink correctly points at newest ✓; but pruning at line 788 uses `sorted(glob("p*.pt"))[:-keep_ckpts]` — zero-pad `p0010000.pt` lex-sorts BEFORE `p0009999.pt` (first-differing char `1` < `9`), so middle-aged files get pruned instead of oldest. For keep_ckpts=2 with 3 files, this deletes the middle age rather than the oldest. Non-fatal (resume still works via symlink) but wrong semantics. |
| 2-f OOM fallback halves rollout once then crashes | PASS | `tried_halved` flag; second OOM raises |
| 2-g Pre-clip gnorm captured BEFORE `clip_grad_norm_`'s real clip | PASS | line 723 `max_norm=float("inf")` returns norm without clipping, then line 742 does real clip |
| 2-h `skill_budget()` invoked + `kl_history` appended every step | **FAIL** | `skill_budget` is NEVER called anywhere in this file (only a comment at line 445); `kl_history` is initialised at line 593 and loaded/saved but NEVER APPENDED during training. `budget_refresh_every=50` is dead config. Paper eqs. 11-14 dormant. Budget-weighted prompt sampling absent — uniform `rng.shuffle(idxs)` at line 627. |
| 2-i Validation microbatch actually consumed | **FAIL** | `build_val_subset` is called at line 588 but `val_subset` is never read elsewhere; `val_every=100` dead config; eq. 14 velocity source V_k never computed. |
| 2-j `student.load_state_dict(..., strict=False)` on resume | **FAIL** (nit) | `strict=False` at line 605 silently tolerates missing/extra keys; should be `strict=True` for an exact resume. |
| 2-k Smoke-2 report acknowledges stand-in collapses per-teacher CE | PASS | explicit `note` field; `all_six_scored + all_six_finite` instead of `distinct_count ≥ 2` |

**FAILs 2-d, 2-e, 2-h, 2-i, 2-j** — patches dumped to `snapshots/2026-12-16/audit/train_scar_paper.{numpy_rng,ckpt_prune,skill_budget_kl,validation,strict_resume}.patch_proposal`

## §3 — `scar_phase0/paper_run/scripts/eval_all.py`

| Check | Verdict | Note |
|---|---|---|
| 3-a Every `SamplingParams(...)` has `stop_token_ids=[151645, 151643]` | PASS | single SamplingParams at line 425; both ids present |
| 3-b `verify_scorer_fingerprint` raises on drift | PASS | `RuntimeError` on sha mismatch; `expected = 3af57b04…` matches on-disk |
| 3-c Eval loads `ckpt/final` (not base) when seed job runs | PASS | `run_matrix.sh` line 140 passes `--ckpt $SEED_DIR/ckpt/final` |
| 3-d No train-eval dedup collisions (row_hash check) | **NEEDS-DECISION** | `load_gsm8k_hi` returns `row_hash=None` for every row (line 257). The Phase-0 holdout was constructed to be disjoint from D5, but without row_hash in the eval row the trainer-set-vs-eval-set dedup cannot be verified in this script. Not a bug per se, but un-auditable. |
| 3-e Greedy determinism across two runs | PASS | `temperature=0.0, top_p=1.0, n=1` — vLLM greedy is deterministic under same engine/model dir |
| 3-f `_per_item_binary_if` returns 0 for unverifiable rows | **FAIL** (semantic) | lines 338-344: `v is not True ⇒ 0`. But `score_if` excludes unverifiable rows from its denominator; the two numbers will not match. `accuracy` reported from `score_if["score"]` is on the verifiable subset; `sum(per_item_pass)/n` includes unverifiable as fails. This will confuse downstream analysis. |
| 3-g D6 composite code-domain always scores 0 | **FAIL** (important) | line 382 `passes.append(("code", 0))  # code requires execution sandbox`. The acceptance criterion in §7 of pre_declaration includes D6 joint_success as the primary metric; code-domain rows will deterministically fail and depress the metric. Either exclude code from D6 joint_success, or wire a sandbox before launch. |
| 3-h GSM8K-Hi dual-score reported as `accuracy = math_score` only | **FAIL** (nit) | `result["score"]` is `result_math["score"]`. The `language_score` is retained in `metadata` but not surfaced in `accuracy`. Pre-declaration §8 says "dual: score_math + score_language"; consumers should know `accuracy` is the math side only. |
| 3-i `load_gsm8k_hi` yields `row_hash=None` | **FAIL** (nit) | see 3-d |
| 3-j vLLM engine released after each benchmark | PASS | `del llm; gc.collect(); torch.cuda.empty_cache()` at line 434-437 |

**FAILs 3-f, 3-g, 3-h, 3-i** — patches dumped to `snapshots/2026-12-16/audit/eval_all.{if_per_item_consistency,d6_code_skip,gsm8k_hi_joint,gsm8k_hi_row_hash}.patch_proposal`

## §4 — `scar_phase0/paper_run/gpu_acquire.sh`

| Check | Verdict | Note |
|---|---|---|
| 4-a 30 s poll + skip GPU 5 + 500 MiB threshold + uuid→idx mapping | PASS | lines 66-91 |
| 4-b Holder launched before `run_matrix` dispatch | **FAIL** (nit) | Holder is spawned at 96-104 and `run_matrix.sh` dispatched at 112 without waiting for the `holder_ready` stdout sentinel the python prints at line 100. If the holder's `torch.zeros(2**29, device='cuda')` races with another process, the holder could OOM or fail silently before `run_matrix` begins; `release_holder` would then be a no-op and the trainer launches without protection. |
| 4-c SIGTERM propagation via process-group kill (`pkill -TERM -g $$`) | PASS | trap line 45; stop recipe in header matches |
| 4-d First-idle-poll race between `memory.used < 500 MiB` and holder allocation | **FAIL** (nit) | Any 30s poll window is a race. Realistically minimised by immediately spawning the holder (sub-second after the decision), but not eliminated. Acceptable for a 3-seed run but should be called out. |

**FAIL 4-b** — patch dumped to `snapshots/2026-12-16/audit/gpu_acquire.holder_ready_sentinel.patch_proposal`

## §5 — `scar_phase0/paper_run/run_matrix.sh`

| Check | Verdict | Note |
|---|---|---|
| 5-a `flock -x 9` on `.queue.lock` for both pop_job and ALL_SEEDS_DONE write | PASS | lines 65-72 and 154-162 |
| 5-b Holder released only AFTER trainer python has actually allocated on GPU | **FAIL (blocking)** | `release_holder` is called at line 94 (pi0 path) and line 122 (seed path) **before** launching the real job. The 2 GiB reservation is dropped, then the trainer starts — which takes 30–90 s of HF `from_pretrained` + CUDA kernel compile before first allocation. Another process can race in during that window, defeating the entire holder mechanism. Should be: spawn trainer background → poll `nvidia-smi` for our pid in compute-apps on `$GPU` → then release_holder. |
| 5-c Each seed writes to unique `scar_seed_${SEED}/` | PASS | line 119; FAIL sentinel includes seed for audit |

**FAIL 5-b** — patch dumped to `snapshots/2026-12-16/audit/run_matrix.allocate_then_release.patch_proposal`

## §6 — `scar_phase0/paper_run/pre_declaration.md`

| Check | Verdict | Note |
|---|---|---|
| 6-a OOM risk, T_gen reconsideration, memory budget acknowledged | PASS | §6 explicit ≈158 GB / 141 GB budget shortfall, known risk, mitigation plan documented |
| 6-b All signed-off config values match code | **FAIL** (nit) | `budget_refresh_every: 50 steps` and `val_every: 100 steps` are declared in §4 but **not consumed** by the trainer (see FAILs 2-h, 2-i). Documentation claims features the code does not implement. Either rip out the dead config lines or add the eqs. 11-14 budget pass (preferred). |
| 6-c Flag 3 (T_gen routing) — §3 "T_gen not routed" versus Phase-2 B4 code | **NEEDS-DECISION** | `scripts/opd_train.py` lines 101, 111-112, 221-223 confirm B4 uniform = `{t: 1/6 for t in 6 teachers including T_gen}`. Pre-declaration §3 "T_gen loaded + scored but not routed" is INCONSISTENT with B4. Awaiting user adjudication: (A) accept T_gen as reference-only (Phase-2 baseline comparability becomes weaker); or (B) route T_gen as 6th PoE participant with a 12th "gen" skill + rival ("unrelated-skill prompt substitution"). This touches `SKILL_TO_TEACHER`, `_RIVAL_FN`, and `b_min` (12 × 0.05 = 0.60 ⇔ `b_max`, becomes tight). |

**FAIL 6-b** will self-resolve once FAIL 2-h / 2-i patches land. **NEEDS-DECISION 6-c** is Flag 3 and blocks seed launch regardless.

---

## Patch dump inventory (`scar_phase0/snapshots/2026-12-16/audit/`)

| File | FAILs it addresses |
|---|---|
| `opd_train_scar.language_carry.patch_proposal` | 1-a |
| `train_scar_paper.numpy_rng.patch_proposal` | 2-d |
| `train_scar_paper.ckpt_prune.patch_proposal` | 2-e |
| `train_scar_paper.skill_budget_kl.patch_proposal` | 2-h |
| `train_scar_paper.validation.patch_proposal` | 2-i |
| `train_scar_paper.strict_resume.patch_proposal` | 2-j |
| `eval_all.if_per_item_consistency.patch_proposal` | 3-f |
| `eval_all.d6_code_skip.patch_proposal` | 3-g |
| `eval_all.gsm8k_hi_joint.patch_proposal` | 3-h |
| `eval_all.gsm8k_hi_row_hash.patch_proposal` | 3-i |
| `gpu_acquire.holder_ready_sentinel.patch_proposal` | 4-b |
| `run_matrix.allocate_then_release.patch_proposal` | 5-b |

## Recommended order of operations

1. **Flag 3 (T_gen)** — user sign-off; blocks everything.
2. **2-h, 2-i** — paper eqs. 11-14 dormant / validation unused; largest correctness gap.
3. **1-a** — Phase-2 language carry; correctness, but low-amplitude signal on a bf16 run.
4. **5-b, 4-b** — ops reliability.
5. **3-f, 3-g, 3-h, 3-i** — eval-side; can be patched between train-end and eval-start if needed.
6. **2-d, 2-e, 2-j, 6-b** — hygiene.
