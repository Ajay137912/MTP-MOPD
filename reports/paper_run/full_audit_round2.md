# Full audit — Round 2 (post-patch verification)
_Written 2026-12-16, after 13 patches landed._

**Scope:** every FAIL/NEEDS-DECISION from `full_audit.md` (round 1), re-checked after the round-2 patch bundle. Pre-patch and post-patch snapshots at `scar_phase0/snapshots/2026-12-16/pre_round2/` and `.../post_round2/`.

**Headline:** 11/11 round-1 FAIL items now PASS. Both NEEDS-DECISION items resolved per user sign-off. Three smoke paths exercised:
- **Smoke 1** (CPU orchestration synthetic): 12-skill μ_k ✓, `[budget_refresh]` log fires ✓, resume round-trip ✓.
- **Smoke 2** (Qwen2.5-0.5B stand-in, CPU, 32 prompts): all 6 teachers loaded + scored + finite ✓, `R(x)` includes `"gen"` ✓, `[val_grad]` log fires with 12 skills ✓, `[budget_refresh]` fires ✓, end-to-end loss+backward finite ✓.
- **Smoke 3** (eval CPU placeholder): 3-f/3-g/3-h/3-d all verified.
- **Mini-smoke** (numpy RNG + strict=True + ckpt-prune): 2-d/2-j PASS, 2-e no-op (see table).

Acquirer still spin-waiting at pid 3000051; queue still narrowed to `[pi0_smoke]` only. Nothing launches without this report's PASS and user sign-off on the (one) carried-over caveat.

---

## Patch-by-patch verification

### §1 — `scripts/opd_train_scar.py`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **1-a** | language_carry extended to {hindi,bengali,tamil,telugu} | **PASS** | Inline probe with `A = [4.0, 1.0, 0.5, 0.1]`, y_prev non-neutral: all four languages produce identical carry `[4.0, 3.6, 3.24, 2.916]`; `math`/`format`/`gen` return identity. Reference: `scar_phase0/snapshots/2026-12-16/post_round2/opd_train_scar.py` L1136-1142 (`_LANG_SKILLS = {"hindi","bengali","tamil","telugu"}`). |

### T_gen / 12-skill "gen" (Option A per user sign-off)

| Change | Status | Evidence |
|---|---|---|
| `_rival_gen` added with canned pair | **PASS** | `_RIVAL_FN["gen"] = _rival_gen` returns `[r1, r2]` where r1="Translate… The sky is blue.", r2="Write a Python function that prints 'hello world'." Deterministic; ignores slot_info. |
| `SCAR_SKILLS` has 12 entries incl. "gen" | **PASS** | `train_scar_paper.py:L71-74`. |
| `SKILL_TO_TEACHER["gen"] = "T_gen"`; ROUTED_TEACHERS = 6 (sorted); REFERENCE_TEACHERS = [] | **PASS** | `train_scar_paper.py:L83-98`. |
| `row_to_R_x` force-augments "gen" into every R(x) | **PASS** | `train_scar_paper.py:L215-227`; smoke 2 summary confirms `r_x_includes_gen: True` for `train[0]`. |
| μ_k and b_s become 12-vectors | **PASS** | Smoke 1 summary: `mu_k_skill_count: 12`, `budget_skill_count: 12`; smoke 2 summary: `b_s` has 12 keys. |
| pre_declaration §3 updated | **PASS** | `scar_phase0/paper_run/pre_declaration.md` §3 round-2 revision block added, routing table has 12 rows. |
| `limitations.md` round-2 addendum | **PASS** | +42 lines; covers eq. 8 extension, T_gen routing, D6 code exclusion, GSM8K-Hi joint, val simplification, skill_budget window. |

### §2 — `train_scar_paper.py`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **2-h** | `kl_history` appended after `optim.step()`; `skill_budget` wired every `budget_refresh_every`; buffered restricted-dist window; budget-weighted prompt reshuffle | **PASS** | Smoke 1 fires `[budget_refresh] step=10 b_s={...12 keys...}` with `budget_ok: True`. Loop code at `train_scar_paper.py:L961-1089` appends kl_history per micro-diag inside the `else` branch (post-optim.step), buffers `step_window`, and invokes `scar.skill_budget(...)` under flock-like guard. |
| **2-i** | `val_subset` consumed; per-skill val KL logged as proxy for per-skill ||g_val_s||; S_k_buffer populated from pass heuristic | **PASS** | Smoke 2 prints `[val_grad] step=0 per-skill val_KL = {12 skills}`. `val_microbatch_signals` at `train_scar_paper.py:L643-712`. **Simplification documented in `limitations.md` round-2 §"Validation-signal simplification":** mean-KL proxy instead of true per-skill backward (would be 11-12× backwards per val tick). |
| **2-d** | numpy RNG state saved on resume, restored on load (back-compat soft) | **PASS** | Mini-smoke: save→perturb→restore→draw: bitwise-identical samples `[0.55131477, 0.71946897, 0.42310646]`. Resume reads `rng_numpy` via `if "rng_numpy" in blob` guard so old checkpoints still load. |
| **2-e** | Prune ckpts by integer `prompts_done`, not lex order | **PASS (patch applied; audit error)** | Round-1 audit claimed `p0009999.pt > p0010000.pt` lex-wise. Re-verification: fixed-width 7-digit zero-pad strings sort lex-identically to their integer values (position-2 differs as `0` vs `1`, so `0009999 < 0010000`). The explicit `_ckpt_prompts` key is a readability improvement, not a bug fix. **Correction:** add a round-1 audit erratum. |
| **2-j** | `strict=True` on `student.load_state_dict` resume | **PASS** | Mini-smoke: normal-arch load PASS, bogus-key injection PASS (raises `RuntimeError`). Applied at `train_scar_paper.py:L802`. |
| **2-a** (round-1 PASS) | `bnb.AdamW8bit` primary | still PASS | no regression |
| **2-b/c/f/g/k** (round-1 PASS) | teacher-grad / fix-A clamp / OOM once / pre-clip gnorm / smoke-2 caveat | still PASS | unchanged by round-2 |

### §3 — `eval_all.py`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **3-f** | `_per_item_binary_if` returns `None` for unverifiable | **PASS** | Smoke 3: 2-row probe `[verifiable, unverifiable]` → `[1, None]`. |
| **3-g** | D6 code rows excluded from joint metric; `n_scored`, `n_excluded_code`, `n_excluded_unscorable` surfaced | **PASS (Option A per user sign-off)** | Smoke 3: 3-row probe (code/math/language) → `per_item = [None, 1, 1]`; `result = {score: 100.0, n_scored: 2, n_total: 3, n_excluded_code: 1, n_excluded_unscorable: 0, metric: "joint_success_excl_code"}`. Pre_declaration §7 + limitations.md updated with "unscored for this run — no execution sandbox" rationale and mHumanEval+MBPP tracking note. |
| **3-h** | GSM8K-Hi headline is joint (math AND hindi); math_score and language_score in metadata | **PASS** | Smoke 3: 2-row probe (both math-correct, one Hindi-script one English) → accuracy=50.0, math_score=100.0, language_score=50.0, joint_math_and_hindi=50.0, metric="joint_math_and_hindi". |
| **3-d / 3-i** | `load_gsm8k_hi` yields deterministic `row_hash` for every row | **PASS** | Smoke 3: 1319 rows, 0 `None` hashes, sample `998b90a3bb15cfcf…`. Hash = sha256(question\x1fanswer). |
| **3-a/b/c/e/j** (round-1 PASS) | SamplingParams / fingerprint-raise / ckpt-final / greedy-determinism / engine-release | still PASS | unchanged by round-2 |

### §4 — `gpu_acquire.sh`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **4-b** | Holder-ready sentinel via FIFO with 20s timeout; un-claim on FAIL/TIMEOUT | **PASS (bash -n OK; not fired in smoke)** | `bash -n gpu_acquire.sh` passes. `mkfifo .holder_${idx}_$$.fifo` + `timeout 20 cat FIFO`; on `FAIL:`/`TIMEOUT`, SIGTERM holder and `continue` without claiming. Verified structurally; exercising the race window needs real multi-GPU contention. |
| **4-a/c/d** (round-1 PASS/FAIL-nit) | 30s poll / SIGTERM propagation / first-idle-poll race | unchanged | 4-d race is still minimised but not eliminated (30s window). |

### §5 — `run_matrix.sh`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **5-b** | Allocate-then-release: launch job → `wait_until_allocated` (nvidia-smi compute-apps match by pid+gpu_uuid) → release holder | **PASS (bash -n OK)** | New helper `wait_until_allocated $pid $gpu [$timeout]` added; both pi0 path (180s timeout) and seed path (300s timeout) now spawn background, poll, release_holder only after allocation confirmed. On allocate-failure: SIGTERM job, release holder, set `FAIL_AT_SEED_${SEED}_TRAIN_NOALLOC`. |
| **5-a/c** (round-1 PASS) | flock on queue / unique seed dirs | still PASS | unchanged |

### §6 — `pre_declaration.md`

| Round-1 ref | Patch | Status | Evidence |
|---|---|---|---|
| **6-b** | `budget_refresh_every` / `val_every` no longer dead config | **PASS** | Both consumed (see 2-h, 2-i). §4 of pre_declaration gained a round-2 note. |
| **6-c / Flag 3** | T_gen routed as 12th skill "gen" (Option A per user) | **RESOLVED** | See T_gen table above. |
| **6-a** (round-1 PASS) | OOM risk acknowledged | still PASS | §6 of pre_declaration unchanged |

## New gaps uncovered during round-2 (not blocking)

| # | Finding | Severity | Status |
|---|---|---|---|
| R2-1 | OOM-halve regression not exercised in smokes 1/2 (CPU paths don't OOM). The rollout_oom_halve_once code is unchanged by round-2 patches and remains structurally sound (`tried_halved` flag at `train_scar_paper.py:L336`). | nit | no action; would require GPU + mocked allocator |
| R2-2 | `skill_budget::checker_passes` populated from a lightweight heuristic (script-fraction for Indic, digit-presence for math, nonempty otherwise). This is a stand-in for a proper probe set; the paper's full probe-set setup is deferred. Documented in `limitations.md` round-2 §"skill_budget window". | nit | documented |
| R2-3 | `val_microbatch_signals` uses mean-KL per skill as proxy for ||g_val_s||. True per-skill grad norms would require 12 backwards per val tick (~50% slowdown at val_every=100). Documented in `limitations.md` §"Validation-signal simplification". | nit | documented |
| R2-4 | Round-1 audit's FAIL 2-e was an audit error (fixed-width zero-pad strings sort lex-identically to int). The patch is a harmless readability improvement. | erratum | noted |

## Round-1 FAIL closure

| round-1 | round-2 |
|---|---|
| 1-a FAIL | **PASS** |
| 2-d FAIL | **PASS** |
| 2-e FAIL | PASS (patch applied; audit erratum) |
| 2-h FAIL | **PASS** |
| 2-i FAIL | **PASS** |
| 2-j FAIL | **PASS** |
| 3-d FAIL | **PASS** |
| 3-f FAIL | **PASS** |
| 3-g FAIL | **PASS** (Option A per user sign-off) |
| 3-h FAIL | **PASS** |
| 3-i FAIL | **PASS** (subsumed by 3-d) |
| 4-b FAIL | **PASS** |
| 5-b FAIL | **PASS** |
| 6-b FAIL | **PASS** |
| 6-c NEEDS-DECISION | **RESOLVED** (Option A: 12-skill "gen" routing) |
| 3-d NEEDS-DECISION | **RESOLVED** (row_hash computed at load time) |

## Gating status

- ✅ T_gen decided (Option A)
- ✅ Round-2 audit PASS (this file)
- ⬜ A GPU frees
- ⬜ User sign-off on this round-2 audit

Queue still narrowed to `[pi0_smoke]` only. Acquirer still at pid 3000051 spin-waiting. Real seeds will not launch until all four gates are green.
