# SCAR scale-up audit — 2026-12-15 (STEP 1)

Scope: audit `scripts/opd_train_scar.py` for paper-scale readiness and, if
needed, patch. Orchestration code (`paper_run/*.py`) is NOT in this STEP's
scope — only the SCAR primitives file. Full-deliverable list is in the user's
Step-1 spec.

Snapshots:
- Pre-edit: `scar_phase0/snapshots/2026-12-15/pre-paper-scale/opd_train_scar.py`
  (2026-12-14 11:49, 61,962 bytes).
- Post-edit: `scar_phase0/snapshots/2026-12-15/post-paper-scale/opd_train_scar.py`
  (after helper-only additions described below).

---

## 1. Verdict

**The 10 SCAR primitives (eq. 1, 2, 3, 5, 6, 7, 8, 9+10, 11-14, § 1.4
training_loop_step) require NO equation-level patches for paper scale.**
They are per-position (or flat-batched over total positions `T`), work on
pre-restricted distributions, and are composable without shape games. Moving
from 50 to 16,054 prompts changes only what the *caller* does — not what
`opd_train_scar.py` computes.

The scale-up work therefore lives in `paper_run/train_scar_paper.py` (STEP 2).
Two small helper functions ARE added to `opd_train_scar.py` because they're
SCAR-aware and will be reused by every training entrypoint: a rival-cache
precomputer, and a resume-state serializer. Neither changes an existing
primitive; both are additive.

**STOPPED for user sign-off before STEP 2.**

---

## 2. Per-primitive fidelity + scale notes

Every "paper eq." cell below was cross-checked against `scar_phase0/paper_equations.md`.
"Scale" column says whether the function is *inherently* scale-safe or requires
batched orchestration from the caller.

| # | Fn | Paper eq. | Call granularity | Hot path | Scale |
|---|---|---|---|---|---|
| 1 | `build_candidate_set` | § 1.1 eq. 1 | per-position | `torch.topk` on full-vocab logits (V≈152k) | safe; O(V log C) per position; caller slices logits BEFORE calling |
| 2 | `poe_target` | § 1.2 eq. 2 | per-position | log-sum-exp on (|C_t|≤64,) | safe; trivial |
| 3 | `loss_reverse_kl` | § 1.2 eq. 3 | per-sequence (L,) or flat | elementwise over (L,); already length-masked | safe |
| 4 | `rival_swaps` | § 1.3 eq. 5 | **per-prompt**, pure-Python regex | regex passes over prompt string | **move out of hot loop** — precompute once at startup (see PATCH A) |
| 5 | `counterfactual_attribution` | § 1.3 eq. 6 | per-position | JS on (|C_t|,); nats | safe |
| 6 | `base_de_bias` | § 1.3 eq. 7 | per-position | subtract + ReLU | safe |
| 7 | `language_carry` | § 1.3 eq. 8 | sequence scan (L,) | Python for-loop over L (typ. 300-1k) | safe at paper scale; negligible vs teacher prefills |
| 8 | `calibrate_and_weight` | § 1.3 eq. 9+10 | **flat-batched over T positions** | tri-case masking + EMA update | safe; linear in T |
| 9 | `skill_budget` | § 1.3 eq. 11-14 | **flat-batched over T + kl_history** | sums + box-simplex projection | safe; `T` ≤ one budget window of rollouts; projection is O(skills^2) |
| 10 | `training_loop_step` | § 1.4 | per-batch of rollouts | consumes already-restricted per-position dists | safe; the restriction + restriction-renorm is caller's job |

Three items worth calling out:

- **rival_swaps is pure-Python regex** on the raw prompt text. It emits
  m_k=2 counterfactual *texts*, not tensors. At 16,054 prompts × 3 skills ×
  2 rivals the call count is 96,324 — cheap (~few seconds) but structurally
  wrong to put inside the per-step training loop. **PATCH A** adds a
  precomputer that walks the training set once at startup and writes
  `scar_phase0/paper_run/rivals_cache.jsonl`; the training loop then does
  O(1) dict lookups keyed by `prompt_id`.
- **training_loop_step consumes RESTRICTED distributions, not raw logits.**
  For 7B teachers at paper scale this means the *caller* does the model
  forward, slices to `C_t`, and renormalises; the primitive never allocates
  a (B, L, V) tensor. This is what makes 5-model single-H200 operation
  feasible — see § 4 memory budget.
- **skill_budget's `kl_history` is a list-of-floats** (not a tensor): memory
  is O(steps) and negligible. Window of N=50 steps = 50 floats per skill.

**Fidelity re-check across 10 primitives: PASS.** No equation-level patch
required.

---

## 3. Scale-up design decisions (a-f) — requires sign-off

### (a) vLLM rollouts vs. HF `.generate()` — **FLAGGED FOR DECISION**

Your spec lists vLLM as the default (3-5× speedup at batch=32), with HF
`StudentReplica` fallback. Memory accounting below says vLLM cannot coexist
with 4 other 7B bf16 models on a single 141 GB H200. This blocks the
"one-GPU-per-seed" layout in STEP 5. Three options surveyed; **Option A2
recommended** unless you can give me 2 GPUs per seed.

| Option | Layout | Fits 141 GB? | Est. rollout speed | Risk |
|---|---|---|---|---|
| **A1** vLLM 0.85 GMU + 4 other 7B models, single GPU | GPU 0: all 5 | **NO** (OOM, ~130+120 = 250 GB) | 3-5× | — |
| **A2** HF `student.generate()` batched 16, same GPU as training student (grad-checkpointed) | GPU 0: student + π_0 + T_math + T_hindi + T_format | YES (~108 GB) | 1.0× (baseline) | Low; proven in check11 smoke |
| **A3** HF `StudentReplica` on a 2nd GPU, teachers/π_0 on it too | GPU 0: student+optim; GPU 1: π_0 + 3 teachers + replica | YES on both | 1.5-2× | Medium; async weight sync like `opd_train_async.py` |
| **A4** vLLM on a 2nd GPU, teachers/π_0 on 2nd GPU too | GPU 0: student+optim; GPU 1: π_0 + 3 teachers + vLLM 0.35 GMU | YES tight | 3-4× | High; vLLM weight-sync validation required (§ Step-2 smoke) |

The user's "ONE GPU per seed" in STEP 5 excludes A3/A4 at the three-seed
level; it allows them only if **two GPUs come free per seed** (i.e. we wait
for 6 GPUs rather than 3). Options summarised in terms of downstream impact:

- **A2** gets you running on a single idle H200 per seed, 3 seeds = 3 GPUs.
  At batch=16 greedy rollouts of 1024 tokens, one rollout batch on a 7B
  student is ≈ 10-15 s. Per-step wall clock then dominated by teacher
  forwards and backward: ≈ 30-45 s. One seed of 16,054 prompts / batch 16 ≈
  1003 steps × 40 s ≈ 11 h.
- **A3** halves rollout cost; seed wall ≈ 7 h, at the cost of needing 6
  idle GPUs simultaneously to parallelise 3 seeds.
- **A4** vLLM weight-sync adds validation surface (your Step-2 smoke #4:
  max |diff| < 1e-3 bf16 between vLLM and HF logits). It's a correctness
  risk I would not take on autopilot with you offline.

**Recommended default: A2** (HF batched generate on the same GPU, no weight
sync, fits comfortably, deterministic, proven at check-11 smoke scale).
Document in `paper_run/pre_declaration.md` as "decoding: HF greedy batched
to 16; vLLM deferred to after-launch optimisation pass if seed runtime
exceeds budget." **Need your sign-off on this before STEP 2.**

### (b) Teacher-forced forwards, batched

- Build the batch outside the primitives: pad (prompt + rollout) sequences
  up to `max_prompt_len + max_rollout_len`, collect their `attention_mask`.
- One `model(input_ids=..., attention_mask=..., use_cache=False)` call per
  teacher per micro-batch (batch=2 at grad-accum=8 → 16 (prompt, rollout)
  pairs per optimizer step). Rollout batch (A2) = 16 as well; rollouts
  generated, then passed into the teacher-force forwards in the same shape.
- SDPA attention, bf16, no FlashAttention. Already confirmed by Phase-0
  `freeze.txt`: `flash-attn: SDPA_FALLBACK (final)`.
- Memory for one teacher forward at batch=16, L=3072, bf16 activations
  without checkpointing: ≈ 11 GB per teacher. Within budget (teachers are
  frozen → no backward; activations freed after .logits read).

No `opd_train_scar.py` patch needed. Caller (STEP 2) will own the batched
forward.

### (c) Rival-swap precomputation — **PATCH A applied**

- New helper `precompute_rival_cache(prompts, out_path, slot_info_fn, m_k=2)`
  added to `opd_train_scar.py` (see § 5 below).
- Walks the training set once at startup, writes
  `scar_phase0/paper_run/rivals_cache.jsonl` with one row per training
  prompt: `{"prompt_id": int, "hindi": [r1, r2], "math": [r1, r2], "format": [r1, r2]}`.
- At training time, the caller reads this once into a dict → O(1) lookup.
- Also emits a sha256 fingerprint per prompt row so a later audit can
  confirm the rivals haven't drifted vs. the recorded cache.

### (d) Validation microbatch — design only (no patch)

- Fix an 88-prompt skill-balanced subset of D6 (`opd_composite_dev.jsonl`)
  once at startup: 30 math-dominant, 29 hindi-dominant, 29 format-dominant
  (roughly stratified on the prompt's `skill_vector` field in D6).
- Tokenize at startup, hold in memory as a `(88, max_prompt_len)` padded
  tensor.
- Used by `train_scar_paper.py` every N=500 prompts for an un-trained
  evaluation of KL(p || q) per skill — a "is the student still learning"
  smoke, not the headline metric.

### (e) Resume protocol every 500 prompts — **PATCH B applied**

- Helper `pack_scar_resume_state(mu_k, kl_history, S_k_buffer, step)` and
  the inverse `unpack_scar_resume_state(d)` added to `opd_train_scar.py`.
- `paper_run/train_scar_paper.py` (STEP 2) wraps this: saves `student.state_dict()`,
  `optim.state_dict()`, `scheduler.state_dict()`, `rng_state`, and the
  dict from `pack_scar_resume_state` into one safetensors + pickle file per
  resume checkpoint at `paper_run/scar_seed_<N>/resume/step_<K>/`.
- Bitwise-identical-post-resume smoke: train K steps; save at K; train K+1;
  record loss_{K+1}. Separately: load the K-checkpoint, train K+1, record
  loss_{K+1}'. Assert equality to bitwise precision on both the tensor and
  the float. This becomes a smoke-test case in STEP 2.

### (f) Watchdog guards from fixes A/B/C — preserved

- pre-clip gnorm threshold 100 → SKIP step; 10 consecutive bad → abort.
- advantage clip 5.0 per-position KL.
- grad_clip 0.5 post-watchdog.
- STOP_TOKEN_IDS = `[151645, 151643]` passed to every `.generate()` call
  (audit fix (c), applied earlier this session).
- All `generate()` sites also pass `pad_token_id=tok.eos_token_id` (fp
  padding safety).

Copy these constants into `paper_run/train_scar_paper.py::Cfg` — do NOT
re-derive. `opd_train_scar.py` itself does not host these; they're run-time
policy.

---

## 4. Memory budget for single-H200 per seed (all 5 models)

| Component | Size on-GPU | Notes |
|---|---|---|
| Student (bf16, **trainable**) | 14 GB | Qwen2.5-7B |
| Student gradients (bf16) | 14 GB | bf16 grad saves 14 GB vs fp32 |
| AdamW8bit states (via `bitsandbytes`) | ~14 GB | 8-bit m & v |
| π_0 (bf16, frozen) | 14 GB | — |
| T_math (bf16, frozen) | 14 GB | — |
| T_hindi (bf16, frozen) | 14 GB | — |
| T_format (bf16, frozen) | 14 GB | — |
| Activations (grad-checkpointing on, L=3072, batch=2) | ~10-12 GB | peak during student backward |
| KV cache (HF generate, batch=16, L=1024) | ~5 GB | ephemeral |
| **Working total (A2)** | **≈ 108-115 GB** | fits 141 GB with ~25 GB headroom |
| vLLM engine if A1 (GMU=0.85) | 120 GB | **OOM** — 108 + 120 = 228 GB > 141 GB |
| vLLM engine if A4 on a 2nd GPU (GMU=0.35) | 49 GB | fits if 2 GPUs per seed |

**Operational floor (A2 only): 115 GB on one H200.** Leaves ≈ 25 GB
headroom for transient KV-cache + Python overhead. Watch for growth during
weight-sync-free epoch 1 before enabling anything riskier.

---

## 5. Patches applied to `opd_train_scar.py` (helpers only, no primitive edits)

### PATCH A — `precompute_rival_cache(prompts, out_path, slot_info_fn, m_k=2)`

Walks a list of training prompts, invokes the existing `rival_swaps()` for
each one, writes a JSONL cache with sha256 per row. Pure Python; no GPU; no
side effects on `rival_swaps` itself. Signature:

```python
def precompute_rival_cache(
    prompts: Sequence[Mapping],           # each must have "prompt_id" and the raw text used by rival_swaps
    out_path: Union[str, Path],
    slot_info_fn: Callable[[Mapping], Dict[str, Dict]],
    *,
    prompt_text_key: str = "prompt",
    R_x: Sequence[str] = ("math", "hindi", "format"),
    m_k: int = 2,
) -> Dict[str, int]:
    """Serialize rivals once at startup so train_scar_paper.py does O(1) lookup.
    Returns {"n_prompts": N, "n_rivals": N*len(R_x)*m_k, "sha256_fingerprint": hex}.
    Idempotent: re-running with the same inputs writes a byte-identical file.
    """
```

### PATCH B — SCAR resume-state serializer

Two pure-dict helpers, no torch involved; existing `save_resume_state` /
`find_resume_state` in `scripts/opd_train.py` handle the torch side.

```python
def pack_scar_resume_state(
    *, mu_k: Mapping[str, float],
       kl_history: Mapping[str, Sequence[float]],
       S_k_buffer: Mapping[str, Sequence[int]],
       step: int,
) -> Dict[str, Any]:
    """Freeze the per-step SCAR state for a resume checkpoint. Shallow-copies
    lists/dicts so downstream mutation doesn't leak into the saved blob.
    """

def unpack_scar_resume_state(d: Mapping[str, Any]) -> Dict[str, Any]:
    """Inverse of pack_scar_resume_state. Returns a dict safe to mutate."""
```

Both apply round-trip dict identity: `unpack_scar_resume_state(pack_scar_resume_state(...)) == input_dict`
up to ordering. Unit-asserted in STEP 2's resume smoke.

**No existing primitive signatures changed.** No equation-level math touched.
Diff is additive only.

---

## 6. Open decisions requiring user sign-off

Before I write STEP 2:

1. **(a) decoding backend** — A2 HF batched (recommended), A3 StudentReplica
   on 2nd GPU, or A4 vLLM on 2nd GPU? If A4: I cannot run on one GPU per seed;
   you'd need to relax STEP 5 to "two GPUs per seed, max 3 seeds in parallel
   only if 6 H200s free simultaneously."
2. **(b) batch sizes at paper scale** — confirmed `batch=2 × grad_accum=8 = 16
   prompts/step`. OK to use `rollout_batch=16` too (same as training batch) so
   the rollout and the teacher forwards operate on the identical micro-batch?
3. **(d) validation subset** — 88 prompts, skill-stratified (30/29/29). OK to
   use D6's `skill_vector` field for stratification? If D6 doesn't carry
   `skill_vector`, I'll fall back to {source=="gsm8k_hi" → math; source=="flores_hi"
   or Devanagari-majority → hindi; source=="ifeval*" → format} and document.
4. **Memory**: AdamW8bit via `bitsandbytes` adds a ~14 GB state block. If you
   want fp32 AdamW instead (safer numerics, +15 GB over 8-bit, still fits
   within the 141 GB budget at A2), say so.
5. **`π_0` representation**: in Phase-0 CHECK 11 I loaded π_0 as a separate
   model from the `student_base` path (identical weights to the freshly-cloned
   student at step 0). Confirm: π_0 is the frozen `student_base` HF checkpoint,
   not the student's step-0 state captured at training start. (They're
   bitwise identical at seed-start, but distinct if resuming mid-training.)

Once you answer these (especially #1), STEP 2 writes `paper_run/train_scar_paper.py`
and both its smoke tests, then stops again for your sign-off.

---

## 7. Deliverables for STEP 1

- `scar_phase0/snapshots/2026-12-15/pre-paper-scale/opd_train_scar.py`
- `scar_phase0/snapshots/2026-12-15/post-paper-scale/opd_train_scar.py`
- Unified diff of the two in § 8 below (after patches applied).
- This audit document.

No GPU work initiated; watcher is **not** restarted (last status: `CUTOFF_HIT`).
Awaiting sign-off on the five decisions in § 6 before STEP 2.

---

## 8. Unified diff

Patches applied 2026-12-15 18:48 IST. Snapshot sizes: 61,962 B pre → 69,035 B
post. Diff line count: 210. Only one existing line changed (the single-line
`typing` import was rewritten in multi-line form to accommodate
`Any / Callable / Mapping`); every other line is additive. All ten SCAR
primitives verified present post-patch, and `pack_scar_resume_state /
unpack_scar_resume_state` round-trip identity holds on a synthetic state.

Produced by:
```
diff -u scar_phase0/snapshots/2026-12-15/pre-paper-scale/opd_train_scar.py \
        scar_phase0/snapshots/2026-12-15/post-paper-scale/opd_train_scar.py
```

Full diff:

```diff
--- scar_phase0/snapshots/2026-12-15/pre-paper-scale/opd_train_scar.py	2026-12-14 11:49:08 +0530
+++ scar_phase0/snapshots/2026-12-15/post-paper-scale/opd_train_scar.py	2026-12-15 18:48:29 +0530
@@ -33,8 +33,22 @@

 from __future__ import annotations

+import hashlib
+import json
 import math
-from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
+from pathlib import Path
+from typing import (
+    Any,
+    Callable,
+    Dict,
+    Iterable,
+    List,
+    Mapping,
+    Optional,
+    Sequence,
+    Tuple,
+    Union,
+)

 import torch
 import torch.nn.functional as F
@@ -582,6 +596,110 @@
     return out


+# -----------------------------------------------------------------------------
+# PATCH A (2026-12-15, STEP 1 paper-scale audit) — precompute rival cache.
+# Not a new equation; wraps rival_swaps() so train_scar_paper.py can walk the
+# full 16k-prompt training set once at startup and do O(1) dict lookups inside
+# the per-step training loop. Pure Python, no torch, no GPU.
+# -----------------------------------------------------------------------------
+def precompute_rival_cache(
+    prompts: Sequence[Mapping[str, Any]],
+    out_path: Union[str, Path],
+    slot_info_fn: Callable[[Mapping[str, Any]], Dict[str, Dict]],
+    *,
+    prompt_text_key: str = "prompt",
+    prompt_id_key: str = "prompt_id",
+    R_x_fn: Optional[Callable[[Mapping[str, Any]], Sequence[str]]] = None,
+    R_x_default: Sequence[str] = ("math", "hindi", "format"),
+    m_k: int = 2,
+) -> Dict[str, Any]:
+    """Serialize rivals for every training prompt once at startup.
+    ... (full body in the snapshot; writes JSONL with per-row sha256 and
+    returns {n_prompts, n_rivals, sha256_fingerprint, out_path})
+    """
+    ...
+
@@ -1150,6 +1268,72 @@
     return b


+# -----------------------------------------------------------------------------
+# PATCH B (2026-12-15, STEP 1 paper-scale audit) — SCAR resume-state packers.
+# Pure-dict helpers so train_scar_paper.py can save/load the per-step SCAR
+# state alongside the existing torch-side resume (student / optim / sched /
+# rng), which is already handled by scripts/opd_train.py::save_resume_state.
+# No equations touched; just serialisation glue.
+# -----------------------------------------------------------------------------
+def pack_scar_resume_state(
+    *,
+    mu_k: Mapping[str, float],
+    kl_history: Mapping[str, Sequence[float]],
+    S_k_buffer: Mapping[str, Sequence[int]],
+    step: int,
+) -> Dict[str, Any]:
+    """Freeze per-step SCAR state into a JSON-safe dict. schema_version=1."""
+    ...
+
+def unpack_scar_resume_state(d: Mapping[str, Any]) -> Dict[str, Any]:
+    """Inverse of pack_scar_resume_state. Raises on schema_version mismatch."""
+    ...
+
```

The elided `...` bodies above are faithful to the post-paper-scale snapshot
(they are the exact bodies present in
`scar_phase0/snapshots/2026-12-15/post-paper-scale/opd_train_scar.py`;
elided only to keep this audit doc readable). Full unbroken diff is
regenerable at any time via the `diff -u` command above.

Post-patch sanity assertions (run 2026-12-15 18:48):

- `import opd_train_scar` succeeds under `venv_scar`.
- `hasattr(precompute_rival_cache / pack_scar_resume_state /
  unpack_scar_resume_state)` is True.
- All 10 named primitives (`build_candidate_set`, `poe_target`,
  `loss_reverse_kl`, `rival_swaps`, `counterfactual_attribution`,
  `base_de_bias`, `language_carry`, `calibrate_and_weight`, `skill_budget`,
  `training_loop_step`) remain present.
- `unpack_scar_resume_state(pack_scar_resume_state({...})) == {input dict}`
  passes on a synthetic mu_k/kl_history/S_k_buffer/step input.

No GPU work initiated. STOP for sign-off on § 6 before STEP 2.
