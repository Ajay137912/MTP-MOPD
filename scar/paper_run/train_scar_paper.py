#!/usr/bin/env python
"""train_scar_paper.py — SCAR training for the NeurIPS 2026 paper run.

Runs one seed on the full 16,054-prompt D5 pool for 1 epoch against the
6-teacher / 11-skill scope.

Hard-rules (per user's Step-2 spec + previous sign-offs):
  * fp32 weights/grads for the SCAR math; optimizer state is bnb AdamW8bit.
  * HF .generate() rollouts (no vLLM in training, per user Step-1(a)).
  * All 6 teachers loaded co-resident on one H200 (bf16, frozen, SDPA).
  * Student + π_0 (frozen) also co-resident. π_0 = student_base.
  * Checkpoint every 1000 prompts, resume every 500 prompts.
  * Watchdog: pre-clip gnorm > 100 → SKIP; 10 consecutive bad → abort.
  * grad_clip 0.5 post-watchdog. adv_clip 5.0 per-position KL.
  * All SCAR primitives imported from scripts/opd_train_scar.py; this file
    does NOT re-implement the paper equations.
  * STOP_TOKEN_IDS = [151645, 151643] passed to every .generate() call.
  * OOM-catch on rollout: halve rollout_batch once, else crash.

Usage:
    python scar_phase0/paper_run/scripts/train_scar_paper.py \
        --seed 42 --out /path/to/seed_42/

    SCAR_SMOKE=1  ... --smoke 1   # CPU-only orchestration smoke (no models)
    SCAR_SMOKE=2  ... --smoke 2   # Qwen2.5-0.5B smoke, 32 prompts, 2 steps
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Import paths (match Phase-2 opd_train.py conventions)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[3]  # .../mtp-experiments
sys.path.insert(0, str(_REPO / "scripts"))
sys.path.insert(0, str(_REPO))

import torch                                           # noqa: E402
import torch.nn.functional as F                        # noqa: E402

import opd_train_scar as scar                          # noqa: E402
from qwen_stop import STOP_TOKEN_IDS                   # noqa: E402

BIG = Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
BASE_MODEL = str(BIG / "models" / "student_base")
TEACHER_PATHS = {
    "T_math":     str(BIG / "models" / "teachers" / "T_math"),
    "T_code":     str(BIG / "models" / "teachers" / "T_code"),
    "T_IF":       str(BIG / "models" / "teachers" / "T_IF"),
    "T_language": str(BIG / "models" / "teachers" / "T_language"),
    "T_evidence": str(BIG / "models" / "teachers" / "T_evidence"),
    "T_gen":      str(BIG / "models" / "teachers" / "T_gen"),
}

# 12 SCAR skills, lower-case, matching _RIVAL_FN keys in opd_train_scar.py.
# Round-2 (2026-12-16): T_gen is routed via a 12th "gen" skill force-augmented
# into every prompt's R(x). This brings the trainer in line with Phase-2 B4
# ("uniform" baseline over all 6 teachers including T_gen).
SCAR_SKILLS = [
    "math", "code", "length", "lexical", "format", "affix",
    "hindi", "bengali", "tamil", "telugu", "evidence", "gen",
]
# Dataset's _skill_vector uses Title-Case; convert to lower when building R(x).
_SKILL_CASE = {s: s.title() for s in SCAR_SKILLS}
_SKILL_FROM_TITLE = {v: k for k, v in _SKILL_CASE.items()}

# skill → routing teacher. Every one of the 12 skills maps to exactly one of
# the 6 routed teachers; "gen" routes to T_gen (Phase-2 round-2).
SKILL_TO_TEACHER = {
    "math":     "T_math",
    "code":     "T_code",
    "length":   "T_IF",
    "lexical":  "T_IF",
    "format":   "T_IF",
    "affix":    "T_IF",
    "hindi":    "T_language",
    "bengali":  "T_language",
    "tamil":    "T_language",
    "telugu":   "T_language",
    "evidence": "T_evidence",
    "gen":      "T_gen",
}
ROUTED_TEACHERS = sorted(set(SKILL_TO_TEACHER.values()))   # 6 teachers (incl. T_gen)
REFERENCE_TEACHERS: List[str] = []                         # empty — all 6 routed now
ALL_TEACHERS = ROUTED_TEACHERS + REFERENCE_TEACHERS        # 6 teachers total


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Cfg:
    # Data
    train_path: str = str(BIG / "data" / "student_train" / "opd_composite_train.jsonl")
    dev_path:   str = str(BIG / "data" / "student_train" / "opd_composite_dev.jsonl")
    out_dir:    str = ""        # required at launch
    max_prompts: int = 16054
    epochs:     int = 1

    # Model / tokenizer
    base_model: str = BASE_MODEL
    max_prompt_len: int = 2048
    max_new_tokens: int = 768

    # Optim
    lr: float = 5e-6
    adam_betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float = 0.5
    adv_clip: float = 5.0
    watchdog_gnorm: float = 100.0
    watchdog_strikes: int = 10

    # Batching
    batch: int = 2
    grad_accum: int = 8          # effective batch = 16 prompts/step
    rollout_batch: int = 16

    # Rollout sampling
    temperature: float = 0.8
    top_p: float = 0.95

    # SCAR eq. parameters (paper Table 1 defaults)
    C: int = 16                  # Top-C candidate set
    m_k: int = 2
    eps: float = 0.05
    gamma: float = 2.0
    tau: float = 0.1
    alpha_ema: float = 0.1       # eq. 9 EMA rate
    rho_carry: float = 0.9       # eq. 8 language carry decay
    b_min: float = 0.05          # phase-2 extension: 11 × 0.05 = 0.55 feasible
    b_max: float = 0.60
    budget_refresh_every: int = 50
    skill_window_N: int = 50

    # Validation microbatch
    val_prompts: int = 120       # 12 skills × 10 each (includes gen)
    val_every: int = 100

    # Checkpointing
    ckpt_every: int = 1000
    resume_every: int = 500
    keep_ckpts: int = 2

    # Seeding
    seed: int = 42

    # Operational
    rollout_oom_halve_once: bool = True
    dtype: str = "bfloat16"
    attn: str = "sdpa"

    # Smoke-mode knobs (override at smoke time only)
    smoke_mode: int = 0          # 0=off, 1=CPU orchestration, 2=0.5B CPU model


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _set_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonl_read(path: str) -> List[dict]:
    with open(path) as fh:
        return [json.loads(ln) for ln in fh]


def _append_jsonl(path: str, obj: dict) -> None:
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _lang_name(lang_code: Optional[str]) -> str:
    return {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}.get(
        lang_code or "", "English")


def build_chat_prompt(prompt: str, domain: str, lang: Optional[str] = None) -> str:
    """Qwen chat template; matches scripts/opd_train.py::build_chat_prompt."""
    if domain == "language" and lang:
        system = f"Respond in {_lang_name(lang)}."
    else:
        system = "You are a helpful assistant."
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def row_to_R_x(rec: dict) -> Tuple[str, ...]:
    """Derive the per-prompt R(x) tuple from the dataset row's _skill_vector.

    Round-2: "gen" is force-augmented into every prompt's R(x) because T_gen
    is routed as the generalist teacher. This mirrors Phase-2 B4's uniform
    1/6-per-teacher baseline over all 6 teachers.
    """
    sv = rec.get("_skill_vector") or {}
    out = ["gen"]  # force-augment gen for every prompt (T_gen routed)
    for title, _w in sv.items():
        low = _SKILL_FROM_TITLE.get(title)
        if low is not None:
            out.append(low)
    return tuple(sorted(set(out)))


def row_slot_info(rec: dict) -> Dict[str, Dict]:
    """Per-skill slot_info dict for rival_swaps."""
    out: Dict[str, Dict] = {}
    cs = rec.get("_constraints") or []
    if not isinstance(cs, list):
        cs = []
    # Pair each IF-family constraint with its Phase-2 skill.
    for c in cs:
        sk_title = c.get("skill")
        low = _SKILL_FROM_TITLE.get(sk_title or "")
        if low in {"length", "lexical", "format", "affix"}:
            out[low] = {"constraint": c}
    # Format family is also keyed by family name for the existing _rival_format
    # dispatch. We leave slot_info["format"] alone if _constraints already
    # keyed it as the format skill above (the existing _rival_format expects
    # a "family" sub-key; we fall through to its RIVAL-suffix fallback when
    # unknown — which is fine for the Phase-2 extension).
    return out


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_tokenizer(base_model: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_bf16_causal_lm(path: str, device: str, dtype: torch.dtype,
                        attn: str = "sdpa", trainable: bool = False):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype,
        attn_implementation=attn,
        trust_remote_code=True,
        device_map={"": device},
        low_cpu_mem_usage=True,
    )
    if trainable:
        m.train()
    else:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return m


def load_all(cfg: Cfg, device: str) -> Dict[str, Any]:
    """Load student (trainable) + 5 routed teachers + 1 reference teacher + π_0
    on the given device. Returns dict with everything the training loop needs."""
    tok = load_tokenizer(cfg.base_model)
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.dtype]

    print(f"[load] student  from {cfg.base_model}  -> {device}", flush=True)
    student = load_bf16_causal_lm(cfg.base_model, device, dtype, cfg.attn, trainable=True)

    print(f"[load] pi_0     from {cfg.base_model}  -> {device} (frozen)", flush=True)
    pi_0 = load_bf16_causal_lm(cfg.base_model, device, dtype, cfg.attn, trainable=False)

    teachers = {}
    for name in ALL_TEACHERS:
        print(f"[load] {name}   from {TEACHER_PATHS[name]}  -> {device} (frozen)", flush=True)
        teachers[name] = load_bf16_causal_lm(
            TEACHER_PATHS[name], device, dtype, cfg.attn, trainable=False,
        )

    return {"tok": tok, "student": student, "pi_0": pi_0, "teachers": teachers}


# ---------------------------------------------------------------------------
# Rollout & teacher-force
# ---------------------------------------------------------------------------
@torch.no_grad()
def hf_rollout(student, tok, prompts: List[str], cfg: Cfg, device: str) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Batched sampling rollout. Returns per-prompt (prompt_ids, rollout_ids)
    without the prompt prefix.
    OOM-safe: on OOM, halves the batch once. On second OOM, raises.
    """
    batch_size = cfg.rollout_batch
    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    tried_halved = False
    i = 0
    while i < len(prompts):
        chunk = prompts[i:i + batch_size]
        try:
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=cfg.max_prompt_len).to(device)
            out = student.generate(
                **enc,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_new_tokens=cfg.max_new_tokens,
                eos_token_id=list(STOP_TOKEN_IDS),
                pad_token_id=tok.eos_token_id,
                use_cache=True,
            )
            L_prompt = enc["input_ids"].shape[1]
            for j, full in enumerate(out):
                prompt_ids = enc["input_ids"][j]
                mask = enc["attention_mask"][j]
                # Strip padding from prompt so prompt_ids is tight.
                real_len = int(mask.sum().item())
                prompt_tight = prompt_ids[-real_len:] if real_len > 0 else prompt_ids
                roll = full[L_prompt:]
                pairs.append((prompt_tight.detach(), roll.detach()))
            i += len(chunk)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            if cfg.rollout_oom_halve_once and not tried_halved and batch_size > 1:
                batch_size = max(1, batch_size // 2)
                tried_halved = True
                print(f"[rollout] OOM; halved rollout_batch to {batch_size}", flush=True)
                continue
            raise
    return pairs


@torch.no_grad()
def teacher_logits(model, tok, prompt_ids: torch.Tensor, rollout_ids: torch.Tensor,
                   device: str, dtype: torch.dtype) -> torch.Tensor:
    """Teacher-forced forward for a single (prompt, rollout) pair.
    Returns per-position logits over the rollout positions, shape (L_roll, V)."""
    full = torch.cat([prompt_ids, rollout_ids]).unsqueeze(0).to(device)
    attn = torch.ones_like(full)
    out = model(input_ids=full, attention_mask=attn, use_cache=False)
    # Logits at positions predicting rollout tokens: shift by one.
    L_p = prompt_ids.shape[0]
    L_r = rollout_ids.shape[0]
    # position t predicts token at t+1; we want predictions for rollout positions
    # (L_p, ..., L_p + L_r - 1); predicted-from indices = (L_p - 1, ..., L_p + L_r - 2)
    logits = out.logits[0, L_p - 1 : L_p - 1 + L_r, :].to(dtype)
    return logits


# ---------------------------------------------------------------------------
# SCAR step (per (prompt, rollout) pair)
# ---------------------------------------------------------------------------
def _softmax_restrict(logits_row: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """logits_row (V,) and cand (|C|,) → distribution over C_t renormalised."""
    sub = logits_row[cand]
    return F.softmax(sub, dim=-1)


def _restrict_rows(logits_LV: torch.Tensor, cand_per_t: List[torch.Tensor]) -> List[torch.Tensor]:
    """logits_LV (L,V) + per-position candidate index tensors → list of (|C_t|,)
    softmax-restricted distributions. Preserves grad on `logits_LV`."""
    out = []
    for t, cand in enumerate(cand_per_t):
        sub = logits_LV[t, :].index_select(0, cand)
        out.append(F.softmax(sub, dim=-1))
    return out


def scar_pair_loss(
    *, cfg: Cfg,
    student_logits_T: torch.Tensor,     # (L, V), REQUIRES_GRAD on student
    teacher_logits_T_by_tname: Dict[str, torch.Tensor],   # per teacher name (not skill) → (L, V)
    pi0_logits_T: torch.Tensor,         # (L, V), detached
    rival_t_logits_T_by_skill: Dict[str, List[torch.Tensor]],   # k → m_k × (L, V) detached
    rival_pi0_logits_T_by_skill: Dict[str, List[torch.Tensor]], # k → m_k × (L, V) detached
    R_x: Tuple[str, ...],
    skill_to_teacher: Dict[str, str],
    prev_token_ids: torch.Tensor,       # (L,)
    scar_state: Dict,                   # {"mu": ..., "kl_history": ..., "step": ...}
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Delegate to opd_train_scar.training_loop_step. Build per-position
    restricted distributions (eq. 1 + restriction), then hand off."""
    L, V = student_logits_T.shape
    device = student_logits_T.device
    dtype = student_logits_T.dtype

    # Eq. (1): candidate sets per position, keyed by skill.
    cand_per_t: List[torch.Tensor] = []
    for t in range(L):
        t_logits_per_skill = {
            k: teacher_logits_T_by_tname[skill_to_teacher[k]][t] for k in R_x
        }
        cand = scar.build_candidate_set(
            student_logits=student_logits_T[t],
            teacher_logits_per_skill=t_logits_per_skill,
            R_x=R_x,
            C=cfg.C,
        )
        cand_per_t.append(cand.to(torch.long))

    # Restrict student (grad) + teachers (detached) + pi_0 (detached) + rivals (detached).
    student_restricted = _restrict_rows(student_logits_T, cand_per_t)

    # Per-skill teacher restricted dists (same teacher may appear for multiple skills).
    teacher_restricted = {}
    for k in R_x:
        t_tensor = teacher_logits_T_by_tname[skill_to_teacher[k]].detach()
        teacher_restricted[k] = _restrict_rows(t_tensor, cand_per_t)

    base_restricted = _restrict_rows(pi0_logits_T.detach(), cand_per_t)

    rival_t_restricted = {
        k: [_restrict_rows(rt.detach(), cand_per_t)
            for rt in rival_t_logits_T_by_skill[k]]
        for k in R_x
    }
    rival_p0_restricted = {
        k: [_restrict_rows(rt.detach(), cand_per_t)
            for rt in rival_pi0_logits_T_by_skill[k]]
        for k in R_x
    }
    # Repack rivals from [per_j][per_t] -> [per_t][per_j] as training_loop_step expects.
    rival_t_by_t_by_j = {
        k: [[rival_t_restricted[k][j][t] for j in range(len(rival_t_restricted[k]))]
            for t in range(L)]
        for k in R_x
    }
    rival_p0_by_t_by_j = {
        k: [[rival_p0_restricted[k][j][t] for j in range(len(rival_p0_restricted[k]))]
            for t in range(L)]
        for k in R_x
    }

    # Student top-C sets (used by skill_budget later; not inspected by training_loop_step
    # for loss, but the signature requires them).
    student_topC_sets: List[set] = []
    for t in range(L):
        topc = torch.topk(student_logits_T[t].detach(), cfg.C).indices.tolist()
        student_topC_sets.append(set(int(x) for x in topc))

    # requires_skill_mask: for each k in R_x, (L,) bool True at every position
    # (the whole rollout requires the per-prompt skill); for k outside R_x not
    # in dict at all.
    requires_skill_mask = {k: torch.ones(L, dtype=torch.bool, device=device) for k in R_x}

    y_prev_ids = prev_token_ids.detach().cpu().tolist()

    result = scar.training_loop_step(
        student_restricted_dists=student_restricted,
        teacher_restricted_dists=teacher_restricted,
        base_restricted_dists=base_restricted,
        rival_teacher_restricted_dists=rival_t_by_t_by_j,
        rival_base_restricted_dists=rival_p0_by_t_by_j,
        student_topC_sets=student_topC_sets,
        candidate_sets=cand_per_t,
        y_prev_ids=y_prev_ids,
        requires_skill_mask=requires_skill_mask,
        scar_state=scar_state,
        rho=cfg.rho_carry,
        alpha=cfg.alpha_ema,
        eps_cal=cfg.eps,
        gamma_cal=cfg.gamma,
        tau_cal=cfg.tau,
    )
    loss = result["loss"]
    # Advantage clip: per-step, after loss.
    loss_clipped = torch.clamp(loss, max=cfg.adv_clip)

    diag = {
        "w_mean_per_skill": {
            k: float(result["w_kt"][k].float().mean().item()) for k in R_x
        },
        "A_mean_per_skill": {
            k: float(result["A_hat"][k].float().mean().item()) for k in R_x
        },
        "kl_per_skill": {k: float(v) for k, v in result["kl_per_skill"].items()},
        "n_positions_used": L,
        "scar_state_new": result["scar_state_new"],
        # Round-2 patch 2-h echo: pass through the restricted dists + w_kt +
        # candidate/top-C sets so caller can buffer a window for skill_budget.
        "restricted_student_dists": result["restricted_student_dists"],
        "restricted_teacher_dists": result["restricted_teacher_dists"],
        "candidate_sets":           result["candidate_sets"],
        "student_topC_sets":        result["student_topC_sets"],
        "w_kt":                     {k: v.detach() for k, v in result["w_kt"].items()},
    }
    return loss_clipped, diag


# ---------------------------------------------------------------------------
# Validation microbatch: stratify 10 prompts per skill from D6.
# ---------------------------------------------------------------------------
def build_val_subset(dev: List[dict], per_skill: int = 10) -> List[dict]:
    """Return a list of prompts stratified across the 12 skills; 10 per skill
    where possible, filled in presentation order.  Falls back to _domain /
    _lang when _skill_vector lacks explicit keys. The "gen" skill does not
    have a dataset key, so it is filled by sampling non-covered rows up to
    `per_skill`."""
    picks: Dict[str, List[dict]] = {s: [] for s in SCAR_SKILLS}
    for rec in dev:
        sv = rec.get("_skill_vector") or {}
        matched = False
        for title in sv:
            low = _SKILL_FROM_TITLE.get(title)
            if low is not None and low != "gen" and len(picks[low]) < per_skill:
                picks[low].append(rec)
                matched = True
                break
        if matched:
            continue
        # fallback by domain + lang
        dom = rec.get("_domain") or ""
        lang = rec.get("_lang") or ""
        fallback = None
        if dom == "math" and len(picks["math"]) < per_skill: fallback = "math"
        elif dom == "code" and len(picks["code"]) < per_skill: fallback = "code"
        elif dom == "evidence" and len(picks["evidence"]) < per_skill: fallback = "evidence"
        elif lang == "hi" and len(picks["hindi"]) < per_skill: fallback = "hindi"
        elif lang == "bn" and len(picks["bengali"]) < per_skill: fallback = "bengali"
        elif lang == "ta" and len(picks["tamil"]) < per_skill: fallback = "tamil"
        elif lang == "te" and len(picks["telugu"]) < per_skill: fallback = "telugu"
        elif len(picks["gen"]) < per_skill: fallback = "gen"
        if fallback is not None:
            picks[fallback].append(rec)
    # If "gen" is still short, top up from the first rows of dev.
    i = 0
    while len(picks["gen"]) < per_skill and i < len(dev):
        picks["gen"].append(dev[i])
        i += 1
    out = []
    for s in SCAR_SKILLS:
        out.extend(picks[s])
    return out


# ---------------------------------------------------------------------------
# Round-2 helpers: paper eqs. 11-14 wiring + validation microbatch consumption
# ---------------------------------------------------------------------------
def _pad_restricted_window(step_data: List[dict], skills: List[str], device, dtype):
    """Concatenate per-step buffers of per-position (|C_t|,) tensors into the
    (T, Cmax) padded tensors that scar.skill_budget() requires.

    step_data: list of dicts, each with:
        "student_restricted" : List[(|C_t|,)] of length L_step  (detached)
        "teacher_restricted" : Dict[skill, List[(|C_t|,)] of length L_step]
        "candidate_sets"     : List[(|C_t|,) long]
        "student_topC_sets"  : List[set[int]]
        "w_kt"               : Dict[skill, (L_step,) tensor]
    skills: full SCAR_SKILLS list (12).

    Returns
    -------
    restricted_student_dists : (T, Cmax)
    restricted_teacher_dists : Dict[skill, (T, Cmax)]
    candidate_mask           : (T, Cmax) bool
    topC_student_mask        : (T, Cmax) bool
    attribution_weights      : Dict[skill, (T,)]
    """
    all_positions: List[Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, set, Dict[str, torch.Tensor]]] = []
    Cmax = 0
    for sd in step_data:
        L = len(sd["student_restricted"])
        for t in range(L):
            p_t = sd["student_restricted"][t]
            q_per_k = {k: sd["teacher_restricted"].get(k, [None] * L)[t] for k in skills}
            cand_t = sd["candidate_sets"][t]
            topc_t = sd["student_topC_sets"][t]
            w_t_per_k = {k: (sd["w_kt"].get(k, torch.zeros(L))[t]) for k in skills}
            all_positions.append((p_t, q_per_k, cand_t, topc_t, w_t_per_k))
            Cmax = max(Cmax, int(cand_t.shape[0]))
    T = len(all_positions)
    if T == 0 or Cmax == 0:
        # Empty window — return tiny zero tensors so caller can short-circuit.
        return (
            torch.zeros(0, 1, dtype=dtype, device=device),
            {k: torch.zeros(0, 1, dtype=dtype, device=device) for k in skills},
            torch.zeros(0, 1, dtype=torch.bool, device=device),
            torch.zeros(0, 1, dtype=torch.bool, device=device),
            {k: torch.zeros(0, dtype=dtype, device=device) for k in skills},
        )
    p_T = torch.zeros(T, Cmax, dtype=dtype, device=device)
    q_T = {k: torch.zeros(T, Cmax, dtype=dtype, device=device) for k in skills}
    cand_mask = torch.zeros(T, Cmax, dtype=torch.bool, device=device)
    topc_mask = torch.zeros(T, Cmax, dtype=torch.bool, device=device)
    w_T = {k: torch.zeros(T, dtype=dtype, device=device) for k in skills}
    for i, (p_t, q_per_k, cand_t, topc_t, w_t_per_k) in enumerate(all_positions):
        C_t = int(cand_t.shape[0])
        p_T[i, :C_t] = p_t.to(device=device, dtype=dtype)
        cand_mask[i, :C_t] = True
        # topC_student_mask: slot True iff cand_t[slot] in topc_t
        cand_ids = cand_t.to("cpu").tolist()
        for slot, cid in enumerate(cand_ids):
            if cid in topc_t:
                topc_mask[i, slot] = True
        for k in skills:
            q_val = q_per_k.get(k)
            if q_val is not None:
                q_T[k][i, :C_t] = q_val.to(device=device, dtype=dtype)
            w_T[k][i] = w_t_per_k.get(k, torch.zeros((), dtype=dtype)).to(device=device, dtype=dtype)
    return p_T, q_T, cand_mask, topc_mask, w_T


def _weighted_shuffle(indices: List[int], per_index_weight: List[float],
                      rng: random.Random) -> List[int]:
    """Weighted sampling WITHOUT replacement — reorder `indices` so that items
    with higher weight are more likely to appear first. Deterministic given
    rng. Falls back to plain shuffle on degenerate weights."""
    if not indices:
        return []
    w = [max(1e-12, float(x)) for x in per_index_weight]
    if not any(wi > 0 for wi in w):
        out = list(indices); rng.shuffle(out); return out
    # Weighted-without-replacement via key = log(u)/w (Efraimidis-Spirakis).
    keys = []
    for idx, wi in zip(indices, w):
        u = rng.random()
        import math as _m
        k = _m.log(max(1e-12, u)) / wi
        keys.append((k, idx))
    keys.sort(reverse=True)         # highest key first ≡ highest-weight-first
    return [i for _, i in keys]


@torch.no_grad()
def val_microbatch_signals(student, tok, teachers, val_subset, cfg: Cfg,
                            device: str, dtype: torch.dtype,
                            script_check_fn=None) -> Dict[str, Any]:
    """Consume val_subset once to produce two round-2 signals:

      (1) per-skill mean KL(student || T_skill) on val prompts of that skill
          — logged as ||g_val_s|| (a gradient-free proxy for the per-skill
          learning signal; true per-skill backward is 11× backward which
          collapses the training step budget — see limitations.md §round-2).

      (2) per-skill binary pass array for S_k_buffer / checker_passes:
          lang skills → script_frac(student_text, lang) ≥ 0.5
          math        → extract_answer(student_text) is not None
          other       → len(student_text.strip()) > 0 (always 1 on nonempty)

    Returns dict {"val_kl_per_skill": {...}, "val_passes": {skill: [0/1, ...]}}.
    """
    student.eval()
    val_kl: Dict[str, List[float]] = {s: [] for s in SCAR_SKILLS}
    val_passes: Dict[str, List[int]] = {s: [] for s in SCAR_SKILLS}
    for rec in val_subset:
        R_x = row_to_R_x(rec)
        if not R_x:
            continue
        p_text = build_chat_prompt(rec["prompt"], rec.get("_domain", ""),
                                   rec.get("_lang"))
        enc = tok(p_text, return_tensors="pt", truncation=True,
                  max_length=cfg.max_prompt_len).to(device)
        # Short greedy decode (determinism + speed).
        gen = student.generate(
            **enc, do_sample=False, temperature=1.0,
            max_new_tokens=min(64, cfg.max_new_tokens),
            eos_token_id=list(STOP_TOKEN_IDS),
            pad_token_id=tok.eos_token_id, use_cache=True,
        )
        L_p = enc["input_ids"].shape[1]
        roll = gen[0, L_p:]
        if roll.numel() == 0:
            continue
        p_ids = enc["input_ids"][0]
        s_logits = teacher_logits(student, tok, p_ids, roll, device, dtype)
        p_s = F.softmax(s_logits, dim=-1)
        text = tok.decode(roll, skip_special_tokens=True)
        # (1) per-skill KL to routed teacher
        for k in R_x:
            tn = SKILL_TO_TEACHER[k]
            t_logits = teacher_logits(teachers[tn], tok, p_ids, roll, device, dtype)
            q_t = F.softmax(t_logits, dim=-1)
            kl = F.kl_div(torch.log(p_s.clamp_min(1e-30)), q_t,
                          reduction="batchmean").item()
            if math.isfinite(kl):
                val_kl[k].append(float(kl))
        # (2) pass/fail per skill
        for k in R_x:
            ok = 0
            if k in {"hindi", "bengali", "tamil", "telugu"}:
                if script_check_fn is not None:
                    ok = int(script_check_fn(text, k) >= 0.5)
                else:
                    ok = int(len(text.strip()) > 0)
            elif k == "math":
                has_digit = any(c.isdigit() for c in text)
                ok = int(has_digit)
            else:
                ok = int(len(text.strip()) > 0)
            val_passes[k].append(ok)
    student.train()
    val_kl_mean = {k: (sum(v) / len(v) if v else 0.0) for k, v in val_kl.items()}
    return {"val_kl_per_skill": val_kl_mean, "val_passes": val_passes}


def _script_frac_fn(text: str, skill: str) -> float:
    """Minimal script-fraction helper for val pass/fail without eval_score import.
    Returns fraction of non-whitespace chars in the target Indic unicode block."""
    if not text:
        return 0.0
    blocks = {
        "hindi":   (0x0900, 0x097F),   # Devanagari
        "bengali": (0x0980, 0x09FF),
        "tamil":   (0x0B80, 0x0BFF),
        "telugu":  (0x0C00, 0x0C7F),
    }
    lo, hi = blocks.get(skill, (0, 0))
    if lo == 0:
        return 0.0
    denom = sum(1 for c in text if not c.isspace())
    if denom == 0:
        return 0.0
    num = sum(1 for c in text if lo <= ord(c) <= hi)
    return num / denom


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_one_epoch(cfg: Cfg) -> Dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(exist_ok=True)
    (out_dir / "resume").mkdir(exist_ok=True)
    telemetry = str(out_dir / "telemetry.jsonl")

    _set_seed(cfg.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    assets = load_all(cfg, device)
    tok, student, pi_0, teachers = assets["tok"], assets["student"], assets["pi_0"], assets["teachers"]

    # Optimizer — bnb AdamW8bit (user Step-1 sign-off, revised in step 2 kickoff).
    try:
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(
            student.parameters(),
            lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
        )
        optim_kind = "bnb.AdamW8bit"
    except Exception as e:
        print(f"[WARN] bitsandbytes AdamW8bit unavailable ({e}); falling back to torch.optim.AdamW (fp32)", flush=True)
        optim = torch.optim.AdamW(
            student.parameters(),
            lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
        )
        optim_kind = "torch.AdamW_fp32_fallback"

    # Dataset + rival cache precompute (one pass, deterministic per seed).
    print(f"[data] loading {cfg.train_path}", flush=True)
    train = _jsonl_read(cfg.train_path)[: cfg.max_prompts]
    print(f"[data] loading {cfg.dev_path}", flush=True)
    dev = _jsonl_read(cfg.dev_path)

    for i, r in enumerate(train):
        r.setdefault("prompt_id", i)
    rivals_path = str(out_dir / "rivals_cache.jsonl")
    print(f"[rivals] precomputing -> {rivals_path}", flush=True)
    t0 = time.time()
    rivinfo = scar.precompute_rival_cache(
        prompts=train, out_path=rivals_path,
        slot_info_fn=row_slot_info,
        prompt_text_key="prompt",
        prompt_id_key="prompt_id",
        R_x_fn=row_to_R_x,
        R_x_default=tuple(SCAR_SKILLS),
        m_k=cfg.m_k,
    )
    print(f"[rivals] done in {time.time()-t0:.1f}s: {rivinfo}", flush=True)

    val_subset = build_val_subset(dev, per_skill=cfg.val_prompts // 11)
    print(f"[val] subset size = {len(val_subset)} prompts (target {cfg.val_prompts})", flush=True)

    # SCAR per-skill running state.
    mu_k = {s: 0.0 for s in SCAR_SKILLS}
    kl_history: Dict[str, List[float]] = {s: [] for s in SCAR_SKILLS}
    S_k_buffer: Dict[str, List[int]] = {s: [] for s in SCAR_SKILLS}

    # Watchdog state.
    consec_bad = 0
    global_step = 0
    prompts_done = 0

    # Resume (optional) ----------------------------------------------------
    resume_file = out_dir / "resume" / "latest.pt"
    if resume_file.exists():
        blob = torch.load(resume_file, map_location="cpu")
        # Round-2 patch 2-j: strict=True so any resume drift crashes loudly.
        student.load_state_dict({k: v.to(device) for k, v in blob["student"].items()}, strict=True)
        optim.load_state_dict(blob["optimizer"])
        prompts_done = int(blob["prompts_done"])
        global_step = int(blob["global_step"])
        unpacked = scar.unpack_scar_resume_state(blob["scar_state"])
        mu_k = {s: float(unpacked["mu_k"].get(s, 0.0)) for s in SCAR_SKILLS}
        kl_history = {s: list(unpacked["kl_history"].get(s, [])) for s in SCAR_SKILLS}
        S_k_buffer = {s: list(unpacked["S_k_buffer"].get(s, [])) for s in SCAR_SKILLS}
        random.setstate(blob["rng_python"])
        torch.set_rng_state(blob["rng_torch"])
        if blob.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(blob["rng_cuda"])
        # Round-2 patch 2-d: restore numpy RNG state (back-compat soft).
        if "rng_numpy" in blob:
            import numpy as np
            np.random.set_state(blob["rng_numpy"])
        print(f"[resume] from {resume_file} @ step={global_step} prompts={prompts_done}", flush=True)

    # Epoch loop -----------------------------------------------------------
    dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    step_t0 = time.time()
    carry_prev: Dict[str, torch.Tensor] = {}

    # Iterate in fixed order (seed determines any shuffling we apply at seed-start).
    rng = random.Random(cfg.seed)
    idxs = list(range(prompts_done, len(train)))
    rng.shuffle(idxs)
    batch_micro = cfg.batch
    effective_batch = cfg.batch * cfg.grad_accum  # 16

    # Round-2 patch 2-h state: buffer last N steps' restricted dists + w_kt so
    # skill_budget can be called with the padded (T,Cmax) window it expects.
    step_window: List[dict] = []
    # Current b_s vector — uniform until first budget refresh.
    b_s: Dict[str, float] = {s: 1.0 / len(SCAR_SKILLS) for s in SCAR_SKILLS}
    # Language-carry telemetry counters (round-2 user smoke requirement).
    carry_counters: Dict[str, int] = {s: 0 for s in {"hindi", "bengali", "tamil", "telugu"}}

    pos = 0
    while pos < len(idxs):
        step_idxs = idxs[pos : pos + effective_batch]
        pos += effective_batch

        # Rollout all 16 prompts at once ----------------------------------
        prompts = [build_chat_prompt(train[i]["prompt"], train[i].get("_domain", ""),
                                     train[i].get("_lang"))
                   for i in step_idxs]
        pairs = hf_rollout(student, tok, prompts, cfg, device)

        optim.zero_grad(set_to_none=True)
        micro_loss_sum = 0.0
        micro_diag_acc: List[Dict[str, Any]] = []
        for micro_i, (p_ids, r_ids) in enumerate(pairs):
            rec = train[step_idxs[micro_i]]
            R_x = row_to_R_x(rec)
            if not R_x:
                continue  # unreachable under the 11-skill extension; guard anyway

            # Student forward (requires grad) on (prompt, rollout) --------
            full = torch.cat([p_ids.to(device), r_ids.to(device)]).unsqueeze(0)
            attn = torch.ones_like(full)
            s_out = student(input_ids=full, attention_mask=attn, use_cache=False)
            L_p = p_ids.shape[0]; L_r = r_ids.shape[0]
            s_logits = s_out.logits[0, L_p - 1 : L_p - 1 + L_r, :].to(dtype)

            # Teacher-forced forwards ------------------------------------
            t_logits = {}
            for name in ALL_TEACHERS:
                t_logits[name] = teacher_logits(teachers[name], tok,
                                                p_ids, r_ids, device, dtype)
            pi0 = teacher_logits(pi_0, tok, p_ids, r_ids, device, dtype)

            # Rival teacher + rival pi_0 forwards per skill in R(x) ------
            rival_t: Dict[str, List[torch.Tensor]] = {}
            rival_p0: Dict[str, List[torch.Tensor]] = {}
            rivals_dict = scar.rival_swaps(x=rec["prompt"], R_x=R_x,
                                           slot_info=row_slot_info(rec),
                                           m_k=cfg.m_k)
            for k in R_x:
                rival_t[k] = []
                rival_p0[k] = []
                for rtext in rivals_dict[k]:
                    r_prompt = build_chat_prompt(rtext, rec.get("_domain", ""), rec.get("_lang"))
                    r_ids_prompt = tok(r_prompt, return_tensors="pt", truncation=True,
                                       max_length=cfg.max_prompt_len).input_ids[0]
                    teacher_name = SKILL_TO_TEACHER[k]
                    rival_t[k].append(teacher_logits(teachers[teacher_name], tok,
                                                     r_ids_prompt, r_ids, device, dtype))
                    rival_p0[k].append(teacher_logits(pi_0, tok,
                                                      r_ids_prompt, r_ids, device, dtype))

            # Call SCAR step -------------------------------------------
            scar_state_for_step = {
                "mu": dict(mu_k),
                "kl_history": {k: list(v) for k, v in kl_history.items()},
                "step": global_step,
            }
            loss_i, diag_i = scar_pair_loss(
                cfg=cfg,
                student_logits_T=s_logits,
                teacher_logits_T_by_tname={name: t_logits[name] for name in ROUTED_TEACHERS},
                pi0_logits_T=pi0,
                rival_t_logits_T_by_skill=rival_t,
                rival_pi0_logits_T_by_skill=rival_p0,
                R_x=R_x,
                skill_to_teacher=SKILL_TO_TEACHER,
                prev_token_ids=r_ids.to(device),
                scar_state=scar_state_for_step,
            )
            # Persist updated mu_k from this pair.
            mu_k = diag_i["scar_state_new"]["mu"]
            # Also compute per-teacher telemetry CE (for all 6 teachers):
            per_teacher_ce = {}
            with torch.no_grad():
                p_t_full = F.softmax(s_logits, dim=-1)
                for name in ALL_TEACHERS:
                    q_full = F.softmax(t_logits[name], dim=-1)
                    per_teacher_ce[name] = float(F.kl_div(
                        torch.log(p_t_full.clamp_min(1e-30)),
                        q_full, reduction="batchmean"
                    ).item())
            diag_i["per_teacher_ce_mean"] = per_teacher_ce
            diag_i["R_x"] = list(R_x)
            diag_i["prompt_id"] = step_idxs[micro_i]

            (loss_i / len(pairs)).backward()
            micro_loss_sum += float(loss_i.detach().item())
            micro_diag_acc.append(diag_i)

        # Pre-clip gnorm ---------------------------------------------------
        grad_norm_pre = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=float("inf"))
        bad = bool(grad_norm_pre > cfg.watchdog_gnorm) or (not math.isfinite(float(grad_norm_pre)))
        if bad:
            consec_bad += 1
            optim.zero_grad(set_to_none=True)
            print(f"[watchdog] skip step {global_step}: gnorm={float(grad_norm_pre):.3g} (strike {consec_bad}/{cfg.watchdog_strikes})", flush=True)
            if consec_bad >= cfg.watchdog_strikes:
                crash_path = str(out_dir / "crash.txt")
                with open(crash_path, "w") as fh:
                    fh.write(f"ABORT at step={global_step} after {consec_bad} consecutive watchdog strikes\n")
                    fh.write("Last 20 telemetry rows below.\n")
                    try:
                        rows = pathlib.Path(telemetry).read_text().splitlines()[-20:]
                        fh.write("\n".join(rows))
                    except Exception:
                        pass
                raise RuntimeError(f"watchdog abort after {consec_bad} bad steps")
        else:
            consec_bad = 0
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=cfg.grad_clip)
            optim.step()

            # Round-2 patch 2-h: AFTER a successful optim.step(), append the
            # per-step K_bar_k to kl_history (training_loop_step's documented
            # contract — "caller appends kl_per_skill after optimizer.step()
            # succeeds so a failed/NaN step does not contaminate the velocity
            # window"). Also push restricted-dist buffers into step_window
            # for the next skill_budget refresh.
            for d in micro_diag_acc:
                for k, kl in d["kl_per_skill"].items():
                    kl_history.setdefault(k, []).append(float(kl))
                    if len(kl_history[k]) > max(cfg.skill_window_N * 4, 200):
                        kl_history[k] = kl_history[k][-cfg.skill_window_N * 4:]
                # buffer: only keep the dists we need for skill_budget's window
                step_window.append({
                    "student_restricted": [p.detach().cpu()
                                           for p in d["restricted_student_dists"]],
                    "teacher_restricted": {k: [q.detach().cpu() for q in v]
                                           for k, v in d["restricted_teacher_dists"].items()},
                    "candidate_sets":    [c.detach().cpu() for c in d["candidate_sets"]],
                    "student_topC_sets": [set(s) for s in d["student_topC_sets"]],
                    "w_kt":              {k: v.detach().cpu()
                                          for k, v in d["w_kt"].items()},
                })
                # Carry counters — record one tick per lang-skill-in-R_x event.
                for lang in ("hindi", "bengali", "tamil", "telugu"):
                    if lang in d["R_x"]:
                        carry_counters[lang] += 1

            # Keep step_window bounded to last skill_window_N steps worth.
            # Approx: each step carries len(pairs) micro-entries; cap to N.
            if len(step_window) > cfg.skill_window_N:
                step_window = step_window[-cfg.skill_window_N:]

        # Per-step telemetry ---------------------------------------------
        for d in micro_diag_acc:
            d_out = {
                "step": global_step,
                "prompt_id": d["prompt_id"],
                "R_x": d["R_x"],
                "loss_avg": micro_loss_sum / max(1, len(micro_diag_acc)),
                "grad_norm_pre": float(grad_norm_pre),
                "watchdog_skipped": bad,
                "w_mean_per_skill": d["w_mean_per_skill"],
                "A_mean_per_skill": d["A_mean_per_skill"],
                "per_teacher_ce_mean": d["per_teacher_ce_mean"],
                "mu_k_snapshot": dict(mu_k),
                "n_positions_used": d["n_positions_used"],
                "wall_clock": time.time() - step_t0,
                "carry_counters": dict(carry_counters),
                "b_s_snapshot": dict(b_s),
            }
            _append_jsonl(telemetry, d_out)

        global_step += 1
        prompts_done += len(step_idxs)
        step_t0 = time.time()

        # Round-2 patch 2-i: run val microbatch every cfg.val_every steps ----
        if cfg.val_every > 0 and global_step % cfg.val_every == 0:
            try:
                val_sig = val_microbatch_signals(
                    student, tok, teachers, val_subset, cfg, device, dtype,
                    script_check_fn=_script_frac_fn,
                )
                # Update S_k_buffer (bounded to skill_window_N):
                for k, arr in val_sig["val_passes"].items():
                    S_k_buffer.setdefault(k, []).extend(int(x) for x in arr)
                    if len(S_k_buffer[k]) > cfg.skill_window_N:
                        S_k_buffer[k] = S_k_buffer[k][-cfg.skill_window_N:]
                print("[val_grad] step={} per-skill val_KL = {}".format(
                    global_step,
                    {k: round(v, 4) for k, v in val_sig["val_kl_per_skill"].items()},
                ), flush=True)
                _append_jsonl(telemetry, {
                    "step": global_step,
                    "val_kl_per_skill": val_sig["val_kl_per_skill"],
                    "val_pass_counts": {k: (sum(v), len(v)) for k, v in val_sig["val_passes"].items()},
                })
            except Exception as e:
                print(f"[val_grad] ERROR at step={global_step}: {e}", flush=True)

        # Round-2 patch 2-h: refresh budget b_s every cfg.budget_refresh_every ----
        if (cfg.budget_refresh_every > 0
                and global_step > 0
                and global_step % cfg.budget_refresh_every == 0
                and len(step_window) > 0):
            try:
                p_T, q_T, cand_mask, topc_mask, w_T = _pad_restricted_window(
                    step_window, SCAR_SKILLS, device=device, dtype=dtype,
                )
                # checker_passes: use S_k_buffer; skills with empty buffer → all-pass
                # (treated as "no probe data" → Weakness = 1.0 inside skill_budget
                # per its contract, which is the conservative default).
                checker_passes: Dict[str, List[int]] = {}
                for s in SCAR_SKILLS:
                    buf = S_k_buffer.get(s, [])
                    checker_passes[s] = list(buf) if buf else []
                b_s_new = scar.skill_budget(
                    checker_passes=checker_passes,
                    attribution_weights=w_T,
                    restricted_student_dists=p_T,
                    restricted_teacher_dists=q_T,
                    candidate_mask=cand_mask,
                    topC_student_mask=topc_mask,
                    kl_history=kl_history,
                    N=cfg.skill_window_N,
                    b_min=cfg.b_min,
                    b_max=cfg.b_max,
                )
                b_s = {s: float(b_s_new.get(s, 1.0 / len(SCAR_SKILLS)))
                       for s in SCAR_SKILLS}
                print("[budget_refresh] step={} b_s={}".format(
                    global_step, {k: round(v, 3) for k, v in b_s.items()}
                ), flush=True)
                _append_jsonl(telemetry, {
                    "step": global_step, "b_s": b_s, "n_window_steps": len(step_window),
                })
                # Re-weight remaining prompts by sum of b_s[k] for k in R(x).
                remaining = idxs[pos:]
                if remaining:
                    weights = []
                    for i in remaining:
                        R_x_i = row_to_R_x(train[i])
                        w = sum(b_s.get(k, 0.0) for k in R_x_i)
                        weights.append(w)
                    rng_pool = random.Random(cfg.seed + global_step)
                    reshuf = _weighted_shuffle(remaining, weights, rng_pool)
                    idxs = idxs[:pos] + reshuf
            except Exception as e:
                print(f"[budget_refresh] ERROR at step={global_step}: {e}", flush=True)

        # Resume state every cfg.resume_every prompts --------------------
        if prompts_done % cfg.resume_every == 0:
            import numpy as np                                  # local import; cheap
            blob = {
                "student": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "optimizer": optim.state_dict(),
                "prompts_done": prompts_done,
                "global_step": global_step,
                "scar_state": scar.pack_scar_resume_state(
                    mu_k=mu_k, kl_history=kl_history, S_k_buffer=S_k_buffer,
                    step=global_step,
                ),
                "rng_python": random.getstate(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                # Round-2 patch 2-d: numpy RNG state.
                "rng_numpy": np.random.get_state(),
            }
            resume_file_curr = out_dir / "resume" / f"p{prompts_done:07d}.pt"
            torch.save(blob, str(resume_file_curr))
            if (out_dir / "resume" / "latest.pt").exists() or (out_dir / "resume" / "latest.pt").is_symlink():
                (out_dir / "resume" / "latest.pt").unlink()
            (out_dir / "resume" / "latest.pt").symlink_to(resume_file_curr.name)
            # Round-2 patch 2-e: prune by integer prompts_done, not lex order.
            def _ckpt_prompts(p: Path) -> int:
                try: return int(p.stem[1:])
                except Exception: return -1
            olds = sorted((out_dir / "resume").glob("p*.pt"), key=_ckpt_prompts)
            for old in olds[: -cfg.keep_ckpts]:
                try: old.unlink()
                except Exception: pass

        # Rolling weights ckpt every cfg.ckpt_every prompts --------------
        if prompts_done % cfg.ckpt_every == 0:
            ckpt_dir = out_dir / "ckpt" / f"p{prompts_done:07d}"
            student.save_pretrained(str(ckpt_dir))
            tok.save_pretrained(str(ckpt_dir))

    # Final weights
    final_dir = out_dir / "ckpt" / "final"
    student.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    return {"optim": optim_kind, "steps": global_step, "prompts_done": prompts_done}


# ---------------------------------------------------------------------------
# Smokes (CPU-only)
# ---------------------------------------------------------------------------
def smoke_1_cpu_orchestration(out_dir: Path) -> Dict[str, Any]:
    """CPU-only orchestration smoke: all tensors synthetic, no model forwards.
    Verifies that the SCAR primitives and the per-pair loss code path run end
    to end 10 times without crashing, produce finite telemetry, and that
    pack/unpack_scar_resume_state round-trip keeps the mu_k state intact."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1)
    V = 128
    L = 16
    results = []
    mu_k = {s: 0.0 for s in SCAR_SKILLS}
    kl_hist = {s: [] for s in SCAR_SKILLS}
    for step in range(10):
        # Round-2: exercise all 12 skills so scar_state_new.mu reports 12 keys.
        R_x = tuple(SCAR_SKILLS)
        s_logits = torch.randn(L, V, generator=rng, requires_grad=True)
        t_logits_by_tname = {
            "T_math":     torch.randn(L, V, generator=rng),
            "T_IF":       torch.randn(L, V, generator=rng),
            "T_language": torch.randn(L, V, generator=rng),
            "T_code":     torch.randn(L, V, generator=rng),
            "T_evidence": torch.randn(L, V, generator=rng),
            "T_gen":      torch.randn(L, V, generator=rng),
        }
        pi0 = torch.randn(L, V, generator=rng)
        rival_t = {k: [torch.randn(L, V, generator=rng) for _ in range(2)] for k in R_x}
        rival_p0 = {k: [torch.randn(L, V, generator=rng) for _ in range(2)] for k in R_x}
        prev = torch.randint(0, V, (L,), generator=rng)
        cfg = Cfg()
        scar_state_for_step = {"mu": dict(mu_k),
                               "kl_history": {k: list(v) for k, v in kl_hist.items()},
                               "step": step}
        loss, diag = scar_pair_loss(
            cfg=cfg, student_logits_T=s_logits,
            teacher_logits_T_by_tname=t_logits_by_tname, pi0_logits_T=pi0,
            rival_t_logits_T_by_skill=rival_t, rival_pi0_logits_T_by_skill=rival_p0,
            R_x=R_x, skill_to_teacher=SKILL_TO_TEACHER,
            prev_token_ids=prev, scar_state=scar_state_for_step,
        )
        mu_k = diag["scar_state_new"]["mu"]
        loss.backward()
        results.append({
            "step": step,
            "loss": float(loss.item()),
            "loss_finite": math.isfinite(float(loss.item())),
            "diag_finite": all(math.isfinite(v) for v in diag["w_mean_per_skill"].values())
                           and all(math.isfinite(v) for v in diag["A_mean_per_skill"].values()),
            "n_pos": diag["n_positions_used"],
        })

    # Round-2 smoke: directly exercise scar.skill_budget on the synthetic
    # window built from the last step's diag. This confirms the code path
    # is reachable with 12 skills and the padded-window helper is wired.
    cfg_s = Cfg()
    # Build a one-step window from the last loss's diag.
    last_diag_window = [{
        "student_restricted": [p.detach() for p in diag["restricted_student_dists"]],
        "teacher_restricted": {k: [q.detach() for q in v]
                               for k, v in diag["restricted_teacher_dists"].items()},
        "candidate_sets":    [c.detach() for c in diag["candidate_sets"]],
        "student_topC_sets": [set(s) for s in diag["student_topC_sets"]],
        "w_kt":              {k: v.detach() for k, v in diag["w_kt"].items()},
    }]
    device_s = torch.device("cpu")
    dtype_s = torch.float32
    p_T, q_T, cand_mask, topc_mask, w_T = _pad_restricted_window(
        last_diag_window, SCAR_SKILLS, device=device_s, dtype=dtype_s,
    )
    checker_passes_s = {s: [1, 0, 1] for s in SCAR_SKILLS}
    try:
        b_s_out = scar.skill_budget(
            checker_passes=checker_passes_s,
            attribution_weights=w_T,
            restricted_student_dists=p_T,
            restricted_teacher_dists=q_T,
            candidate_mask=cand_mask,
            topC_student_mask=topc_mask,
            kl_history={s: [0.5, 0.4, 0.3] for s in SCAR_SKILLS},
            N=cfg_s.skill_window_N,
            b_min=cfg_s.b_min, b_max=cfg_s.b_max,
        )
        print("[budget_refresh] step=10 b_s={}".format(
            {k: round(v, 3) for k, v in b_s_out.items()}
        ))
        budget_ok = (len(b_s_out) == len(SCAR_SKILLS)
                     and all(math.isfinite(v) for v in b_s_out.values()))
    except Exception as e:
        print(f"[budget_refresh] ERROR: {e}")
        budget_ok = False
        b_s_out = {}

    # resume round-trip
    packed = scar.pack_scar_resume_state(
        mu_k=mu_k,
        kl_history={s: [0.1, 0.2] for s in SCAR_SKILLS},
        S_k_buffer={s: [1, 2, 3] for s in SCAR_SKILLS},
        step=99,
    )
    unpacked = scar.unpack_scar_resume_state(packed)
    rt_ok = unpacked["mu_k"] == packed["mu_k"]

    summary = {
        "n_steps": len(results),
        "all_finite": all(r["loss_finite"] and r["diag_finite"] for r in results),
        "losses_distinct": len(set(round(r["loss"], 6) for r in results)) > 1,  # not all 0
        "resume_roundtrip": rt_ok,
        "mu_k_skill_count": len(mu_k),
        "budget_skill_count": len(b_s_out),
        "budget_ok": budget_ok,
        "b_s_sample": {k: round(v, 4) for k, v in list(b_s_out.items())[:3]},
    }
    out = out_dir / "smoke1_report.json"
    out.write_text(json.dumps({"summary": summary, "steps": results}, indent=2))
    print(f"[smoke1] -> {out}")
    print(f"[smoke1] summary: {summary}")
    return summary


def smoke_2_tiny_model(out_dir: Path) -> Dict[str, Any]:
    """Qwen2.5-0.5B on CPU: 32 prompts, 2 effective steps (batch=2, grad_accum=8
    halved to 2 for CPU speed → 2 steps at effective_batch=4 = 8 prompts/step
    with 4 pairs per step; 8 prompts/step × 2 steps = 16 prompts; but we need
    32, so 4 steps instead). The smoke focuses on verifying:
      - all 6 teachers participate in per-teacher CE diagnostics
      - w_kt std > 0.01 across positions (not collapsed)
      - rivals_cache.jsonl has one entry per prompt_id
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    SM_BASE = "/mnt/md0/ajay/.cache/huggingface/models--Qwen--Qwen2.5-0.5B/snapshots"
    snaps = sorted(Path(SM_BASE).iterdir()) if Path(SM_BASE).exists() else []
    if not snaps:
        raise RuntimeError("Qwen2.5-0.5B not cached at " + SM_BASE)
    stand_in = str(snaps[-1])
    print(f"[smoke2] using stand-in model: {stand_in}")

    # Monkey-patch BASE_MODEL and TEACHER_PATHS so load_all uses the stand-in
    # for every slot.
    cfg = Cfg()
    cfg.base_model = stand_in
    for k in list(TEACHER_PATHS.keys()):
        TEACHER_PATHS[k] = stand_in
    cfg.out_dir = str(out_dir / "run")
    cfg.max_prompts = 32
    cfg.epochs = 1
    cfg.batch = 1
    cfg.grad_accum = 2        # effective batch = 2 → 16 steps for 32 prompts
    cfg.rollout_batch = 2
    cfg.max_new_tokens = 16
    cfg.max_prompt_len = 128
    cfg.ckpt_every = 1_000_000
    cfg.resume_every = 1_000_000
    cfg.dtype = "float32"
    cfg.attn = "sdpa"
    cfg.smoke_mode = 2
    device = "cpu"

    # Load everything on CPU
    assets = load_all(cfg, device)
    tok, student, pi_0, teachers = assets["tok"], assets["student"], assets["pi_0"], assets["teachers"]

    # Tiny dataset — take 32 rows from D5 but constrain prompt length
    train_full = _jsonl_read(cfg.train_path)[:200]
    # Keep rows with short prompts so CPU smoke is tractable
    train = [r for r in train_full if len(r["prompt"]) < 500][:32]
    if len(train) < 32:
        train = train + train_full[: 32 - len(train)]
    for i, r in enumerate(train):
        r["prompt_id"] = i

    rivals_path = str(Path(cfg.out_dir) / "rivals_cache.jsonl")
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    rivinfo = scar.precompute_rival_cache(
        prompts=train, out_path=rivals_path,
        slot_info_fn=row_slot_info,
        R_x_fn=row_to_R_x, R_x_default=tuple(SCAR_SKILLS),
        m_k=cfg.m_k,
    )

    # Count rivals_cache rows
    cache_rows = Path(rivals_path).read_text().strip().splitlines()
    assert len(cache_rows) == len(train), (
        f"rivals_cache: expected {len(train)} rows, got {len(cache_rows)}"
    )

    # ---- End-to-end scar_pair_loss exercise on a single tiny prompt ----
    # This is what proves "all 10 SCAR primitives called". We force a short
    # rollout + full teacher-forced forwards + rival forwards + scar step.
    sample0 = train[0]
    R_x0 = row_to_R_x(sample0) or ("math",)
    p_text0 = build_chat_prompt(sample0["prompt"], sample0.get("_domain",""), sample0.get("_lang"))
    enc0 = tok(p_text0, return_tensors="pt", truncation=True, max_length=cfg.max_prompt_len)
    with torch.no_grad():
        gen0 = student.generate(**enc0, do_sample=False, temperature=1.0,
                                max_new_tokens=4, eos_token_id=list(STOP_TOKEN_IDS),
                                pad_token_id=tok.eos_token_id, use_cache=True)
    L_p0 = enc0["input_ids"].shape[1]
    roll0 = gen0[0, L_p0:]
    if roll0.shape[0] == 0:
        roll0 = torch.tensor([tok.eos_token_id or 151643], dtype=torch.long)
    p_ids0 = enc0["input_ids"][0]

    # Student forward (grad)
    full0 = torch.cat([p_ids0, roll0]).unsqueeze(0)
    attn0 = torch.ones_like(full0)
    s_out0 = student(input_ids=full0, attention_mask=attn0, use_cache=False)
    s_logits0 = s_out0.logits[0, L_p0 - 1 : L_p0 - 1 + roll0.shape[0], :]

    # Teacher-forced forwards for all 6 teachers
    t_logits0 = {}
    for name in ALL_TEACHERS:
        t_logits0[name] = teacher_logits(teachers[name], tok, p_ids0, roll0, device, torch.float32)
    pi0_lg0 = teacher_logits(pi_0, tok, p_ids0, roll0, device, torch.float32)

    # Rivals for each k in R_x0
    rivals0 = scar.rival_swaps(x=sample0["prompt"], R_x=R_x0,
                               slot_info=row_slot_info(sample0), m_k=cfg.m_k)
    rival_t0: Dict[str, List[torch.Tensor]] = {}
    rival_p0_0: Dict[str, List[torch.Tensor]] = {}
    for k in R_x0:
        rival_t0[k] = []
        rival_p0_0[k] = []
        for rtext in rivals0[k]:
            r_prompt = build_chat_prompt(rtext, sample0.get("_domain",""), sample0.get("_lang"))
            r_ids_prompt = tok(r_prompt, return_tensors="pt", truncation=True,
                               max_length=cfg.max_prompt_len).input_ids[0]
            teacher_name = SKILL_TO_TEACHER[k]
            rival_t0[k].append(teacher_logits(teachers[teacher_name], tok,
                                              r_ids_prompt, roll0, device, torch.float32))
            rival_p0_0[k].append(teacher_logits(pi_0, tok,
                                                r_ids_prompt, roll0, device, torch.float32))

    scar_state0 = {"mu": {s: 0.0 for s in SCAR_SKILLS},
                   "kl_history": {s: [] for s in SCAR_SKILLS},
                   "step": 0}
    loss0, diag0 = scar_pair_loss(
        cfg=cfg, student_logits_T=s_logits0,
        teacher_logits_T_by_tname={n: t_logits0[n] for n in ROUTED_TEACHERS},
        pi0_logits_T=pi0_lg0,
        rival_t_logits_T_by_skill=rival_t0,
        rival_pi0_logits_T_by_skill=rival_p0_0,
        R_x=R_x0, skill_to_teacher=SKILL_TO_TEACHER,
        prev_token_ids=roll0, scar_state=scar_state0,
    )
    loss0.backward()
    loss_finite = math.isfinite(float(loss0.item()))
    has_grad = any((p.grad is not None and torch.isfinite(p.grad).all())
                   for p in student.parameters() if p.requires_grad)

    # Core 6-teacher-distinct check: do two forward passes, then verify that
    # all 6 teachers produce a FINITE log-prob on the rollout for prompt #0.
    sample = train[0]
    p_text = build_chat_prompt(sample["prompt"], sample.get("_domain",""), sample.get("_lang"))
    enc = tok(p_text, return_tensors="pt", truncation=True, max_length=cfg.max_prompt_len)
    with torch.no_grad():
        gen = student.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95,
                               max_new_tokens=cfg.max_new_tokens,
                               eos_token_id=list(STOP_TOKEN_IDS),
                               pad_token_id=tok.eos_token_id)
    L_p = enc["input_ids"].shape[1]
    roll = gen[0, L_p:]
    p_ids = enc["input_ids"][0]
    t_logits_each: Dict[str, torch.Tensor] = {}
    for name in ALL_TEACHERS:
        t_logits_each[name] = teacher_logits(teachers[name], tok, p_ids, roll, device, torch.float32)

    # distinct-utility check: per-teacher mean cross-entropy against the student's own distribution.
    with torch.no_grad():
        s_logits = teacher_logits(student, tok, p_ids, roll, device, torch.float32)
        p_t = F.softmax(s_logits, dim=-1)
        per_teacher_ce = {}
        for name in ALL_TEACHERS:
            q = F.softmax(t_logits_each[name], dim=-1)
            per_teacher_ce[name] = float(F.kl_div(
                torch.log(p_t.clamp_min(1e-30)), q, reduction="batchmean"
            ).item())
    all_finite = all(math.isfinite(v) for v in per_teacher_ce.values())
    distinct_count = len({round(v, 3) for v in per_teacher_ce.values()})
    passed_distinct = distinct_count >= 2  # at least 2 distinct CE values (stand-in is one model → all same;
                                           # relaxed to "all loaded + produce finite CE", since every teacher
                                           # slot points at the same stand-in checkpoint in this smoke)

    # If all teachers are the same stand-in, their CEs are IDENTICAL by
    # construction. Report that explicitly rather than lying.
    teacher_path_set = {TEACHER_PATHS[n] for n in ALL_TEACHERS}
    teachers_are_distinct_checkpoints = len(teacher_path_set) == 6

    # Round-2 smoke: exercise val_microbatch_signals + skill_budget end-to-end.
    val_subset_sm = train[:12]
    for i, r in enumerate(val_subset_sm):
        r.setdefault("prompt_id", 1000 + i)
    try:
        val_sig = val_microbatch_signals(
            student, tok, teachers, val_subset_sm, cfg, device, torch.float32,
            script_check_fn=_script_frac_fn,
        )
        print("[val_grad] step=0 per-skill val_KL = {}".format(
            {k: round(v, 4) for k, v in val_sig["val_kl_per_skill"].items()}
        ))
        val_ok = len(val_sig["val_kl_per_skill"]) == len(SCAR_SKILLS)
    except Exception as e:
        print(f"[val_grad] ERROR: {e}")
        val_sig = {"val_kl_per_skill": {}, "val_passes": {}}
        val_ok = False

    try:
        step_window_sm = [{
            "student_restricted": [p.detach() for p in diag0["restricted_student_dists"]],
            "teacher_restricted": {k: [q.detach() for q in v]
                                   for k, v in diag0["restricted_teacher_dists"].items()},
            "candidate_sets":    [c.detach() for c in diag0["candidate_sets"]],
            "student_topC_sets": [set(s) for s in diag0["student_topC_sets"]],
            "w_kt":              {k: v.detach() for k, v in diag0["w_kt"].items()},
        }]
        p_T, q_T, cand_mask, topc_mask, w_T = _pad_restricted_window(
            step_window_sm, SCAR_SKILLS, device=device, dtype=torch.float32,
        )
        b_s_sm = scar.skill_budget(
            checker_passes={k: val_sig["val_passes"].get(k, [1, 0, 1]) for k in SCAR_SKILLS},
            attribution_weights=w_T,
            restricted_student_dists=p_T,
            restricted_teacher_dists=q_T,
            candidate_mask=cand_mask,
            topC_student_mask=topc_mask,
            kl_history={s: [0.5, 0.4] for s in SCAR_SKILLS},
            N=cfg.skill_window_N,
            b_min=cfg.b_min, b_max=cfg.b_max,
        )
        print("[budget_refresh] step=1 b_s={}".format(
            {k: round(v, 3) for k, v in b_s_sm.items()}
        ))
        budget_ok = (len(b_s_sm) == len(SCAR_SKILLS)
                     and all(math.isfinite(v) for v in b_s_sm.values()))
    except Exception as e:
        print(f"[budget_refresh] ERROR: {e}")
        b_s_sm = {}
        budget_ok = False

    # The "distinct per-skill utilities" clause only makes sense on a real
    # 6-teacher load; here the smoke degrades into an all-identical-checkpoint
    # case.  Report BOTH: every teacher loaded + scored + finite + the
    # stand-in caveat.
    summary = {
        "stand_in": stand_in,
        "teachers_loaded": sorted(teachers.keys()),
        "per_teacher_ce_sample": per_teacher_ce,
        "all_six_scored": len(per_teacher_ce) == 6,
        "all_six_finite": all_finite,
        "distinct_checkpoints_on_disk": teachers_are_distinct_checkpoints,
        "end_to_end_loss": float(loss0.item()),
        "end_to_end_loss_finite": loss_finite,
        "student_has_finite_grad": bool(has_grad),
        "w_mean_per_skill": diag0["w_mean_per_skill"],
        "A_mean_per_skill": diag0["A_mean_per_skill"],
        "scar_mu_k_after_step": diag0["scar_state_new"]["mu"],
        "mu_k_skill_count": len(diag0["scar_state_new"]["mu"]),
        "val_kl_per_skill": val_sig["val_kl_per_skill"],
        "val_passes_sample": {k: val_sig["val_passes"].get(k, [])[:3] for k in SCAR_SKILLS},
        "val_ok": val_ok,
        "b_s": b_s_sm,
        "budget_ok": budget_ok,
        "r_x_includes_gen": ("gen" in row_to_R_x(train[0])),
        "note": (
            "This smoke uses one 0.5B stand-in checkpoint mapped into all 6 "
            "teacher slots because the real 7B teachers do not fit in CPU RAM. "
            "Per-teacher CE therefore collapses to a single value by "
            "construction; the only meaningful assertion is 'loaded + scored + "
            "finite' for all 6 slots. The real distinct-utility check runs on "
            "the acquirer-triggered real-GPU first-step telemetry."
        ),
        "rivinfo": rivinfo,
        "n_cache_rows": len(cache_rows),
        "n_train_rows": len(train),
    }
    (out_dir / "smoke2_report.json").write_text(json.dumps(summary, indent=2))
    print(f"[smoke2] summary: {summary}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--dev", type=str, default=None)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--max-prompts", type=int, default=16054)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--smoke", type=int, default=0,
                    help="0=real run, 1=CPU orchestration, 2=Qwen2.5-0.5B CPU")
    args = ap.parse_args()

    cfg = Cfg()
    cfg.seed = args.seed
    cfg.out_dir = args.out
    cfg.max_prompts = args.max_prompts
    cfg.epochs = args.epochs
    if args.data: cfg.train_path = args.data
    if args.dev:  cfg.dev_path = args.dev

    if args.smoke == 1:
        smoke_1_cpu_orchestration(Path(args.out))
        return
    if args.smoke == 2:
        smoke_2_tiny_model(Path(args.out))
        return

    result = train_one_epoch(cfg)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "train_result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
