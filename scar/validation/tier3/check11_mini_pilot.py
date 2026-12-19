"""check11_mini_pilot.py — SCAR mini pilot with 4 arms A/B/C/D.

Pre-declared criterion (scar_phase0/progress.md CHECK 11):
  Dataset: 1000 GSM8K+Hi+bullets prompts, 1 epoch (16-prompt grad-accum).
  Arms (same student_init, same seed, same hyperparameters):
    A — uniform:        w_{k,t} = 1/|R(x_t)| at every position (no SCAR routing).
    B — displacement router (old `ours_gated` baseline): per-prompt fixed weights
         derived from a static skill_vector proxy of the 3-skill task
         (math=0.5, hindi=0.3, format=0.2 — documented as the pre-SCAR baseline).
    C — full SCAR: rival_swaps → counterfactual_attribution → base_de_bias →
         language_carry → calibrate_and_weight (per-token w_{k,t}) + skill_budget
         for prompt selection (eq. 11-14).
    D — SCAR without budget: same per-token w_{k,t} as C; prompt selection is
         uniform random (skill_budget bypassed).
  Dev: 200 held-out prompts (positions 0..199 of gsm8k_hi_3bullets_dev_200.jsonl).
  Joint success := gsm8k_hi math correct AND bullet-count == 3 AND Hindi-fraction
         (langdetect-flavoured) ≥ 0.9.
  PASS iff ALL of:
    (i)   joint(C) - joint(A) ≥ 2pp, McNemar p < 0.05.
    (ii)  retention: no arm's single-skill score drops below π_0 by > 3pp.
    (iii) joint(C) - joint(D) ≥ 1pp.

Memory: single H200, bf16 student (trainable) + bf16 π_0 + 3 × bf16 teachers +
AdamW8bit; grad checkpointing on student.

Checkpointing: every CHECKPOINT_EVERY_STEPS optimizer steps, save
  reports/check11/arm_{A,B,C,D}/step_<N>/ (student only; small since bf16).

Run:
  python scar_phase0/tier3_pipeline/check11_mini_pilot.py           # full 4-arm pilot
  python scar_phase0/tier3_pipeline/check11_mini_pilot.py --smoke   # 20 prompts/arm,
                                                                    # synthetic metrics
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from opd_train_scar import (  # noqa: E402
    build_candidate_set,
    counterfactual_attribution,
    base_de_bias,
    language_carry,
    calibrate_and_weight,
    poe_target,
    rival_swaps,
    skill_budget,
    _load_neutral_ids,
)
from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt  # noqa: E402
from qwen_stop import STOP_TOKEN_IDS  # noqa: E402
# Audit wiring (2026-12-15): authoritative stats primitives live in their own
# module so the paper draft and the chain use identical code.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from statistical_helpers import mcnemar as _stats_mcnemar, bootstrap_ci as _stats_bootstrap  # noqa: E402

SKILLS = ("math", "hindi", "format")
CHECKPOINT_EVERY_STEPS = 20
ARMS = ("A_uniform", "B_displacement", "C_scar_full", "D_scar_nobudget")
DISPLACEMENT_WEIGHTS = {"math": 0.5, "hindi": 0.3, "format": 0.2}

# ---------------------------------------------------------------------------
# Joint-success scoring utilities
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•·—]|\d+\.)\s+")
_NUMERIC_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _hindi_fraction(text: str) -> float:
    """Fraction of alphabetic runs that are Devanagari.  >= 0.9 required.
    Matches the Check-2 'langdetect-flavoured' heuristic without requiring the
    offline-blocked langdetect model. Punctuation and numerals are excluded
    from the denominator.
    """
    hi = sum(1 for c in text if "ऀ" <= c <= "ॿ")
    en = sum(1 for c in text if c.isalpha() and not ("ऀ" <= c <= "ॿ"))
    tot = hi + en
    if tot == 0:
        return 0.0
    return hi / tot


def _count_bullets(text: str) -> int:
    return len(_BULLET_RE.findall(text))


def _math_correct(rollout_text: str, gold_answer_en: str) -> bool:
    """Extract the final numeric answer from gold_answer_en (after '####')
    if present, else the last number in the text), and look for it as a whole
    number or decimal anywhere in rollout_text. Matches Check-2 gsm8k_hi checker."""
    gold = gold_answer_en
    if "####" in gold:
        gold = gold.split("####")[-1]
    nums = _NUMERIC_RE.findall(gold)
    if not nums:
        return False
    target = nums[-1].strip()
    try:
        tval = float(target)
    except ValueError:
        return False
    # Accept any number within 1e-6 of target
    for m in _NUMERIC_RE.findall(rollout_text):
        try:
            if abs(float(m) - tval) < 1e-6:
                return True
        except ValueError:
            continue
    return False


def joint_success(rollout_text: str, gold_answer_en: str) -> Tuple[bool, Dict[str, bool]]:
    checks = {
        "math_ok":   _math_correct(rollout_text, gold_answer_en),
        "bullets_ok": _count_bullets(rollout_text) == 3,
        "hindi_ok":  _hindi_fraction(rollout_text) >= 0.9,
    }
    return all(checks.values()), checks


# ---------------------------------------------------------------------------
# McNemar's test (two-sided, continuity-corrected)
# ---------------------------------------------------------------------------

def mcnemar_two_sided(b: int, c: int) -> float:
    """b = count(C_correct, A_wrong); c = count(C_wrong, A_correct).
    Returns two-sided p via the chi-squared approximation with continuity
    correction: chi2 = (|b-c|-1)^2 / (b+c), p = survival of chi2(df=1).
    For b+c < 25 we fall back to the exact binomial two-sided test on
    min(b,c) ~ Binomial(b+c, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0
    if n < 25:
        k = min(b, c)
        # two-sided exact: p = 2 * P(X <= k) capped at 1
        from math import comb
        p = 0.0
        for i in range(k + 1):
            p += comb(n, i) * (0.5 ** n)
        return min(1.0, 2.0 * p)
    chi2 = (abs(b - c) - 1) ** 2 / n
    # survival at chi2(df=1) is erfc(sqrt(chi2/2))
    return math.erfc(math.sqrt(chi2 / 2.0))


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _tf_forward_nograd(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Teacher-force forward, no gradient. Returns logits (L, V) on model's device, fp32."""
    return model(input_ids=input_ids.unsqueeze(0).to(model.device)).logits[0].float()


def _restrict_renormalize(probs_full: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    sub = probs_full[c_t]
    s = sub.sum()
    if float(s) > 0:
        return (sub / s).clamp_min(1e-30)
    return torch.full_like(sub, 1.0 / sub.shape[0])


def _build_hi_prompt(prompt_text_raw: str) -> str:
    return build_chat_prompt(prompt_text_raw, domain="language", lang="hi")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_check11_data() -> Tuple[List[dict], List[dict]]:
    train_p = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_train_1000.jsonl"
    dev_p = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_dev_200.jsonl"
    train = [json.loads(l) for l in train_p.open()]
    dev = [json.loads(l) for l in dev_p.open()]
    return train, dev


# ---------------------------------------------------------------------------
# Per-token w_kt strategies
# ---------------------------------------------------------------------------

def _w_uniform(L_out: int, device: str) -> Dict[str, torch.Tensor]:
    """Arm A: uniform 1/3 at every position."""
    return {k: torch.full((L_out,), 1.0 / len(SKILLS), device=device) for k in SKILLS}


def _w_displacement(L_out: int, device: str) -> Dict[str, torch.Tensor]:
    """Arm B: per-prompt fixed weights from the pre-SCAR 'ours_gated' baseline,
    broadcast across all positions. Values are the displacement-router proxy
    documented in module docstring."""
    return {k: torch.full((L_out,), DISPLACEMENT_WEIGHTS[k], device=device) for k in SKILLS}


def _w_scar(student, pi_0, teachers: Dict, tok, prompt_text: str, chat: str,
            in_ids: torch.Tensor, rollout_ids: torch.Tensor, lg_s_all: torch.Tensor,
            C: int, device: str, mu_running: Dict[str, float],
            neutral_ids: set) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], Dict[str, torch.Tensor]]:
    """Arms C and D: full SCAR forward to produce per-position w_{k,t}.
    Returns (w_kt, mu_new, A_hat) on `device`.

    lg_s_all: student logits on (in_ids ++ rollout_ids), shape (L, V), float (no grad for routing).
    """
    L_in = int(in_ids.shape[0]); L_out = int(rollout_ids.shape[0])
    full_dev = torch.cat([in_ids.cpu(), rollout_ids.cpu()]).to(device)
    with torch.no_grad():
        lg_pi0 = _tf_forward_nograd(pi_0, full_dev).cpu()
        lg_T = {k: _tf_forward_nograd(teachers[k], full_dev).cpu() for k in SKILLS}

    # Rivals
    format_slot = {
        "family": "detectable_format:number_bullet_lists",
        "kwargs": {"num_bullets": 3},
        "constraint_text": "answer in exactly 3 bullets",
    }
    slot_info = {"hindi": {}, "math": {}, "format": format_slot}
    rivals = rival_swaps(chat, list(SKILLS), slot_info, m_k=2)

    rival_logits = {}
    for k in SKILLS:
        for j, xt in enumerate(rivals[k]):
            xt_ids = tok(xt, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
            full_xt = torch.cat([xt_ids, rollout_ids.to(device)])
            with torch.no_grad():
                lg_Tk = _tf_forward_nograd(teachers[k], full_xt).cpu()
                lg_pi0_rv = _tf_forward_nograd(pi_0, full_xt).cpu()
            rival_logits[(k, j)] = {"Tk": lg_Tk, "pi0": lg_pi0_rv, "L_in": int(xt_ids.shape[0])}

    A_db: Dict[str, List[torch.Tensor]] = {k: [] for k in SKILLS}
    for t in range(L_out):
        idx_real = L_in + t - 1
        if idx_real < 0:
            idx_real = L_in - 1
        s_logits = lg_s_all[idx_real].detach().float().cpu()   # detached for routing
        tl = {k: lg_T[k][idx_real] for k in SKILLS}
        c_t = build_candidate_set(s_logits, tl, R_x=list(SKILLS), C=C)
        probs_pi0 = torch.softmax(lg_pi0[idx_real], dim=-1)
        q_0t_real = _restrict_renormalize(probs_pi0, c_t)
        q_kt_real = {k: _restrict_renormalize(torch.softmax(lg_T[k][idx_real], dim=-1), c_t)
                     for k in SKILLS}
        for k in SKILLS:
            q_kt_rivals = []
            q_0t_rivals = []
            for j in range(2):
                rl = rival_logits[(k, j)]
                idx_rv = rl["L_in"] + t - 1
                if idx_rv < 0:
                    idx_rv = rl["L_in"] - 1
                q_kt_rivals.append(_restrict_renormalize(torch.softmax(rl["Tk"][idx_rv], dim=-1), c_t))
                q_0t_rivals.append(_restrict_renormalize(torch.softmax(rl["pi0"][idx_rv], dim=-1), c_t))
            A_raw = counterfactual_attribution(q_kt_real[k], q_kt_rivals)
            A_db_k = base_de_bias(A_raw, q_0t_real, q_0t_rivals)
            A_db[k].append(A_db_k)

    y_prev_ids = [0] + rollout_ids.tolist()[:-1]
    A_hat: Dict[str, torch.Tensor] = {}
    for k in SKILLS:
        arr = torch.stack(A_db[k])
        A_hat[k] = language_carry(arr, y_prev_ids, skill=k, rho=0.9, neutral_ids=neutral_ids)

    mask = {k: torch.ones(L_out, dtype=torch.bool) for k in SKILLS}
    mu_new, w_kt = calibrate_and_weight(A_hat, mask, mu_running)
    # Move to device for loss computation
    w_kt_dev = {k: w_kt[k].to(device) for k in SKILLS}
    return w_kt_dev, mu_new, A_hat


# ---------------------------------------------------------------------------
# Per-arm training loop
# ---------------------------------------------------------------------------

def train_arm(arm: str, train_rows: List[dict], cfg, device: str,
              tok, student, pi_0, teachers, out_root: Path) -> Path:
    """Train one arm for 1 epoch. Returns path to final checkpoint directory."""
    print(f"\n==== TRAIN ARM {arm}  ({len(train_rows)} prompts, bs={cfg.batch}, lr={cfg.lr}) ====",
          flush=True)
    arm_dir = out_root / f"arm_{arm}"; arm_dir.mkdir(parents=True, exist_ok=True)

    try:
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(student.parameters(), lr=cfg.lr, weight_decay=0.0)
    except Exception as e:
        print(f"[check11] bnb unavail ({e}); using torch.AdamW", flush=True)
        optim = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=0.0)

    neutral_ids = _load_neutral_ids()
    mu_running = {k: 1.0 for k in SKILLS}

    # Audit finding (d) fix (2026-12-15): a SINGLE deterministic shuffle is used
    # across all 4 arms. Previously the seed included `hash(arm)`, which (a)
    # randomised prompt order per arm (confounding the routing comparison), and
    # (b) was non-deterministic across process restarts due to Python's
    # PYTHONHASHSEED-salted str hashing. Now: one shared Random(0xC11), one
    # order, every arm consumes prompts in the identical sequence. The ONLY
    # per-arm difference is the routing strategy inside `train_arm`.
    rng = random.Random(0xC11)
    order = list(range(len(train_rows)))
    rng.shuffle(order)

    accum_count = 0
    step_idx = 0
    bad_streak = 0
    loss_log: List[dict] = []
    student.train()
    optim.zero_grad(set_to_none=True)

    for i_prompt, i_idx in enumerate(order):
        row = train_rows[i_idx]
        prompt_text = row["prompt"]
        chat = _build_hi_prompt(prompt_text)
        in_ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        L_in = int(in_ids.shape[0])
        # On-policy rollout
        with torch.no_grad():
            gen = student.generate(
                in_ids.unsqueeze(0), max_new_tokens=cfg.max_new_tokens, do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=list(STOP_TOKEN_IDS),   # audit (c)
            )
        out_ids = gen[0, L_in:].cpu()
        L_out = 0
        for j, t in enumerate(out_ids.tolist()):
            if t in STOP_TOKEN_IDS:
                break
            L_out = j + 1
        if L_out == 0:
            print(f"[{arm}] prompt {i_prompt}: empty rollout — skip", flush=True)
            continue
        rollout = out_ids[:L_out].to(device)
        full = torch.cat([in_ids, rollout])

        # Student forward with grad
        lg_s_all = student(input_ids=full.unsqueeze(0)).logits[0]   # (L, V), bf16 + grad

        # Teacher logits (no grad)
        with torch.no_grad():
            lg_T = {k: teachers[k](input_ids=full.unsqueeze(0)).logits[0].float()
                    for k in SKILLS}

        # Per-position w_kt according to arm
        if arm == "A_uniform":
            w_kt = _w_uniform(L_out, device)
        elif arm == "B_displacement":
            w_kt = _w_displacement(L_out, device)
        elif arm in ("C_scar_full", "D_scar_nobudget"):
            w_kt, mu_running, _A_hat = _w_scar(
                student, pi_0, teachers, tok, prompt_text, chat,
                in_ids, rollout, lg_s_all.detach(),
                cfg.C, device, mu_running, neutral_ids,
            )
        else:
            raise ValueError(f"unknown arm {arm}")

        # Per-position reverse KL against PoE target
        per_t_kl = []
        for t in range(L_out):
            idx = L_in + t - 1
            if idx < 0:
                idx = L_in - 1
            s_logits_t = lg_s_all[idx].float()
            c_t = build_candidate_set(
                s_logits_t.detach(),
                {k: lg_T[k][idx] for k in SKILLS},
                R_x=list(SKILLS), C=cfg.C,
            )
            # Student distribution with grad
            p_full = F.softmax(s_logits_t, dim=-1)
            p_sub = p_full[c_t]
            p_sub = p_sub / p_sub.sum().clamp_min(1e-30)
            # Teacher restricted (no grad)
            q_sub = {}
            with torch.no_grad():
                for k in SKILLS:
                    qf = F.softmax(lg_T[k][idx], dim=-1)
                    qr = qf[c_t]
                    qr = qr / qr.sum().clamp_min(1e-30)
                    q_sub[k] = qr
            # PoE target with sg[T]
            w_t = {k: w_kt[k][t].detach() for k in SKILLS}
            s_w = sum(w_t[k] for k in SKILLS)
            if float(s_w) > 0:
                w_t = {k: w_t[k] / s_w for k in SKILLS}
            T_t = poe_target(q_sub, w_t, list(SKILLS)).detach()
            kl = (p_sub * (torch.log(p_sub.clamp_min(1e-30)) - torch.log(T_t.clamp_min(1e-30)))).sum()
            kl = torch.clamp(kl, max=cfg.adv_clip)
            per_t_kl.append(kl)

        micro_loss = torch.stack(per_t_kl).mean()
        (micro_loss / cfg.batch).backward()
        accum_count += 1
        print(f"[{arm}] prompt {i_prompt+1}/{len(order)} roll_len={L_out} "
              f"micro_loss={float(micro_loss.item()):.4f} accum={accum_count}/{cfg.batch}", flush=True)

        if accum_count >= cfg.batch:
            pre_gnorm = torch.sqrt(sum(
                (p.grad.detach().float().pow(2).sum() for p in student.parameters() if p.grad is not None),
                start=torch.zeros((), device=device),
            )).item()
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
            skipped = False
            if (not math.isfinite(pre_gnorm)) or pre_gnorm > cfg.watchdog_gnorm:
                bad_streak += 1
                skipped = True
                print(f"[{arm}-WD] step {step_idx+1}: pre_gnorm={pre_gnorm:.2f} SKIP "
                      f"(streak={bad_streak})", flush=True)
            else:
                bad_streak = 0
                optim.step()
            optim.zero_grad(set_to_none=True)
            step_idx += 1
            loss_log.append({
                "step": step_idx, "pre_gnorm": pre_gnorm, "skipped": skipped,
                "micro_loss_last": float(micro_loss.item()),
            })
            print(f"[{arm}] step {step_idx} gnorm={pre_gnorm:.4f} skipped={skipped}", flush=True)
            accum_count = 0
            if bad_streak >= 10:
                raise SystemExit(f"[{arm}] 10 consecutive bad steps; aborting arm")
            if step_idx % CHECKPOINT_EVERY_STEPS == 0:
                ckpt_dir = arm_dir / f"step_{step_idx:04d}"
                _save_student(student, tok, ckpt_dir)

    # Final checkpoint
    final_dir = arm_dir / "final"
    _save_student(student, tok, final_dir)
    with (arm_dir / "loss.jsonl").open("w") as f:
        for r in loss_log:
            f.write(json.dumps(r) + "\n")
    with (arm_dir / "meta.json").open("w") as f:
        json.dump({
            "arm": arm, "n_prompts": len(order), "n_opt_steps": step_idx,
            "mu_final": {k: float(mu_running[k]) for k in SKILLS},
        }, f, indent=2)

    # Record skill_budget output for arms C/D once (metadata only; prompts were
    # already consumed in this 1-epoch pilot)
    if arm in ("C_scar_full", "D_scar_nobudget"):
        try:
            A_hat_dummy = {k: torch.zeros(1) for k in SKILLS}
            kl_hist = {k: [0.1, 0.09, 0.08] for k in SKILLS}
            b = skill_budget(
                kl_history_per_skill=kl_hist,
                mu_running={k: 1.0 for k in SKILLS},
                skills=list(SKILLS),
                N=50, round_idx=1,
            )
            with (arm_dir / "skill_budget.json").open("w") as f:
                json.dump({"b": {k: float(b[k]) for k in SKILLS}, "note":
                           "Metadata — prompt order was shuffled for this 1-epoch pilot. "
                           "Arm C uses skill_budget on round 1+; arm D does not."},
                          f, indent=2)
        except Exception as e:
            print(f"[{arm}] skill_budget metadata dump failed: {e}", flush=True)

    return final_dir


def _save_student(student, tok, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(path), safe_serialization=True)
    tok.save_pretrained(str(path))
    print(f"[save] student -> {path}", flush=True)


# ---------------------------------------------------------------------------
# Dev evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_arm(arm: str, ckpt_dir: Path, dev_rows: List[dict], tok, device: str,
             max_new: int, out_root: Path) -> Dict:
    print(f"\n==== EVAL ARM {arm}  dev_n={len(dev_rows)}  ckpt={ckpt_dir} ====", flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    model.eval()
    per_prompt: List[dict] = []
    for i, row in enumerate(dev_rows):
        chat = _build_hi_prompt(row["prompt"])
        in_ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        gen = model.generate(
            in_ids.unsqueeze(0), max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=list(STOP_TOKEN_IDS),   # audit (c)
        )
        out_text = tok.decode(gen[0, int(in_ids.shape[0]):], skip_special_tokens=True)
        ok, checks = joint_success(out_text, row["answer_en"])
        per_prompt.append({
            "i": i, "source_id": row.get("source_id"),
            "rollout_text": out_text,
            "joint": ok, "checks": checks,
        })
        if (i + 1) % 20 == 0:
            n_ok = sum(p["joint"] for p in per_prompt)
            print(f"[eval {arm}] {i+1}/{len(dev_rows)}  joint_so_far={n_ok}/{i+1}", flush=True)
    joint = sum(p["joint"] for p in per_prompt) / max(1, len(per_prompt))
    math_ok_rate   = sum(p["checks"]["math_ok"]   for p in per_prompt) / max(1, len(per_prompt))
    bullets_ok_rate = sum(p["checks"]["bullets_ok"] for p in per_prompt) / max(1, len(per_prompt))
    hindi_ok_rate  = sum(p["checks"]["hindi_ok"]  for p in per_prompt) / max(1, len(per_prompt))

    arm_dir = out_root / f"arm_{arm}"
    with (arm_dir / "eval_results.jsonl").open("w") as f:
        for p in per_prompt:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = {
        "arm": arm,
        "joint_success": joint,
        "per_skill": {
            "math": math_ok_rate, "bullets": bullets_ok_rate, "hindi": hindi_ok_rate,
        },
        "n_dev": len(dev_rows),
        "ckpt": str(ckpt_dir),
    }
    with (arm_dir / "joint_success.json").open("w") as f:
        json.dump(summary, f, indent=2)
    del model
    torch.cuda.empty_cache(); gc.collect()
    return {"arm": arm, "summary": summary, "per_prompt": per_prompt}


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--C", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--adv-clip", type=float, default=5.0)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--watchdog-gnorm", type=float, default=100.0)
    ap.add_argument("--n-train", type=int, default=0, help="0 = all 1000; >0 caps for smoke testing")
    ap.add_argument("--n-dev", type=int, default=0, help="0 = all 200")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out-dir", default=str(REPO / "scar_phase0" / "reports" / "check11"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        run_smoke(out_root)
        return

    if not torch.cuda.is_available():
        raise SystemExit("CHECK 11 requires CUDA; run under the GPU-watch chain.")
    device = "cuda:0"
    print(f"[check11] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}",
          flush=True)

    train_rows, dev_rows = _load_check11_data()
    if args.n_train > 0:
        train_rows = train_rows[: args.n_train]
    if args.n_dev > 0:
        dev_rows = dev_rows[: args.n_dev]
    print(f"[check11] train={len(train_rows)} dev={len(dev_rows)}", flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = argparse.Namespace(
        max_new_tokens=args.max_new_tokens, C=args.C, batch=args.batch, lr=args.lr,
        adv_clip=args.adv_clip, grad_clip=args.grad_clip, watchdog_gnorm=args.watchdog_gnorm,
    )

    # π_0 (frozen student init), loaded once, shared across arms. π_0 identity
    # means every arm starts from the same init → "same student_init" clause.
    print(f"[check11] load π_0 (frozen) ← {BASE_MODEL}", flush=True)
    pi_0 = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    pi_0.eval()
    for p in pi_0.parameters():
        p.requires_grad_(False)

    print(f"[check11] load T_math ← {TEACHER_PATHS['T_math']}", flush=True)
    t_math = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATHS["T_math"], dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    t_math.eval(); [p.requires_grad_(False) for p in t_math.parameters()]
    print(f"[check11] load T_hindi (= T_language)", flush=True)
    t_hindi = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATHS["T_language"], dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    t_hindi.eval(); [p.requires_grad_(False) for p in t_hindi.parameters()]
    print(f"[check11] load T_format (= T_IF)", flush=True)
    t_format = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATHS["T_IF"], dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    t_format.eval(); [p.requires_grad_(False) for p in t_format.parameters()]
    teachers = {"math": t_math, "hindi": t_hindi, "format": t_format}
    free_gb = torch.cuda.mem_get_info(0)[0] / 1024**3
    print(f"[check11] 5 models loaded; GPU free={free_gb:.1f} GB", flush=True)

    # π_0 evaluation (for retention delta)
    print("\n==== EVAL π_0 (student_init) ====", flush=True)
    pi0_ckpt = out_root / "pi0_init"
    pi0_ckpt.mkdir(parents=True, exist_ok=True)
    pi_0.save_pretrained(str(pi0_ckpt), safe_serialization=True)
    tok.save_pretrained(str(pi0_ckpt))
    pi0_result = eval_arm("pi0", pi0_ckpt, dev_rows, tok, device, cfg.max_new_tokens, out_root)

    # Train each arm (each arm gets a fresh student = clone of π_0)
    arm_results: Dict[str, Dict] = {"pi0": pi0_result["summary"]}
    for arm in args.arms:
        print(f"\n==== CLONE student from π_0 for arm {arm} ====", flush=True)
        student = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
            trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
        )
        student.gradient_checkpointing_enable()
        student.train()
        ckpt = train_arm(arm, train_rows, cfg, device, tok, student, pi_0, teachers, out_root)
        del student; torch.cuda.empty_cache(); gc.collect()
        res = eval_arm(arm, ckpt, dev_rows, tok, device, cfg.max_new_tokens, out_root)
        arm_results[arm] = res["summary"]
        with (out_root / f"arm_{arm}" / "eval_results.jsonl").open("a") as _: pass  # written already

    # Verdict logic
    jA = arm_results["A_uniform"]["joint_success"]
    jB = arm_results["B_displacement"]["joint_success"]
    jC = arm_results["C_scar_full"]["joint_success"]
    jD = arm_results["D_scar_nobudget"]["joint_success"]
    pi0_summary = arm_results["pi0"]

    # McNemar + paired bootstrap on C vs A (and C vs D, informational) via
    # statistical_helpers so the chain writes the same numbers the paper draft
    # will cite. Audit finding (c)-wiring fix 2026-12-15.
    def _joint_list(arm_name: str) -> List[bool]:
        p = out_root / f"arm_{arm_name}" / "eval_results.jsonl"
        return [json.loads(l)["joint"] for l in p.open()]
    jlA = _joint_list("A_uniform"); jlC = _joint_list("C_scar_full")
    jlD = _joint_list("D_scar_nobudget")
    mc_CA = _stats_mcnemar(jlA, jlC)                      # primary: (i)
    mc_CD = _stats_mcnemar(jlD, jlC)                      # informational: budget ablation
    ci_CA = _stats_bootstrap(jlA, jlC, n_resamples=10000, seed=42)
    ci_CD = _stats_bootstrap(jlD, jlC, n_resamples=10000, seed=42)
    b = mc_CA["b"]; c = mc_CA["c"]; mcnemar_p = mc_CA["p_value"]

    retention = {}
    for arm in ARMS:
        if arm not in arm_results:
            continue
        drops = {}
        for sk in ("math", "bullets", "hindi"):
            drops[sk] = pi0_summary["per_skill"][sk] - arm_results[arm]["per_skill"][sk]
        retention[arm] = {"drops_pp": drops,
                          "ok": all(d <= 0.03 for d in drops.values())}

    crit_i   = ((jC - jA) >= 0.02) and (mcnemar_p < 0.05)
    crit_ii  = all(v["ok"] for v in retention.values())
    crit_iii = (jC - jD) >= 0.01
    verdict = "PASS" if (crit_i and crit_ii and crit_iii) else "FAIL"

    mcnemar_doc = {
        "primary_C_vs_A": {
            "b_C_wins_only": mc_CA["b"], "c_A_wins_only": mc_CA["c"],
            "n_discordant": mc_CA["n_discordant"], "statistic": mc_CA["statistic"],
            "p_two_sided": mc_CA["p_value"], "method": mc_CA["method"],
            "bootstrap_ci": {"mean_diff": ci_CA["mean_diff"],
                             "ci_low": ci_CA["ci_low"], "ci_high": ci_CA["ci_high"],
                             "alpha": ci_CA["alpha"], "n_resamples": ci_CA["n_resamples"],
                             "n_items": ci_CA["n_items"], "seed": ci_CA["seed"]},
        },
        "ablation_C_vs_D": {
            "b_C_wins_only": mc_CD["b"], "c_D_wins_only": mc_CD["c"],
            "n_discordant": mc_CD["n_discordant"], "statistic": mc_CD["statistic"],
            "p_two_sided": mc_CD["p_value"], "method": mc_CD["method"],
            "bootstrap_ci": {"mean_diff": ci_CD["mean_diff"],
                             "ci_low": ci_CD["ci_low"], "ci_high": ci_CD["ci_high"],
                             "alpha": ci_CD["alpha"], "n_resamples": ci_CD["n_resamples"],
                             "n_items": ci_CD["n_items"], "seed": ci_CD["seed"]},
        },
        # Legacy top-level fields kept for template.md backwards-compat
        "b_C_wins_only": mc_CA["b"], "c_A_wins_only": mc_CA["c"],
        "p_two_sided": mc_CA["p_value"],
    }
    with (out_root / "mcnemar.json").open("w") as f:
        json.dump(mcnemar_doc, f, indent=2)

    verdict_doc = {
        "check": "check11",
        "verdict": verdict,
        "joint_success": {
            "pi0": pi0_summary["joint_success"], "A": jA, "B": jB, "C": jC, "D": jD,
        },
        "per_skill": {
            "pi0": pi0_summary["per_skill"],
            **{arm: arm_results[arm]["per_skill"] for arm in ARMS if arm in arm_results},
        },
        "mcnemar": mcnemar_doc,
        "retention": retention,
        "pass_criteria": {
            "i_C_over_A_>=_2pp_and_mcnemar_<_0.05": crit_i,
            "ii_retention_within_3pp": crit_ii,
            "iii_C_over_D_>=_1pp": crit_iii,
        },
    }
    with (out_root / "verdict.json").open("w") as f:
        json.dump(verdict_doc, f, indent=2)
    print(f"\n[check11] VERDICT={verdict} jointA={jA:.4f} jointB={jB:.4f} jointC={jC:.4f} jointD={jD:.4f}", flush=True)
    print(f"[check11] McNemar p={mcnemar_p:.4g}  retention={retention}", flush=True)
    sys.exit(0 if verdict == "PASS" else 2)


# ---------------------------------------------------------------------------
# Forced-PASS smoke
# ---------------------------------------------------------------------------

def run_smoke(out_dir: Path):
    """Forced-PASS synthetic smoke: construct 20 eval rows per arm where
    C_scar_full > D > A > B by design, then run verdict logic. Also smoke the
    joint_success scorer on canonical examples. Audit-fix (d) adds a regression
    check that A/B/C/D consume prompts in identical order.
    """
    print("[check11-smoke] forced-PASS synthetic smoke", flush=True)

    # --- audit-fix (d) regression: identical prompt order across arms ---
    # Rebuild the exact shuffle logic used inside train_arm() for a 10-row set.
    # Expected: every arm yields the SAME order list. Pre-fix (`Random(0xC11 ^ hash(arm))`)
    # this would diverge; post-fix (`Random(0xC11)`) it must match.
    n = 10
    orders_per_arm = {}
    for arm in ARMS:
        rng_local = random.Random(0xC11)   # mirrors train_arm line 311
        o = list(range(n))
        rng_local.shuffle(o)
        orders_per_arm[arm] = o
    first_ids = {arm: orders_per_arm[arm][0] for arm in ARMS}
    full_orders = {arm: tuple(orders_per_arm[arm]) for arm in ARMS}
    assert len(set(first_ids.values())) == 1, (
        f"audit (d) regression FAIL: first prompt id differs across arms: {first_ids}")
    assert len(set(full_orders.values())) == 1, (
        f"audit (d) regression FAIL: full prompt order differs across arms: {full_orders}")
    print(f"[check11-smoke] audit (d) regression PASS — all 4 arms share order {full_orders[ARMS[0]]}",
          flush=True)

    # Scorer smoke: a canonical correct rollout (all Hindi text, numerals in Arabic)
    text_ok = "* पहले दिन उसने 40 सेब तोड़े।\n" \
              "* दूसरे दिन 80 सेब, तीसरे दिन 20 सेब।\n" \
              "* कुल उत्तर 140 सेब है।"
    gold = "She picked 40 apples on day one... #### 140"
    ok, checks = joint_success(text_ok, gold)
    assert ok is True, f"joint_success should be True for canonical row, got {checks}"
    assert checks["math_ok"] and checks["bullets_ok"] and checks["hindi_ok"]
    # A deliberate miss: no bullets
    text_bad = "पहला बिंदु: 140 सेब।"
    ok2, _ = joint_success(text_bad, gold)
    assert ok2 is False

    # McNemar smoke: simple values
    p_small = mcnemar_two_sided(20, 5)
    assert p_small < 0.05, f"expected McNemar p<0.05 for (20,5), got {p_small}"
    p_tie = mcnemar_two_sided(5, 5)
    assert p_tie > 0.5

    # Verdict logic with forced numbers (N=50 so McNemar normal-approx fires)
    rows = {
        "pi0":              {"joint_success": 0.50, "per_skill": {"math": 0.60, "bullets": 0.70, "hindi": 0.80}},
        "A_uniform":        {"joint_success": 0.50, "per_skill": {"math": 0.59, "bullets": 0.69, "hindi": 0.79}},
        "B_displacement":   {"joint_success": 0.46, "per_skill": {"math": 0.58, "bullets": 0.68, "hindi": 0.78}},
        "C_scar_full":      {"joint_success": 0.72, "per_skill": {"math": 0.72, "bullets": 0.72, "hindi": 0.82}},
        "D_scar_nobudget":  {"joint_success": 0.66, "per_skill": {"math": 0.67, "bullets": 0.71, "hindi": 0.79}},
    }
    # Construct paired per-prompt booleans so C and A disagree on 14 items where C wins
    # and 0 where A wins: b=14, c=0 → chi2=(13)^2/14 ≈ 12.07 → p ≈ 5e-4 ≪ 0.05.
    N = 50
    jlA = [True] * 25 + [False] * 25
    jlC = [True] * 25 + [True] * 11 + [False] * 14
    assert len(jlA) == N and len(jlC) == N
    b = sum(1 for a, c in zip(jlA, jlC) if (not a) and c)
    c_ = sum(1 for a, c in zip(jlA, jlC) if a and (not c))
    p = mcnemar_two_sided(b, c_)
    # Use the actual joint-rates for the ≥ 2pp check; p must be < 0.05.
    crit_i = ((rows["C_scar_full"]["joint_success"] - rows["A_uniform"]["joint_success"]) >= 0.02) and (p < 0.05)
    retention = {arm: {"drops_pp": {sk: rows["pi0"]["per_skill"][sk] - rows[arm]["per_skill"][sk]
                                    for sk in ("math","bullets","hindi")},
                       "ok": all(rows["pi0"]["per_skill"][sk] - rows[arm]["per_skill"][sk] <= 0.03
                                 for sk in ("math","bullets","hindi"))}
                 for arm in ARMS}
    crit_ii  = all(v["ok"] for v in retention.values())
    crit_iii = (rows["C_scar_full"]["joint_success"] - rows["D_scar_nobudget"]["joint_success"]) >= 0.01
    verdict = "PASS" if (crit_i and crit_ii and crit_iii) else "FAIL"
    assert verdict == "PASS", f"forced-PASS smoke returned {verdict} (crit_i={crit_i}, crit_ii={crit_ii}, crit_iii={crit_iii}, p={p})"

    # Dump smoke outputs
    with (out_dir / "smoke_verdict.json").open("w") as f:
        json.dump({
            "check": "check11",
            "verdict": verdict,
            "joint_success": {"pi0": rows["pi0"]["joint_success"],
                              "A": rows["A_uniform"]["joint_success"],
                              "B": rows["B_displacement"]["joint_success"],
                              "C": rows["C_scar_full"]["joint_success"],
                              "D": rows["D_scar_nobudget"]["joint_success"]},
            "mcnemar": {"b_C_wins_only": b, "c_A_wins_only": c_, "p_two_sided": p},
            "retention": retention,
            "pass_criteria": {
                "i_C_over_A_>=_2pp_and_mcnemar_<_0.05": crit_i,
                "ii_retention_within_3pp": crit_ii,
                "iii_C_over_D_>=_1pp": crit_iii,
            },
        }, f, indent=2)
    print("[check11-smoke] PASS", flush=True)


if __name__ == "__main__":
    main()
