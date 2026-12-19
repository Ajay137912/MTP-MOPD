"""check7_routing_vs_label.py — SCAR routing-vs-autolabel check (pre-declared).

Executes the CHECK 7 criterion from scar_phase0/progress.md verbatim:
    50 GSM8K-Hi+bullets dev prompts → student greedy rollout → SCAR forward pass
    (rival_swaps → counterfactual_attribution → base_de_bias → language_carry →
     calibrate_and_weight) → per-token w_{k,t}.
    Auto-label each rollout token (Devanagari→hindi, [0-9+-*/=^()]→math,
    bullet markers → format; unlabelled excluded).
    PASS iff
      - overall accuracy ≥ 60%
      - per-skill accuracy ≥ 50% for each of {math,hindi,format}
      - leaked-skill check: for every skill s, mean w_{s,t} on label==s tokens is
        the maximum across skills.
    Also reports Cohen's κ (3-way).

Single-H200 layout: student = π_0 (no training; identical to init) + 3 teachers
loaded on the one claimed card in bf16, all eval(), no_grad.

Dumps:
    scar_phase0/reports/check7/per_token.jsonl
    scar_phase0/reports/check7/verdict.json

Run:
    python scar_phase0/tier3_pipeline/check7_routing_vs_label.py            # full
    python scar_phase0/tier3_pipeline/check7_routing_vs_label.py --smoke    # 5 prompts forced-PASS smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent.parent  # /mnt/md0/ajay/MTP1_experiment/mtp-experiments
sys.path.insert(0, str(REPO / "scripts"))

from opd_train_scar import (  # noqa: E402
    build_candidate_set,
    counterfactual_attribution,
    base_de_bias,
    language_carry,
    calibrate_and_weight,
    rival_swaps,
    _load_neutral_ids,
)
from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt  # noqa: E402
from qwen_stop import STOP_TOKEN_IDS  # noqa: E402

SKILLS = ("math", "hindi", "format")
_BULLET_PREFIX_TOKENS = {"*", "-", "•", "·", "—"}
_MATH_CHARS = set("0123456789+-*/=^()")


# ---------------------------------------------------------------------------
# Token auto-labelling (gold)
# ---------------------------------------------------------------------------

def auto_label_token(tok_str: str) -> Optional[str]:
    """None if unlabelled.
    Priority: hindi (any Devanagari codepoint) → format (bullet marker) → math
    (contains digit or operator). Everything else → None.
    """
    # Devanagari U+0900..U+097F
    for c in tok_str:
        if "ऀ" <= c <= "ॿ":
            return "hindi"
    stripped = tok_str.strip()
    # Format: tokens that start a bullet (standalone bullet char, "- ", "* ",
    # or a leading digit followed by "." like "1.").
    if stripped and stripped[0] in _BULLET_PREFIX_TOKENS and len(stripped) <= 3:
        return "format"
    if len(stripped) >= 2 and stripped[0].isdigit() and stripped[1] == ".":
        # "1.", "2.", "3." style enumeration — a bullet marker for enumerated lists.
        return "format"
    # Math: any digit or math operator in the token's characters
    for c in tok_str:
        if c in _MATH_CHARS:
            return "math"
    return None


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _tf_forward(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Teacher-force forward. Returns logits (L, V) on the model's device in fp32."""
    out = model(input_ids=input_ids.unsqueeze(0).to(model.device))
    return out.logits[0].float()


def _restrict_renormalize(logits_at_t: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    """Softmax of logits over full vocab, then slice to c_t and renorm.
    Returns a (|C_t|,) tensor summing to 1 (with a 1/|C_t| fallback if all-zero)."""
    probs_full = torch.softmax(logits_at_t, dim=-1)
    sub = probs_full[c_t]
    s = sub.sum()
    if float(s) > 0:
        return (sub / s).clamp_min(1e-30)
    C = sub.shape[0]
    return torch.full_like(sub, 1.0 / C)


def cohen_kappa(y_true: List[str], y_pred: List[str], labels: List[str]) -> float:
    """Cohen's kappa for 3-way categorical."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y_true, y_pred)) / n
    ct_true = Counter(y_true)
    ct_pred = Counter(y_pred)
    p_e = sum((ct_true[l] / n) * (ct_pred[l] / n) for l in labels)
    if p_e >= 1.0:
        return 0.0
    return (p_o - p_e) / (1.0 - p_e)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_prompts(path: Path, k: int) -> List[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows[:k]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "scar_phase0" / "check11_data" /
                                          "gsm8k_hi_3bullets_dev_200.jsonl"))
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--C", type=int, default=16)
    ap.add_argument("--out-dir", default=str(REPO / "scar_phase0" / "reports" / "check7"))
    ap.add_argument("--smoke", action="store_true",
                    help="Synthetic forced-PASS smoke that asserts verdict logic and output schema.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        run_smoke(out_dir)
        return

    if not torch.cuda.is_available():
        raise SystemExit("CHECK 7 requires CUDA; run under the GPU-watch chain.")
    device = "cuda:0"
    print(f"[check7] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}",
          flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _load(path):
        m = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa",
            trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
        )
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    print(f"[check7] load student=π_0 ← {BASE_MODEL}", flush=True)
    student = _load(BASE_MODEL)   # In CHECK 7 the student has not been trained so = π_0.
    print(f"[check7] load T_math ← {TEACHER_PATHS['T_math']}", flush=True)
    t_math = _load(TEACHER_PATHS["T_math"])
    print(f"[check7] load T_hindi (= T_language) ← {TEACHER_PATHS['T_language']}", flush=True)
    t_hindi = _load(TEACHER_PATHS["T_language"])
    print(f"[check7] load T_format (= T_IF) ← {TEACHER_PATHS['T_IF']}", flush=True)
    t_format = _load(TEACHER_PATHS["T_IF"])
    teachers = {"math": t_math, "hindi": t_hindi, "format": t_format}
    free_gb = torch.cuda.mem_get_info(0)[0] / 1024**3
    print(f"[check7] 4 models loaded; GPU free={free_gb:.1f} GB", flush=True)

    rows = load_prompts(Path(args.data), args.n_prompts)
    print(f"[check7] loaded {len(rows)} prompts from {args.data}", flush=True)
    neutral_ids = _load_neutral_ids()

    per_token_rows: List[dict] = []
    all_A_hat: Dict[str, List[torch.Tensor]] = {k: [] for k in SKILLS}

    for pid, row in enumerate(rows):
        prompt_text_raw = row["prompt"]  # Hindi + "+ answer in exactly 3 bullets"
        chat = build_chat_prompt(prompt_text_raw, domain="language", lang="hi")

        in_ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        L_in = in_ids.shape[0]

        with torch.no_grad():
            gen = student.generate(
                in_ids.unsqueeze(0),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tok.eos_token_id,
                eos_token_id=list(STOP_TOKEN_IDS),   # audit (c): native stop on [151645, 151643]
            )
        out_ids = gen[0, L_in:].cpu()
        # Truncate at first eos
        L_out = 0
        for i, t in enumerate(out_ids.tolist()):
            if t in STOP_TOKEN_IDS:
                break
            L_out = i + 1
        if L_out == 0:
            print(f"[check7] prompt {pid}: empty rollout, skipping", flush=True)
            continue
        rollout_ids = out_ids[:L_out]

        # Teacher-force real prompt through student=π_0, T_math, T_hindi, T_format
        full_dev = torch.cat([in_ids.cpu(), rollout_ids]).to(device)
        logits_pi0 = _tf_forward(student, full_dev).cpu()
        logits_T = {k: _tf_forward(teachers[k], full_dev).cpu() for k in SKILLS}

        # Build rivals per skill for this prompt.  The chat-template string is
        # passed as `x`: rival_swaps rewrites inside it (Hindi→English/Tamil,
        # integer perturb, format-constraint swap).  Then re-tokenize.
        format_slot = {
            "family": "detectable_format:number_bullet_lists",
            "kwargs": {"num_bullets": 3},
            "constraint_text": "answer in exactly 3 bullets",
        }
        slot_info = {"hindi": {}, "math": {}, "format": format_slot}
        rivals = rival_swaps(chat, list(SKILLS), slot_info, m_k=2)

        rival_logits: Dict[tuple, dict] = {}
        for k in SKILLS:
            for j, xt in enumerate(rivals[k]):
                xt_ids = tok(xt, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
                full_xt = torch.cat([xt_ids, rollout_ids.to(device)])
                lg_Tk = _tf_forward(teachers[k], full_xt).cpu()
                lg_pi0 = _tf_forward(student, full_xt).cpu()
                rival_logits[(k, j)] = {"Tk": lg_Tk, "pi0": lg_pi0, "L_in": int(xt_ids.shape[0])}

        # Per-position A_raw, A_db
        A_raw: Dict[str, List[torch.Tensor]] = {k: [] for k in SKILLS}
        A_db: Dict[str, List[torch.Tensor]] = {k: [] for k in SKILLS}

        for t in range(L_out):
            idx_real = L_in + t - 1
            if idx_real < 0:
                idx_real = L_in - 1
            s_logits = logits_pi0[idx_real]
            tl_dict = {k: logits_T[k][idx_real] for k in SKILLS}
            c_t = build_candidate_set(s_logits, tl_dict, R_x=list(SKILLS), C=args.C)
            q_0t_real = _restrict_renormalize(s_logits, c_t)
            q_kt_real = {k: _restrict_renormalize(logits_T[k][idx_real], c_t) for k in SKILLS}

            for k in SKILLS:
                q_kt_rivals = []
                q_0t_rivals = []
                for j in range(2):
                    rl = rival_logits[(k, j)]
                    idx_rv = rl["L_in"] + t - 1
                    if idx_rv < 0:
                        idx_rv = rl["L_in"] - 1
                    q_kt_rivals.append(_restrict_renormalize(rl["Tk"][idx_rv], c_t))
                    q_0t_rivals.append(_restrict_renormalize(rl["pi0"][idx_rv], c_t))
                A_raw_k = counterfactual_attribution(q_kt_real[k], q_kt_rivals)
                A_db_k = base_de_bias(A_raw_k, q_0t_real, q_0t_rivals)
                A_raw[k].append(A_raw_k)
                A_db[k].append(A_db_k)

        # Language carry (identity on math/format; accumulate on hindi)
        A_hat_prompt: Dict[str, torch.Tensor] = {}
        y_prev_ids = [0] + rollout_ids.tolist()[:-1]
        for k in SKILLS:
            arr = torch.stack(A_db[k])
            A_hat_prompt[k] = language_carry(arr, y_prev_ids, skill=k, rho=0.9, neutral_ids=neutral_ids)

        for k in SKILLS:
            all_A_hat[k].append(A_hat_prompt[k])

        # Pre-stage per-token rows (w_kt attached after calibrate_and_weight)
        for t in range(L_out):
            tid = int(rollout_ids[t].item())
            tstr = tok.decode([tid])
            per_token_rows.append({
                "prompt_id": pid,
                "source_id": row.get("source_id"),
                "position": t,
                "token_id": tid,
                "token_str": tstr,
                "label": auto_label_token(tstr),
                "A_hat": {k: float(A_hat_prompt[k][t].item()) for k in SKILLS},
            })

        print(f"[check7] prompt {pid+1}/{len(rows)} rollout_len={L_out}", flush=True)

    # Calibrate+weight over the whole batch
    A_hat_flat = {k: torch.cat(all_A_hat[k]) for k in SKILLS}
    T_total = A_hat_flat[SKILLS[0]].shape[0]
    mask_flat = {k: torch.ones(T_total, dtype=torch.bool) for k in SKILLS}
    mu_init = {k: 1.0 for k in SKILLS}
    mu_new, w_kt_flat = calibrate_and_weight(A_hat_flat, mask_flat, mu_init)

    assert len(per_token_rows) == T_total, f"{len(per_token_rows)} rows vs {T_total} positions"
    for i, rec in enumerate(per_token_rows):
        rec["w"] = {k: float(w_kt_flat[k][i].item()) for k in SKILLS}
        rec["argmax"] = max(SKILLS, key=lambda k: rec["w"][k])

    labelled = [r for r in per_token_rows if r["label"] is not None]
    y_true = [r["label"] for r in labelled]
    y_pred = [r["argmax"] for r in labelled]

    overall_acc = (sum(a == b for a, b in zip(y_true, y_pred)) / max(1, len(y_true)))
    per_skill_acc: Dict[str, float] = {}
    for k in SKILLS:
        idxs = [i for i, y in enumerate(y_true) if y == k]
        per_skill_acc[k] = (sum(y_pred[i] == k for i in idxs) / len(idxs)) if idxs else float("nan")
    kappa = cohen_kappa(y_true, y_pred, list(SKILLS))

    # Leaked-skill check
    leaked: Dict[str, dict] = {}
    for s in SKILLS:
        toks_s = [r for r in labelled if r["label"] == s]
        if not toks_s:
            leaked[s] = {"ok": None, "means": None, "n_tokens": 0}
            continue
        means = {k: sum(r["w"][k] for r in toks_s) / len(toks_s) for k in SKILLS}
        top = max(means, key=means.get)
        leaked[s] = {"ok": (top == s), "means": means, "n_tokens": len(toks_s)}
    leaked_ok = all((v["ok"] is True) for v in leaked.values())

    per_skill_ok = {k: (not math.isnan(per_skill_acc[k]) and per_skill_acc[k] >= 0.50) for k in SKILLS}
    acc_ok = (overall_acc >= 0.60) and all(per_skill_ok.values())
    verdict = "PASS" if (acc_ok and leaked_ok) else "FAIL"

    with (out_dir / "per_token.jsonl").open("w") as f:
        for r in per_token_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    verdict_doc = {
        "check": "check7",
        "verdict": verdict,
        "overall_accuracy": overall_acc,
        "per_skill_accuracy": per_skill_acc,
        "cohen_kappa": kappa,
        "leaked_skill_check": leaked,
        "n_prompts": len(rows),
        "n_labelled_tokens": len(labelled),
        "n_total_tokens": len(per_token_rows),
        "mu_final": {k: float(mu_new[k]) for k in SKILLS},
        "pass_criteria": {
            "overall_>=_0.60": (overall_acc >= 0.60),
            "per_skill_>=_0.50": per_skill_ok,
            "leaked_skill_ok": leaked_ok,
        },
    }
    with (out_dir / "verdict.json").open("w") as f:
        json.dump(verdict_doc, f, indent=2, ensure_ascii=False)

    print(f"[check7] VERDICT={verdict} overall={overall_acc:.4f} "
          f"per_skill={per_skill_acc} kappa={kappa:.4f} leaked_ok={leaked_ok}", flush=True)
    sys.exit(0 if verdict == "PASS" else 2)


# ---------------------------------------------------------------------------
# Smoke (synthetic, forced-PASS)
# ---------------------------------------------------------------------------

def run_smoke(out_dir: Path):
    """Build a synthetic per-token table where argmax_k w perfectly matches label.
    Asserts verdict classifier returns PASS and all three criteria are met.
    Exits 0 on success, nonzero on any assertion failure.
    """
    print("[check7-smoke] forced-PASS synthetic smoke", flush=True)
    rng = random.Random(123)
    rows = []
    for pid in range(5):
        for t in range(10):
            label = rng.choice(list(SKILLS))
            w = {k: (0.9 if k == label else 0.05) for k in SKILLS}
            rows.append({
                "prompt_id": pid, "position": t,
                "token_id": 0, "token_str": f"<{label}>",
                "label": label, "A_hat": {k: 0.0 for k in SKILLS},
                "w": w, "argmax": label,
            })

    y_true = [r["label"] for r in rows]
    y_pred = [r["argmax"] for r in rows]
    overall = sum(a == b for a, b in zip(y_true, y_pred)) / len(rows)
    per_skill = {}
    for k in SKILLS:
        idxs = [i for i, y in enumerate(y_true) if y == k]
        per_skill[k] = (sum(y_pred[i] == k for i in idxs) / len(idxs)) if idxs else 1.0
    kappa = cohen_kappa(y_true, y_pred, list(SKILLS))
    leaked = {}
    for s in SKILLS:
        toks_s = [r for r in rows if r["label"] == s]
        means = {k: sum(r["w"][k] for r in toks_s) / len(toks_s) for k in SKILLS}
        leaked[s] = {"ok": max(means, key=means.get) == s, "means": means, "n_tokens": len(toks_s)}
    leaked_ok = all(v["ok"] for v in leaked.values())
    per_skill_ok = {k: per_skill[k] >= 0.50 for k in SKILLS}
    acc_ok = overall >= 0.60 and all(per_skill_ok.values())
    verdict = "PASS" if (acc_ok and leaked_ok) else "FAIL"

    assert verdict == "PASS", f"forced-PASS smoke returned {verdict}"
    assert abs(overall - 1.0) < 1e-12, f"overall accuracy should be 1.0 in forced-PASS, got {overall}"
    for k in SKILLS:
        assert abs(per_skill[k] - 1.0) < 1e-12, f"per_skill[{k}]={per_skill[k]}"
    assert abs(kappa - 1.0) < 1e-12, f"kappa={kappa}"
    assert leaked_ok

    with (out_dir / "smoke_per_token.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "smoke_verdict.json").open("w") as f:
        json.dump({
            "check": "check7",
            "verdict": verdict,
            "overall_accuracy": overall,
            "per_skill_accuracy": per_skill,
            "cohen_kappa": kappa,
            "leaked_skill_check": leaked,
            "n_prompts": 5, "n_labelled_tokens": len(rows), "n_total_tokens": len(rows),
            "pass_criteria": {
                "overall_>=_0.60": overall >= 0.60,
                "per_skill_>=_0.50": per_skill_ok,
                "leaked_skill_ok": leaked_ok,
            },
        }, f, indent=2, ensure_ascii=False)

    # Also smoke the auto-labeller on a few tokens
    assert auto_label_token("२०") == "hindi"  # Devanagari digit 20
    assert auto_label_token("नमस्ते") == "hindi"
    assert auto_label_token("42") == "math"
    assert auto_label_token("= ") == "math"
    assert auto_label_token("*") == "format"
    assert auto_label_token("- ") == "format"
    assert auto_label_token("1.") == "format"
    assert auto_label_token(" hello") is None

    print("[check7-smoke] PASS", flush=True)


if __name__ == "__main__":
    main()
