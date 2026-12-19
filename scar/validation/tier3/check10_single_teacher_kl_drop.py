"""check10_single_teacher_kl_drop.py — single-teacher reverse-KL drop check.

Pre-declared criterion (scar_phase0/progress.md CHECK 10):
    Load student + T_math only. Freeze T_hindi and T_format out of SCAR routing
    (artificial R(x) = {math}, w_math=1).  Train on 100 GSM8K-train English rows,
    1 epoch, 16-prompt grad-accum batches, lr 5e-6, adv_clip 5.0, grad_clip 0.5,
    watchdog 100.

    Measure KL(p || T_math) on 20 held-out probe prompts at step 0 and after
    training. PASS iff kl_end < kl_start strictly.

Memory: on a single H200 we fit student (bf16, trainable) + T_math (bf16, frozen)
+ AdamW8bit optimizer states.

Dumps:
    scar_phase0/reports/check10/loss.jsonl         (per optimizer step)
    scar_phase0/reports/check10/kl_start.json
    scar_phase0/reports/check10/kl_end.json
    scar_phase0/reports/check10/verdict.json

Run:
    python scar_phase0/tier3_pipeline/check10_single_teacher_kl_drop.py
    python scar_phase0/tier3_pipeline/check10_single_teacher_kl_drop.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from opd_train_scar import build_candidate_set  # noqa: E402
from opd_train import BASE_MODEL, TEACHER_PATHS, build_chat_prompt  # noqa: E402
from qwen_stop import STOP_TOKEN_IDS  # noqa: E402


def _load_gsm8k_en_train(n_train: int, n_probe: int) -> tuple[List[dict], List[dict]]:
    """Return (train_rows, probe_rows). Train and probe are disjoint.

    Prefers HF 'openai/gsm8k' cached offline; falls back to question_en field of
    scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl (skipping dev
    rows 0..49 which CHECK 7 consumes).
    """
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rng = random.Random(0xC10)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        pick = idxs[: n_train + n_probe]
        rows = [{"question_en": ds[i]["question"], "source_id": i} for i in pick]
        return rows[:n_train], rows[n_train:n_train + n_probe]
    except Exception as e:
        print(f"[check10] HF cache miss ({e}); falling back to check11_data dev file", flush=True)
        dev_path = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_dev_200.jsonl"
        rows = []
        with dev_path.open() as f:
            for line in f:
                rows.append(json.loads(line))
        # Skip the first 50 (CHECK 7 consumes those) → rows 50..199 available
        avail = rows[50:]
        if len(avail) < n_train + n_probe:
            raise SystemExit(f"[check10] not enough fallback rows: have {len(avail)}, need {n_train+n_probe}")
        rng = random.Random(0xC10)
        rng.shuffle(avail)
        train = [{"question_en": r["question_en"], "source_id": r.get("source_id")} for r in avail[:n_train]]
        probe = [{"question_en": r["question_en"], "source_id": r.get("source_id")} for r in avail[n_train:n_train+n_probe]]
        return train, probe


@torch.no_grad()
def _measure_kl_probe(student, t_math, tok, probes: List[dict], device: str,
                      max_new: int, C: int) -> Dict:
    """For each probe, student greedy rollout, then teacher-force p and q_math
    on the full (prompt+rollout). Return mean KL(p || q_math) across positions.
    """
    kls = []
    for pid, row in enumerate(probes):
        chat = _build_en_prompt(row["question_en"])
        in_ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        L_in = int(in_ids.shape[0])
        gen = student.generate(
            in_ids.unsqueeze(0), max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=list(STOP_TOKEN_IDS),   # audit (c): native stop on [151645, 151643]
        )
        out_ids = gen[0, L_in:].cpu()
        L_out = 0
        for i, t in enumerate(out_ids.tolist()):
            if t in STOP_TOKEN_IDS:
                break
            L_out = i + 1
        if L_out == 0:
            continue
        rollout = out_ids[:L_out]
        full = torch.cat([in_ids.cpu(), rollout]).to(device)
        lg_s = student(input_ids=full.unsqueeze(0)).logits[0].float()
        lg_m = t_math(input_ids=full.unsqueeze(0)).logits[0].float()

        per_t_kl = []
        for t in range(L_out):
            idx = L_in + t - 1
            if idx < 0:
                idx = L_in - 1
            c_t = build_candidate_set(
                lg_s[idx], {"math": lg_m[idx]}, R_x=["math"], C=C,
            )
            p_full = torch.softmax(lg_s[idx], dim=-1)
            q_full = torch.softmax(lg_m[idx], dim=-1)
            p_r = p_full[c_t]; p_r = (p_r / p_r.sum().clamp_min(1e-30))
            q_r = q_full[c_t]; q_r = (q_r / q_r.sum().clamp_min(1e-30))
            kl = (p_r * (torch.log(p_r.clamp_min(1e-30)) - torch.log(q_r.clamp_min(1e-30)))).sum()
            per_t_kl.append(float(kl.item()))
        if per_t_kl:
            kls.append(sum(per_t_kl) / len(per_t_kl))
        print(f"[check10-probe] probe {pid+1}/{len(probes)} mean_kl={kls[-1]:.6f} rollout_len={L_out}", flush=True)
    if not kls:
        return {"mean_kl": float("nan"), "per_prompt_kl": []}
    return {"mean_kl": sum(kls) / len(kls), "per_prompt_kl": kls}


def _build_en_prompt(q: str) -> str:
    """Chat-templated prompt. No Hindi system, no bullets — plain English math."""
    return build_chat_prompt(q, domain="math", lang=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--C", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16, help="grad-accum batch size")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--adv-clip", type=float, default=5.0)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--watchdog-gnorm", type=float, default=100.0)
    ap.add_argument("--out-dir", default=str(REPO / "scar_phase0" / "reports" / "check10"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        run_smoke(out_dir)
        return

    if not torch.cuda.is_available():
        raise SystemExit("CHECK 10 requires CUDA; run under the GPU-watch chain.")
    device = "cuda:0"
    print(f"[check10] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}",
          flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[check10] load student ← {BASE_MODEL}", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    student.gradient_checkpointing_enable()
    student.train()

    print(f"[check10] load T_math ← {TEACHER_PATHS['T_math']}", flush=True)
    t_math = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATHS["T_math"], dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=True, device_map={"": device}, low_cpu_mem_usage=True,
    )
    t_math.eval()
    for p in t_math.parameters():
        p.requires_grad_(False)

    # Optimizer: AdamW8bit if available, else AdamW fp32
    try:
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(student.parameters(), lr=args.lr, weight_decay=0.0)
        print("[check10] optimizer: bnb.AdamW8bit", flush=True)
    except Exception as e:
        print(f"[check10] bitsandbytes unavailable ({e}); using torch.AdamW", flush=True)
        optim = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    train_rows, probe_rows = _load_gsm8k_en_train(args.n_train, args.n_probe)
    print(f"[check10] loaded train={len(train_rows)} probe={len(probe_rows)}", flush=True)

    # STEP 0 KL on probes (student is fresh, == π_0)
    student.eval()
    kl_start = _measure_kl_probe(student, t_math, tok, probe_rows, device,
                                 args.max_new_tokens, args.C)
    print(f"[check10] kl_start mean = {kl_start['mean_kl']:.6f}", flush=True)
    with (out_dir / "kl_start.json").open("w") as f:
        json.dump(kl_start, f, indent=2)

    # Training: 1 epoch over train_rows with grad-accum of args.batch
    student.train()
    loss_log: List[dict] = []
    step_idx = 0
    accum_count = 0
    bad_streak = 0
    optim.zero_grad(set_to_none=True)

    for i, row in enumerate(train_rows):
        q = row["question_en"]
        chat = _build_en_prompt(q)
        in_ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        L_in = int(in_ids.shape[0])
        with torch.no_grad():
            gen = student.generate(
                in_ids.unsqueeze(0), max_new_tokens=args.max_new_tokens, do_sample=False,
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
            continue
        rollout = out_ids[:L_out].to(device)
        full = torch.cat([in_ids, rollout])

        # Student: grad flow; T_math: no_grad
        lg_s_all = student(input_ids=full.unsqueeze(0)).logits[0]      # (L, V) bf16, grad
        with torch.no_grad():
            lg_m_all = t_math(input_ids=full.unsqueeze(0)).logits[0]   # (L, V) bf16

        per_t_kl = []
        for t in range(L_out):
            idx = L_in + t - 1
            if idx < 0:
                idx = L_in - 1
            s_logits = lg_s_all[idx].float()
            m_logits = lg_m_all[idx].float()
            c_t = build_candidate_set(s_logits.detach(), {"math": m_logits}, R_x=["math"], C=args.C)
            p_sub = F.softmax(s_logits, dim=-1)[c_t]
            p_sub = p_sub / p_sub.sum().clamp_min(1e-30)
            q_sub = F.softmax(m_logits, dim=-1)[c_t].detach()
            q_sub = q_sub / q_sub.sum().clamp_min(1e-30)
            kl = (p_sub * (torch.log(p_sub.clamp_min(1e-30)) - torch.log(q_sub.clamp_min(1e-30)))).sum()
            # advantage-clip style: clamp per-position KL at adv_clip
            kl = torch.clamp(kl, max=args.adv_clip)
            per_t_kl.append(kl)
        loss = torch.stack(per_t_kl).mean() / args.batch   # grad-accum scaling
        loss.backward()
        accum_count += 1

        print(f"[check10-accum] prompt {i+1}/{len(train_rows)} rollout_len={L_out} "
              f"loss_micro={float(loss.item())*args.batch:.6f} "
              f"accum_count={accum_count}/{args.batch}", flush=True)

        if accum_count >= args.batch:
            # Watchdog on pre-clip gnorm
            pre_gnorm = torch.sqrt(sum((p.grad.detach().float().pow(2).sum()
                                        for p in student.parameters() if p.grad is not None),
                                       start=torch.zeros((), device=device))).item()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            if pre_gnorm > args.watchdog_gnorm or not math.isfinite(pre_gnorm):
                bad_streak += 1
                print(f"[check10-watchdog] step {step_idx+1}: pre_gnorm={pre_gnorm:.2f} > {args.watchdog_gnorm}; "
                      f"SKIP (streak={bad_streak})", flush=True)
                optim.zero_grad(set_to_none=True)
                loss_log.append({"step": step_idx + 1, "pre_gnorm": pre_gnorm, "skipped": True})
            else:
                bad_streak = 0
                optim.step()
                optim.zero_grad(set_to_none=True)
                loss_log.append({"step": step_idx + 1, "pre_gnorm": pre_gnorm, "skipped": False})
                print(f"[check10-step] step {step_idx+1}  pre_gnorm={pre_gnorm:.4f}", flush=True)
            step_idx += 1
            accum_count = 0
            if bad_streak >= 10:
                raise SystemExit("[check10-watchdog] 10 consecutive bad steps; aborting.")

    # If a partial accum remains, drop it (keep step boundaries clean).
    if accum_count > 0:
        print(f"[check10] dropping partial accum of {accum_count} micro-batches", flush=True)
        optim.zero_grad(set_to_none=True)

    # END KL
    student.eval()
    kl_end = _measure_kl_probe(student, t_math, tok, probe_rows, device,
                               args.max_new_tokens, args.C)
    print(f"[check10] kl_end mean = {kl_end['mean_kl']:.6f}", flush=True)
    with (out_dir / "kl_end.json").open("w") as f:
        json.dump(kl_end, f, indent=2)
    with (out_dir / "loss.jsonl").open("w") as f:
        for r in loss_log:
            f.write(json.dumps(r) + "\n")

    delta = kl_end["mean_kl"] - kl_start["mean_kl"]
    passed = (math.isfinite(kl_start["mean_kl"]) and math.isfinite(kl_end["mean_kl"])
              and kl_end["mean_kl"] < kl_start["mean_kl"])
    verdict = "PASS" if passed else "FAIL"
    verdict_doc = {
        "check": "check10",
        "verdict": verdict,
        "kl_start": kl_start["mean_kl"],
        "kl_end": kl_end["mean_kl"],
        "delta": delta,
        "n_train": len(train_rows), "n_probe": len(probe_rows),
        "n_opt_steps": step_idx,
        "pass_criteria": {"kl_end < kl_start": passed},
    }
    with (out_dir / "verdict.json").open("w") as f:
        json.dump(verdict_doc, f, indent=2)
    print(f"[check10] VERDICT={verdict}  kl_start={kl_start['mean_kl']:.6f}  "
          f"kl_end={kl_end['mean_kl']:.6f}  delta={delta:+.6f}", flush=True)
    sys.exit(0 if passed else 2)


def run_smoke(out_dir: Path):
    """Forced-PASS smoke: synthetic kl_start > kl_end. Exercises verdict logic
    and output schema without touching GPU."""
    print("[check10-smoke] forced-PASS synthetic smoke", flush=True)
    kl_start = {"mean_kl": 1.2345, "per_prompt_kl": [1.2, 1.3, 1.4, 1.1]}
    kl_end   = {"mean_kl": 0.4567, "per_prompt_kl": [0.5, 0.4, 0.4, 0.5]}
    loss_log = [{"step": i + 1, "pre_gnorm": 0.5 + i * 0.1, "skipped": False} for i in range(7)]
    delta = kl_end["mean_kl"] - kl_start["mean_kl"]
    passed = kl_end["mean_kl"] < kl_start["mean_kl"]
    verdict = "PASS" if passed else "FAIL"
    assert verdict == "PASS", f"forced-PASS smoke returned {verdict}"
    assert delta < 0
    doc = {
        "check": "check10",
        "verdict": verdict,
        "kl_start": kl_start["mean_kl"],
        "kl_end": kl_end["mean_kl"],
        "delta": delta,
        "n_train": 10, "n_probe": 4, "n_opt_steps": 7,
        "pass_criteria": {"kl_end < kl_start": passed},
    }
    with (out_dir / "smoke_kl_start.json").open("w") as f:
        json.dump(kl_start, f, indent=2)
    with (out_dir / "smoke_kl_end.json").open("w") as f:
        json.dump(kl_end, f, indent=2)
    with (out_dir / "smoke_loss.jsonl").open("w") as f:
        for r in loss_log:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "smoke_verdict.json").open("w") as f:
        json.dump(doc, f, indent=2)
    # Required-keys sanity
    for k in ("verdict", "kl_start", "kl_end", "delta", "pass_criteria", "n_opt_steps"):
        assert k in doc, f"missing key in verdict.json: {k}"
    print("[check10-smoke] PASS", flush=True)


if __name__ == "__main__":
    main()
