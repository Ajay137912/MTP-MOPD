"""
sft_warmup.py — SFT warmup for the student before OPD training.

Why: the untrained Qwen2.5-7B base doesn't know when to stop generating.
Every OPD rollout hits the 768-token cap → 100% truncation → half the
training signal is noise. A short SFT pass on T_gen-produced answers
teaches the student to emit <|im_end|> at a natural stopping point.

What it does:
  1. Pick 200 prompts from opd_composite_train.jsonl (stratified by domain).
  2. Generate greedy answers with T_gen (the generalist teacher) using the
     same stop-token logic as opd_train_async: EOS + turn markers +
     <|im_end|> append.
  3. Fine-tune student on (prompt, answer) pairs for 1 epoch with standard
     cross-entropy (teacher-forced).
  4. Save as models/student_sft_warmup/ — becomes the starting point for
     all 6 OPD strategies.

Fairness: ALL 6 strategies start from the SAME warmup checkpoint. The
warmup only teaches "how to stop", not any task knowledge. So this
doesn't bias any strategy relative to another.

Usage:
    source /home/ajay-stu-acl/venv_sft/bin/activate
    export BIG=/fsx/ajay-stu/ML_ACL_conference
    export PROJ=/fsx/ajay-stu/ML_ACL_conference
    export HF_HOME=/home/ajay-stu-acl/hf_cache

    # smoke test (10 prompts, ~2 min, no checkpoint saved)
    SFT_SMOKE=1 python sft_warmup.py

    # real run (200 prompts, ~30 min)
    python sft_warmup.py --n 200 --out $BIG/models/student_sft_warmup
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opd_train import (                                           # noqa: E402
    BIG, BASE_MODEL, TEACHER_PATHS, build_chat_prompt,
)
from qwen_stop import PAD_TOKEN_ID, STOP_TOKEN_IDS              # noqa: E402

TURN_MARKERS = ["<|im_start|>", "\nuser\n", "\nassistant\n", "\nsystem\n"]
IM_END_ID = 151645


def stratified_sample(path: Path, n: int, seed: int = 42):
    """Pick ~n prompts spread across domains."""
    rows = [json.loads(l) for l in path.open()]
    random.Random(seed).shuffle(rows)
    buckets = defaultdict(list)
    for r in rows:
        buckets[r.get("_domain", "unknown")].append(r)
    per = max(1, n // max(1, len(buckets)))
    picked = []
    for k, items in buckets.items():
        picked.extend(items[:per])
    # Pad with random extras if under n.
    extras = [r for r in rows if r not in picked]
    picked.extend(extras[:max(0, n - len(picked))])
    return picked[:n]


@torch.no_grad()
def generate_target(teacher, tok, prompt: str, max_new: int = 512) -> str:
    """Greedy generation with turn-marker stops. Trim at first marker."""
    dev = next(teacher.parameters()).device
    enc = tok(prompt, return_tensors="pt",
              truncation=True, max_length=2048).to(dev)
    out = teacher.generate(
        **enc, max_new_tokens=max_new, do_sample=False,
        eos_token_id=STOP_TOKEN_IDS, pad_token_id=PAD_TOKEN_ID,
        stop_strings=TURN_MARKERS, tokenizer=tok,
    )
    text = tok.decode(out[0, enc["input_ids"].shape[1]:],
                      skip_special_tokens=False)
    # Trim at first marker.
    for m in TURN_MARKERS:
        i = text.find(m)
        if i >= 0:
            text = text[:i]
            break
    # Strip trailing <|im_end|> and whitespace, then re-append cleanly.
    text = text.rstrip()
    if text.endswith("<|im_end|>"):
        text = text[:-len("<|im_end|>")].rstrip()
    return text + "<|im_end|>"


def build_targets(prompts_rows, teacher, tok, max_new: int = 512,
                  cache_path: Optional[Path] = None,
                  save_every: int = 50,
                  already_saved: Optional[list] = None):
    """Generate a target answer for each row via T_gen. Returns pairs.

    Saves to cache_path incrementally every `save_every` prompts so a crash
    at prompt 800/1000 doesn't lose the first 800.

    `already_saved`: list of pairs already in the cache file. Writes
    already_saved + pairs on every incremental flush, so we never truncate
    the resumed cache.
    """
    pairs = []
    base = list(already_saved) if already_saved else []
    for i, row in enumerate(prompts_rows):
        p = build_chat_prompt(row["prompt"],
                              row.get("_domain", "math"),
                              row.get("_lang"))
        try:
            tgt = generate_target(teacher, tok, p, max_new=max_new)
        except Exception as e:
            print(f"[sft] skip {i}: {e}", flush=True)
            continue
        pairs.append({"prompt": p, "target": tgt,
                      "domain": row.get("_domain")})
        if (i + 1) % 20 == 0:
            print(f"[sft] generated {i+1}/{len(prompts_rows)} "
                  f"(cache={len(base)+len(pairs)})", flush=True)
        if cache_path and (i + 1) % save_every == 0:
            with cache_path.open("w") as f:
                for pr in base + pairs:
                    f.write(json.dumps(pr) + "\n")
    return pairs


def train_sft(student, tok, pairs, out_dir: Path, lr: float = 1e-5,
              batch: int = 2, grad_accum: int = 8, epochs: int = 1):
    """Teacher-forced cross-entropy on (prompt, target) pairs.

    Loss is masked to the target tokens only — the prompt tokens contribute
    no gradient (they're what the model conditions on, not what it must
    produce).
    """
    # 8-bit AdamW: ~4× less optimizer memory than FP32 moments.
    # Essential on contested nodes where another process holds some of GPU 0.
    try:
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(student.parameters(), lr=lr)
        print("[sft] using bitsandbytes AdamW8bit", flush=True)
    except Exception as e:
        print(f"[sft] AdamW8bit unavailable ({e}); falling back to fp32",
              flush=True)
        optim = torch.optim.AdamW(student.parameters(), lr=lr)
    student.train()
    student_dev = next(student.parameters()).device

    accum = 0
    step = 0
    seen = 0
    t0 = time.time()

    for ep in range(epochs):
        order = list(range(len(pairs)))
        random.Random(42 + ep).shuffle(order)

        for i in order:
            pair = pairs[i]
            full = pair["prompt"] + pair["target"]
            # Tokenise prompt alone to get its length (for masking).
            prompt_ids = tok(pair["prompt"], add_special_tokens=False,
                             truncation=True, max_length=2048).input_ids
            full_ids = tok(full, add_special_tokens=False,
                           truncation=True, max_length=4096).input_ids
            if len(full_ids) <= len(prompt_ids):
                continue  # empty target

            ids = torch.tensor(full_ids, device=student_dev).unsqueeze(0)
            labels = ids.clone()
            # Mask prompt region: no loss contribution from these positions.
            labels[0, :len(prompt_ids)] = -100

            out = student(input_ids=ids, labels=labels, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()

            accum += 1
            seen += 1
            if accum == grad_accum:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                accum = 0
                step += 1
                if step % 2 == 0:
                    print(f"[sft] ep{ep+1} step={step} seen={seen} "
                          f"loss={float(out.loss):.4f} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)

    # Save.
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[sft] saved → {out_dir}  ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",
                    default=str(BIG / "data" / "student_train"
                                / "opd_composite_train.jsonl"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--teacher-gpu", type=int, default=1)
    ap.add_argument("--student-gpus", default="0,7")
    ap.add_argument("--out", default=str(BIG / "models" /
                                         "student_sft_warmup"))
    ap.add_argument("--resume-pairs", action="store_true",
                    help="Skip generation if cached pairs file exists.")
    args = ap.parse_args()

    if os.environ.get("SFT_SMOKE") == "1":
        args.n = 10
        args.out = str(Path(args.out).parent / "student_sft_smoke")
        print("[sft] SMOKE mode: n=10, won't overwrite real warmup",
              flush=True)

    # 1. Pick prompts.
    rows = stratified_sample(Path(args.data), args.n)
    print(f"[sft] sampled {len(rows)} prompts across "
          f"{len(set(r.get('_domain') for r in rows))} domains", flush=True)

    # 2. Load tokenizer.
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 3. Load T_gen (frozen, for generating targets).
    print(f"[sft] loading T_gen on cuda:{args.teacher_gpu} ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATHS["T_gen"], torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
        device_map={"": f"cuda:{args.teacher_gpu}"},
        low_cpu_mem_usage=True)
    teacher.eval()

    # 4. Generate target answers (and SAVE immediately so a later OOM
    # doesn't throw away an hour of generation).
    pairs_path = Path(args.out).parent / f"{Path(args.out).name}_pairs.jsonl"
    pairs_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume_pairs and pairs_path.exists():
        pairs = [json.loads(l) for l in pairs_path.open()]
        print(f"[sft] loaded {len(pairs)} cached pairs from {pairs_path}",
              flush=True)
        # If some generated but not all, continue from where we stopped.
        if len(pairs) < len(rows):
            print(f"[sft] resuming generation at {len(pairs)}/{len(rows)}",
                  flush=True)
            remaining = rows[len(pairs):]
            more = build_targets(remaining, teacher, tok,
                                 max_new=args.max_new,
                                 cache_path=pairs_path,
                                 save_every=50,
                                 already_saved=pairs)
            pairs.extend(more)
            with pairs_path.open("w") as f:
                for p in pairs:
                    f.write(json.dumps(p) + "\n")
    else:
        t0 = time.time()
        pairs = build_targets(rows, teacher, tok, max_new=args.max_new,
                              cache_path=pairs_path, save_every=50)
        print(f"[sft] built {len(pairs)} pairs in {time.time()-t0:.0f}s",
              flush=True)
        with pairs_path.open("w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
        print(f"[sft] cached pairs → {pairs_path}", flush=True)

    # Free T_gen before loading the student.
    del teacher
    torch.cuda.empty_cache()

    # Check for contested GPUs before loading student (fail fast).
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"]).decode()
        for line in out.strip().split("\n"):
            idx, used, total = [int(x.strip()) for x in line.split(",")]
            if idx in [int(g) for g in args.student_gpus.split(",")]:
                if used > 5000:
                    print(f"[sft] WARNING: GPU {idx} already uses "
                          f"{used}/{total} MiB — may OOM", flush=True)
    except Exception:
        pass

    # 5. Load student.
    gpus = [int(g) for g in args.student_gpus.split(",")]
    mm = {g: "78GiB" for g in gpus}
    print(f"[sft] loading student on {gpus} ...", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True, device_map="auto",
        max_memory=mm, low_cpu_mem_usage=True)

    # 6. Train.
    train_sft(student, tok, pairs, Path(args.out),
              lr=args.lr, batch=args.batch,
              grad_accum=args.grad_accum, epochs=args.epochs)


if __name__ == "__main__":
    main()