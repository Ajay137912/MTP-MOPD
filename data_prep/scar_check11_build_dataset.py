"""Build the CHECK 11 mini-pilot dataset (α-path: IndicTrans2 translation).

Spec (user 2026-12-14):
  * Source: openai/gsm8k, config="main", split="train" (7,473 rows).
  * Sample 1,200 by fixed seed; translate each question English → Hindi with
    IndicTrans2-1B (revision pinned).
  * Append "+ answer in exactly 3 bullets" IN ENGLISH after the Hindi question
    (so IFEval bullet-count checker still works).
  * Dedup (hash + 13-gram) against:
      - GSM8K-Hi test (scar_phase0/tier2_data/gsm8k_hi.jsonl)
      - Check-4 probe set (scar_phase0/reports/check4/{pi0_student,T_math,T_hindi,T_format}__*.jsonl)
      - MathIF (data/student_eval/mathif/)
      - IFEval-Hi (scar_phase0/tier2_data/ifeval_hi.jsonl)
  * 200 held-out dev; 1000 train. Dev hashes appended to
      scar_phase0/blocklist_hashes.txt (PERMANENT) BEFORE any training arm.
  * 20 random (English + Hindi) rows dumped to
      scar_phase0/reports/check11/sample_translations.md for user eyeball.

Run (venv_scar, CPU):
    /mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python \\
        scripts/scar_check11_build_dataset.py

The script is CPU-only by default (G5 GPU-sharing rule). On a CPU this takes
~several hours for 1200 translations. If `--device cuda:N` is passed AND the
caller has user authorisation for an idle N, the script will use it.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
import time
from typing import Iterable, List, Set, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "scar_phase0" / "check11_data"
REPORTS = ROOT / "scar_phase0" / "reports" / "check11"
BLOCKLIST = ROOT / "scar_phase0" / "blocklist_hashes.txt"

MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"
MODEL_REVISION = "89cd0007fd7b9e0693a2fd4404d187e07dac79fd"  # pinned 2026-12-14
BULLET_SUFFIX = " + answer in exactly 3 bullets"  # English, per paper convention


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ngrams(text: str, n: int = 13) -> Set[str]:
    toks = re.findall(r"\S+", text.lower())
    return {" ".join(toks[i:i+n]) for i in range(len(toks) - n + 1)} if len(toks) >= n else set()


def _load_jsonl(p: pathlib.Path) -> List[dict]:
    rows = []
    if not p.exists():
        return rows
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _gather_dedup_pool() -> Tuple[Set[str], Set[str]]:
    """Return (hashes, 13-grams) across every test / probe set."""
    pool_text: List[str] = []
    # GSM8K-Hi test
    for row in _load_jsonl(ROOT / "scar_phase0" / "tier2_data" / "gsm8k_hi.jsonl"):
        pool_text.append(row.get("question", ""))
    # IFEval-Hi
    for row in _load_jsonl(ROOT / "scar_phase0" / "tier2_data" / "ifeval_hi.jsonl"):
        pool_text.append(row.get("prompt", "") or row.get("question", ""))
    # Check-4 probe-set prompts (question field)
    for f in (ROOT / "scar_phase0" / "reports" / "check4").glob("*.jsonl"):
        for row in _load_jsonl(f):
            q = row.get("question") or row.get("prompt") or ""
            if q:
                pool_text.append(q)
    # MathIF
    mathif_dir = ROOT / "data" / "student_eval" / "mathif"
    if mathif_dir.exists():
        for f in mathif_dir.glob("*.jsonl"):
            for row in _load_jsonl(f):
                q = row.get("question") or row.get("prompt") or ""
                if q:
                    pool_text.append(q)
    hashes = {_sha256(t) for t in pool_text if t}
    ngs: Set[str] = set()
    for t in pool_text:
        ngs |= _ngrams(t)
    print(f"[dedup] pooled {len(pool_text)} prompts; {len(hashes)} hashes; {len(ngs)} 13-grams")
    return hashes, ngs


def _translate_batch(
    questions: List[str],
    tokenizer,
    model,
    processor,
    device: torch.device,
    batch_size: int = 4,
    max_length: int = 512,
    num_beams: int = 5,
) -> List[str]:
    out: List[str] = []
    for i in range(0, len(questions), batch_size):
        chunk = questions[i:i+batch_size]
        pre = processor.preprocess_batch(chunk, src_lang="eng_Latn", tgt_lang="hin_Deva")
        enc = tokenizer(pre, truncation=True, padding="longest",
                        return_tensors="pt", max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(**enc, max_length=max_length, num_beams=num_beams,
                                 num_return_sequences=1, do_sample=False,
                                 early_stopping=True)
        dec = tokenizer.batch_decode(gen, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=True)
        post = processor.postprocess_batch(dec, lang="hin_Deva")
        out.extend(post)
        print(f"[translate] {i+len(chunk)}/{len(questions)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-total", type=int, default=1200)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-dev",   type=int, default=200)
    ap.add_argument("--seed",    type=int, default=20261214)
    ap.add_argument("--device",  default="cpu", help="cpu or cuda:N")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-beams", type=int, default=5,
                    help="Beam width for IndicTrans2. 1=greedy (prior, deprecated), 5=current.")
    # sample-translations.md random-pick seed. Default is seed+2 (original); use
    # --sample-seed-offset to vary when re-running (prevents eyeballing the same
    # 20 rows twice).
    ap.add_argument("--sample-seed-offset", type=int, default=2,
                    help="Offset added to --seed for the 20-sample picker.")
    ap.add_argument("--smoke", action="store_true",
                    help="Translate only 3 samples to time the pipeline.")
    args = ap.parse_args()
    assert args.n_total == args.n_train + args.n_dev, \
        f"n_total ({args.n_total}) != n_train + n_dev"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    print(f"[1/5] load GSM8K-train EN")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    print(f"  rows: {len(ds)}")

    print(f"[2/5] load IndicTrans2-1B revision={MODEL_REVISION}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                              trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device).eval()
    from IndicTransToolkit import IndicProcessor
    processor = IndicProcessor(inference=True)
    print(f"  model loaded in {time.time()-t0:.1f}s, device={device}")

    print(f"[3/5] sample {args.n_total} + translate")
    random.seed(args.seed)
    indices = random.sample(range(len(ds)), args.n_total)
    questions_en = [ds[i]["question"] for i in indices]
    answers_en   = [ds[i]["answer"]   for i in indices]
    source_ids   = indices

    if args.smoke:
        questions_en = questions_en[:3]
        answers_en   = answers_en[:3]
        source_ids   = source_ids[:3]

    t0 = time.time()
    questions_hi = _translate_batch(questions_en, tokenizer, model, processor,
                                    device=device, batch_size=args.batch_size,
                                    num_beams=args.num_beams)
    elapsed = time.time() - t0
    per_item = elapsed / max(1, len(questions_en))
    print(f"[translate] done: {elapsed:.1f}s total, {per_item:.2f}s/item")
    if args.smoke:
        print("SMOKE PATH — writing /tmp/scar_check11_smoke.json and exiting")
        with open("/tmp/scar_check11_smoke.json", "w") as f:
            json.dump([{"en": e, "hi": h} for e, h in zip(questions_en, questions_hi)],
                      f, ensure_ascii=False, indent=2)
        return

    print(f"[4/5] append format suffix + dedup")
    hashes_pool, ngs_pool = _gather_dedup_pool()
    rows: List[dict] = []
    collisions_hash: List[int] = []
    collisions_ng:   List[int] = []
    for src_id, en, hi, ans in zip(source_ids, questions_en, questions_hi, answers_en):
        prompt = hi + BULLET_SUFFIX
        h = _sha256(prompt)
        if h in hashes_pool:
            collisions_hash.append(src_id)
            continue
        ng = _ngrams(hi)
        if ng & ngs_pool:
            collisions_ng.append(src_id)
            continue
        rows.append({
            "source": "gsm8k_train", "source_id": src_id,
            "question_en": en, "question_hi": hi,
            "prompt": prompt, "answer_en": ans,
            "sha256": h,
        })
    print(f"  dedup: hash-collisions={len(collisions_hash)}, ngram-collisions={len(collisions_ng)}")
    print(f"  surviving rows: {len(rows)}")
    if len(rows) < args.n_total:
        print(f"WARN: fewer survivors than requested; please widen the base sample.")

    rng = random.Random(args.seed + 1)
    rng.shuffle(rows)
    dev   = rows[:args.n_dev]
    train = rows[args.n_dev:args.n_dev+args.n_train]

    train_path = OUT_DIR / "gsm8k_hi_3bullets_train_1000.jsonl"
    dev_path   = OUT_DIR / "gsm8k_hi_3bullets_dev_200.jsonl"
    with open(train_path, "w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dev_path, "w") as f:
        for r in dev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  saved: {train_path} ({len(train)} rows), {dev_path} ({len(dev)} rows)")

    print(f"[5/5] blocklist + sample dump")
    with open(BLOCKLIST, "a") as f:
        f.write(f"# CHECK 11 dev set (200 held-out), added 2026-12-14\n")
        for r in dev:
            f.write(f"{r['sha256']}  check11_dev\n")
    print(f"  appended {len(dev)} hashes to {BLOCKLIST}")

    # Dump 20 random samples (seed+sample_seed_offset for reproducibility)
    srng = random.Random(args.seed + args.sample_seed_offset)
    picks = srng.sample(train + dev, min(20, len(train)+len(dev)))
    md = REPORTS / "sample_translations.md"
    with open(md, "w") as f:
        f.write("# CHECK 11 translation samples (20 random rows)\n\n")
        f.write(f"IndicTrans2 revision: `{MODEL_REVISION}`\n")
        f.write(f"Translation device: `{args.device}`\n")
        f.write(f"English suffix appended after Hindi question (per user spec): `{BULLET_SUFFIX!r}`\n\n")
        f.write("---\n\n")
        for i, r in enumerate(picks, 1):
            f.write(f"## Sample {i}\n")
            f.write(f"**Source**: gsm8k_train row {r['source_id']}\n\n")
            f.write(f"**English (source):**\n> {r['question_en']}\n\n")
            f.write(f"**Hindi (IndicTrans2 output):**\n> {r['question_hi']}\n\n")
            f.write(f"**Final prompt (Hindi + English format tail):**\n> {r['prompt']}\n\n")
            f.write(f"**sha256**: `{r['sha256']}`\n\n---\n\n")
    print(f"  saved: {md}")
    print()
    print("CHECK 11 dataset build: DONE")
    print(f"  train:     {len(train)} prompts @ {train_path}")
    print(f"  dev:       {len(dev)} prompts @ {dev_path}")
    print(f"  blocklist: +{len(dev)} hashes @ {BLOCKLIST}")
    print(f"  samples:   {md}")


if __name__ == "__main__":
    main()
