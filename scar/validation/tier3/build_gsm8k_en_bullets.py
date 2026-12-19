"""build_gsm8k_en_bullets.py — TASK 6: GSM8K English + '+ answer in exactly 3 bullets'.

Produces a 100-row train + 20-row dev split for CHECK 10's planned ablation
extension (single-teacher + format, no Hindi). Deduplicates against:
  - D5 training pool (data/student_train/opd_composite_train.jsonl)
  - CHECK-11 Hindi training (scar_phase0/check11_data/gsm8k_hi_3bullets_train_1000.jsonl)
  - CHECK-11 Hindi dev (scar_phase0/check11_data/gsm8k_hi_3bullets_dev_200.jsonl)
  - Paper-eval GSM8K English test (scar_phase0/paper_eval_data/gsm8k_en_test.jsonl)

Dev sha256s are appended to scar_phase0/blocklist_hashes.txt BEFORE any training
use (same protocol as CHECK 11).

Sampling: random.Random(0xC10B) over GSM8K-train; take the first 120 that are
NOT in any dedup pool. Split 100 / 20. If fewer than 120 unique available, STOP
and report.

Run:
    python scar_phase0/tier3_pipeline/build_gsm8k_en_bullets.py
    python scar_phase0/tier3_pipeline/build_gsm8k_en_bullets.py --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import List, Tuple

REPO = Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
OUT_DIR = REPO / "scar_phase0" / "check10_ablation_data"
TRAIN_FILE = OUT_DIR / "gsm8k_en_3bullets_train_100.jsonl"
DEV_FILE = OUT_DIR / "gsm8k_en_3bullets_dev_20.jsonl"
SAMPLES_FILE = OUT_DIR / "sample_prompts.md"
BLOCKLIST = REPO / "scar_phase0" / "blocklist_hashes.txt"

D5 = REPO / "data" / "student_train" / "opd_composite_train.jsonl"
CHECK11_TRAIN = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_train_1000.jsonl"
CHECK11_DEV = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_dev_200.jsonl"
PAPER_GSM8K_TEST = REPO / "scar_phase0" / "paper_eval_data" / "gsm8k_en_test.jsonl"

SUFFIX = " + answer in exactly 3 bullets"
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def _h(s: str) -> str:
    return hashlib.sha256(_norm(s).encode("utf-8")).hexdigest()


def _dedup_pool() -> set:
    """Union of all question hashes we must not overlap."""
    pool: set = set()

    def _add_from_file(path: Path, keys: Tuple[str, ...]):
        if not path.exists():
            print(f"[dedup] MISSING {path}", flush=True)
            return
        n = 0
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                for k in keys:
                    v = r.get(k)
                    if isinstance(v, str) and v:
                        pool.add(_h(v))
                        n += 1
        print(f"[dedup] {path.name}: {n} hashes added (via {keys})", flush=True)

    _add_from_file(D5, ("question", "prompt", "input", "text", "instruction"))
    _add_from_file(CHECK11_TRAIN, ("question_en", "question_hi", "prompt"))
    _add_from_file(CHECK11_DEV, ("question_en", "question_hi", "prompt"))
    _add_from_file(PAPER_GSM8K_TEST, ("question",))
    return pool


def _load_gsm8k_train():
    try:
        os.environ.pop("HF_HUB_OFFLINE", None)
        from datasets import load_dataset
        return load_dataset("openai/gsm8k", "main", split="train")
    except Exception as e:
        raise SystemExit(f"[build] failed to load GSM8K-train: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="Build the dedup pool and verify adapter resolution; do not download or write")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool = _dedup_pool()
    print(f"[build] dedup pool size: {len(pool)}", flush=True)

    if args.smoke:
        print("[build] smoke: pool built; skipping download and write", flush=True)
        # Sanity: dedup file exists for each known source
        for p in (D5, CHECK11_TRAIN, CHECK11_DEV, PAPER_GSM8K_TEST):
            assert p.exists(), f"missing dedup source: {p}"
        print("[build] SMOKE PASS", flush=True)
        return

    ds = _load_gsm8k_train()
    print(f"[build] GSM8K-train loaded: {len(ds)} rows", flush=True)

    rng = random.Random(0xC10B)
    order = list(range(len(ds)))
    rng.shuffle(order)

    picked: List[dict] = []
    picked_hashes: set = set()
    for i in order:
        r = ds[i]
        q = r["question"]
        h = _h(q)
        if h in pool:
            continue
        if h in picked_hashes:
            continue
        picked_hashes.add(h)
        picked.append({
            "source": "gsm8k_train",
            "source_id": i,
            "question_en": q,
            "answer_en": r["answer"],
            "prompt": q + SUFFIX,       # same '+ bullets' trick CHECK 11 uses
            "sha256": h,
        })
        if len(picked) >= 120:
            break

    if len(picked) < 120:
        raise SystemExit(
            f"[build] STOP: only {len(picked)} unique rows available after dedup "
            f"(need 120). Pool too tight.")

    train = picked[:100]
    dev = picked[100:]

    with TRAIN_FILE.open("w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with DEV_FILE.open("w") as f:
        for r in dev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Append dev hashes to blocklist BEFORE any downstream use
    ts = __import__("datetime").datetime.utcnow().isoformat() + "Z"
    with BLOCKLIST.open("a") as f:
        f.write(f"\n# {ts} — CHECK 10 ablation ext dev (gsm8k_en_3bullets_dev_20.jsonl)\n")
        for r in dev:
            f.write(r["sha256"] + "\n")

    # Sample dump (first 5 rows) for eyeball
    with SAMPLES_FILE.open("w") as f:
        f.write("# CHECK 10 ablation extension — English + 3 bullets samples (first 5 train)\n\n")
        f.write(f"Suffix appended (not translated): `{SUFFIX.strip()}`\n\n")
        for i, r in enumerate(train[:5]):
            f.write(f"## Sample {i+1} (source_id {r['source_id']})\n\n")
            f.write(f"**Question (English):**\n\n> {r['question_en']}\n\n")
            f.write(f"**Final prompt:**\n\n> {r['prompt']}\n\n")
            f.write(f"**sha256**: `{r['sha256']}`\n\n---\n\n")

    # Hash the output files themselves
    def _fhash(p: Path) -> str:
        h = hashlib.sha256()
        h.update(p.read_bytes())
        return h.hexdigest()

    print(f"[build] wrote train={len(train)}  dev={len(dev)}", flush=True)
    print(f"[build]   {TRAIN_FILE}  sha256={_fhash(TRAIN_FILE)[:16]}", flush=True)
    print(f"[build]   {DEV_FILE}    sha256={_fhash(DEV_FILE)[:16]}", flush=True)
    print(f"[build]   {SAMPLES_FILE}", flush=True)
    print(f"[build] blocklist appended: +{len(dev)} hashes -> {BLOCKLIST}", flush=True)


if __name__ == "__main__":
    main()
