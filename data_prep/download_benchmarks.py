"""Download and prepare all benchmark datasets for evaluation.

Run with: /mnt/md0/karthika/anaconda3/envs/repro/bin/python -I scripts/download_benchmarks.py
"""
from __future__ import annotations
import json
import os
import pathlib
import sys

EVALDIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "student_eval"


def download_indicqa():
    """Download IndicQA for bn, ta, te, hi. Filter empty answers."""
    from datasets import load_dataset
    out = EVALDIR / "indicqa"
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for lang in ["hi", "bn", "ta", "te"]:
        ds = load_dataset("ai4bharat/IndicQA", f"indicqa.{lang}", split="test",
                          trust_remote_code=True)
        rows = []
        for r in ds:
            ans = r.get("answers", {})
            texts = ans.get("text", []) if isinstance(ans, dict) else []
            if texts and any(t.strip() for t in texts):
                rows.append({
                    "question": r["question"],
                    "context": r["context"],
                    "answers": texts,
                    "id": r.get("id", ""),
                    "lang": lang,
                })
        fp = out / f"{lang}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  IndicQA {lang}: {len(rows)} samples -> {fp}")
        total += len(rows)
    print(f"  IndicQA total: {total} samples")
    return total


def download_xhotpotqa():
    """Download XHotpotQA. Try multiple HF sources."""
    out = EVALDIR / "xhotpotqa"
    out.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from huggingface_hub import list_datasets

    # Search for the dataset
    candidates = [
        "hotpotqa/hotpot_qa",  # original HotpotQA
    ]

    # Try searching HF for XHotpotQA
    print("  Searching HF for XHotpotQA...")
    try:
        results = list(list_datasets(search="XHotpotQA", limit=10))
        for r in results:
            print(f"    Found: {r.id}")
            candidates.insert(0, r.id)
    except Exception as e:
        print(f"    Search failed: {e}")

    try:
        results = list(list_datasets(search="xhotpotqa", limit=10))
        for r in results:
            if r.id not in candidates:
                print(f"    Found: {r.id}")
                candidates.insert(0, r.id)
    except Exception:
        pass

    # Try loading original HotpotQA as fallback
    for cand in candidates:
        try:
            print(f"  Trying dataset: {cand}")
            if "hotpot" in cand.lower() and "x" not in cand.lower():
                ds = load_dataset(cand, "distractor", split="validation",
                                  trust_remote_code=True)
            else:
                ds = load_dataset(cand, split="test", trust_remote_code=True)
            rows = [dict(r) for r in ds]
            fp = out / "raw.jsonl"
            with open(fp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            print(f"  XHotpotQA from {cand}: {len(rows)} samples -> {fp}")
            return len(rows)
        except Exception as e:
            print(f"    Failed: {e}")

    print("  WARNING: Could not find XHotpotQA dataset. Will need manual download.")
    return 0


def download_humaneval():
    """Download original HumanEval for Python code + tests."""
    from datasets import load_dataset
    out = EVALDIR / "humaneval"
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("openai/openai_humaneval", split="test",
                      trust_remote_code=True)
    rows = [dict(r) for r in ds]
    fp = out / "humaneval.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  HumanEval: {len(rows)} samples -> {fp}")
    return len(rows)


def prepare_mhumaneval_expert():
    """Combine HumanEval Python with Indic docstrings from mHumanEval parquets."""
    import pandas as pd

    humaneval_dir = EVALDIR / "humaneval"
    indic_dir = EVALDIR / "mhumaneval_indic"
    out = EVALDIR / "mhumaneval_expert"
    out.mkdir(parents=True, exist_ok=True)

    # Load original HumanEval
    he_path = humaneval_dir / "humaneval.jsonl"
    if not he_path.exists():
        print("  ERROR: HumanEval not downloaded yet")
        return 0

    he_rows = []
    with open(he_path) as f:
        for line in f:
            he_rows.append(json.loads(line))
    he_by_id = {}
    for r in he_rows:
        tid = r.get("task_id", "")
        num = tid.split("/")[-1] if "/" in tid else tid
        he_by_id[num] = r

    # Load Indic parquets and extract docstrings
    lang_map = {
        "hin_Deva": "hi",
        "ben_Beng": "bn",
        "tam_Taml": "ta",
        "tel_Telu": "te",
    }

    total = 0
    for indic_code, short_code in lang_map.items():
        # Find parquet file
        pq_candidates = list(indic_dir.rglob(f"*{indic_code}*.parquet"))
        if not pq_candidates:
            print(f"  WARNING: No parquet for {indic_code}")
            continue

        pq_path = pq_candidates[0]
        df = pd.read_parquet(pq_path)
        print(f"  {indic_code}: {len(df)} rows, cols={list(df.columns)}")

        rows = []
        for _, irow in df.iterrows():
            # Extract task_id from the mHumanEval row
            tid = str(irow.get("task_id", ""))
            num = tid.split("/")[-1] if "/" in tid else tid

            # Get original Python problem
            orig = he_by_id.get(num)
            if orig is None:
                continue

            # The Indic docstring is in the 'prompt' or 'declaration' column
            indic_prompt = str(irow.get("prompt", ""))
            if not indic_prompt.strip():
                indic_prompt = str(irow.get("declaration", ""))

            # Build combined sample: Python function with Indic docstring
            rows.append({
                "task_id": f"mHumanEval/{num}_{short_code}",
                "original_task_id": orig.get("task_id", ""),
                "lang": short_code,
                "indic_prompt": indic_prompt,
                "original_prompt": orig.get("prompt", ""),
                "canonical_solution": orig.get("canonical_solution", ""),
                "test": orig.get("test", ""),
                "entry_point": orig.get("entry_point", ""),
            })

        fp = out / f"{short_code}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  mHumanEval-Expert {short_code}: {len(rows)} samples -> {fp}")
        total += len(rows)

    print(f"  mHumanEval-Expert total: {total} samples")
    return total


def main():
    print("=" * 60)
    print("  Downloading benchmark datasets")
    print("=" * 60)

    print("\n[1/4] HumanEval (original Python)...")
    download_humaneval()

    print("\n[2/4] mHumanEval-Expert (combining Python + Indic)...")
    prepare_mhumaneval_expert()

    print("\n[3/4] IndicQA...")
    download_indicqa()

    print("\n[4/4] XHotpotQA...")
    download_xhotpotqa()

    print("\n" + "=" * 60)
    print("  All downloads complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
