"""Download XHotpotQA dataset, trying multiple sources and splits."""
import json
import os
import pathlib
import sys

EVALDIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "student_eval"


def main():
    from datasets import load_dataset, get_dataset_split_names
    from huggingface_hub import list_datasets

    out = EVALDIR / "xhotpotqa"
    out.mkdir(parents=True, exist_ok=True)

    # Search for XHotpotQA datasets
    candidates = []
    for query in ["XhotpotQA", "xhotpotqa"]:
        try:
            results = list(list_datasets(search=query, limit=10))
            for r in results:
                if r.id not in candidates:
                    candidates.append(r.id)
                    print(f"  Found: {r.id}")
        except Exception:
            pass

    # Add HotpotQA original as fallback
    candidates.append("hotpotqa/hotpot_qa")

    for cand in candidates:
        try:
            # Get available splits
            try:
                splits = get_dataset_split_names(cand, trust_remote_code=True)
                print(f"  {cand}: available splits = {splits}")
            except Exception:
                splits = ["test", "validation", "train", "audit"]

            # Try splits in preference order
            for split in ["test", "validation", "audit", "train"]:
                if split not in splits:
                    continue
                try:
                    print(f"  Loading {cand} split={split}...")
                    if cand == "hotpotqa/hotpot_qa":
                        ds = load_dataset(cand, "distractor", split=split, trust_remote_code=True)
                    else:
                        ds = load_dataset(cand, split=split, trust_remote_code=True)

                    rows = []
                    for r in ds:
                        rows.append(dict(r))

                    if not rows:
                        continue

                    print(f"    Got {len(rows)} rows, columns: {list(rows[0].keys())[:10]}")

                    fp = out / "raw.jsonl"
                    with open(fp, "w", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                    print(f"  XHotpotQA: {len(rows)} samples from {cand}/{split} -> {fp}")
                    return len(rows)
                except Exception as e:
                    print(f"    split={split} failed: {e}")

        except Exception as e:
            print(f"  {cand} failed: {e}")

    # Ultimate fallback: use HotpotQA validation set
    print("  All XHotpotQA sources failed. Using HotpotQA validation as fallback.")
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation",
                          trust_remote_code=True)
        rows = [dict(r) for r in ds]
        fp = out / "raw.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"  HotpotQA fallback: {len(rows)} samples -> {fp}")
        return len(rows)
    except Exception as e:
        print(f"  HotpotQA fallback also failed: {e}")
        return 0


if __name__ == "__main__":
    n = main()
    print(f"\nTotal XHotpotQA samples: {n}")
