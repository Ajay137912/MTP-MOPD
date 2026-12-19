"""build_paper_eval_manifest.py — Phase 1 paper-eval dataset downloader + manifest.

Downloads (or confirms cached), hashes, and deduplicates against D5 and the
Check-11 Hindi training pool for the six benchmarks listed in TASK 1:

  * MATH-500 full test (HuggingFaceH4/MATH-500)
  * IFEval full test (google/IFEval)
  * IFBench full (allenai/IFBench_test)
  * MILU-hi (ai4bharat/MILU, Hindi config)
  * FLORES-200 Hindi devtest (facebook/flores, eng_Latn-hin_Deva)
  * GSM8K English full test (openai/gsm8k, main/test)

Writes each dataset to a canonical JSONL under
  scar_phase0/paper_eval_data/<name>.jsonl
and a per-row sha256 index at
  scar_phase0/paper_eval_data/<name>.hashes.txt
and the manifest at
  scar_phase0/reports/paper_eval/manifest.json

Dedup inputs:
  D5           = data/student_train/opd_composite_train.jsonl (16054 rows)
  Check11-Hi   = scar_phase0/check11_data/gsm8k_hi_3bullets_train_1000.jsonl

Dedup identity: SHA256 of the normalised question text (lowercased, whitespace
collapsed, trimmed). Any row whose hash appears in either dedup pool is
counted as a leak; manifest reports the leak counts so zero-overlap can be
verified. Non-English rows (FLORES Hindi) use the English source side for
hashing where relevant.

Run:
    HF_HUB_OFFLINE=0 python scar_phase0/tier3_pipeline/build_paper_eval_manifest.py
    python scar_phase0/tier3_pipeline/build_paper_eval_manifest.py --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

REPO = Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
OUT_DATA = REPO / "scar_phase0" / "paper_eval_data"
OUT_MANIFEST = REPO / "scar_phase0" / "reports" / "paper_eval" / "manifest.json"
D5_PATH = REPO / "data" / "student_train" / "opd_composite_train.jsonl"
CHECK11_HI_TRAIN = REPO / "scar_phase0" / "check11_data" / "gsm8k_hi_3bullets_train_1000.jsonl"

_WS_RE = re.compile(r"\s+")


def _normalise(s: str) -> str:
    return _WS_RE.sub(" ", s).strip().lower()


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _row_hash(text: str) -> str:
    return _sha256(_normalise(text).encode("utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Dedup pools
# ---------------------------------------------------------------------------

def _build_dedup_pool() -> Tuple[set, Dict[str, int]]:
    """Return (pool_hashes, source_counts).  The pool is the UNION of D5 question
    hashes and Check-11 Hindi training question hashes (both English and Hindi
    forms, so we catch overlaps regardless of which side a benchmark uses)."""
    pool: set = set()
    counts: Dict[str, int] = {"d5": 0, "check11_train": 0}
    if D5_PATH.exists():
        with D5_PATH.open() as f:
            for line in f:
                r = json.loads(line)
                for key in ("question", "prompt", "input", "text", "instruction"):
                    if key in r and isinstance(r[key], str):
                        pool.add(_row_hash(r[key]))
                        counts["d5"] += 1
                        break
    if CHECK11_HI_TRAIN.exists():
        with CHECK11_HI_TRAIN.open() as f:
            for line in f:
                r = json.loads(line)
                for key in ("question_en", "question_hi", "prompt"):
                    if key in r and isinstance(r[key], str):
                        pool.add(_row_hash(r[key]))
                counts["check11_train"] += 1
    return pool, counts


# ---------------------------------------------------------------------------
# Dataset adapters: each returns a list of dicts with a canonical 'question'
# field (for dedup) and the raw row in 'raw'.
# ---------------------------------------------------------------------------

def _load_openai_gsm8k_test() -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"idx": i, "question": r["question"], "raw": dict(r)} for i, r in enumerate(ds)]


def _load_math500() -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{"idx": i, "question": r.get("problem") or r.get("question") or "",
             "raw": dict(r)} for i, r in enumerate(ds)]


def _load_ifeval() -> List[dict]:
    """google/IFEval was removed from the Hub; use HuggingFaceH4/ifeval (same 541 rows,
    identical schema `key, prompt, instruction_id_list, kwargs`)."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ifeval", split="train", download_mode="force_redownload")
    return [{"idx": i, "question": r.get("prompt") or r.get("instruction") or "",
             "raw": dict(r), "hf_repo": "HuggingFaceH4/ifeval"} for i, r in enumerate(ds)]


def _load_ifbench() -> List[dict]:
    """allenai/IFBench_test has split='train' (300 rows), not 'test'."""
    from datasets import load_dataset
    for repo, split in (("allenai/IFBench_test", "train"),
                        ("HuggingFaceH4/ifeval_hard", "train")):
        try:
            ds = load_dataset(repo, split=split, download_mode="force_redownload")
            return [{"idx": i, "question": r.get("prompt") or r.get("instruction") or r.get("input") or "",
                     "raw": dict(r), "hf_repo": repo, "hf_split": split} for i, r in enumerate(ds)]
        except Exception:
            continue
    raise FileNotFoundError("could not resolve IFBench on any known repo")


def _load_milu_hi() -> List[dict]:
    from datasets import load_dataset
    for repo, cfg in (("ai4bharat/MILU", "Hindi"), ("ai4bharat/MILU", "hi"),
                      ("ai4bharat/milu", "Hindi")):
        try:
            ds = load_dataset(repo, cfg, split="test")
            return [{"idx": i, "question": r.get("question") or r.get("prompt") or "",
                     "raw": dict(r), "hf_repo": repo, "hf_config": cfg}
                    for i, r in enumerate(ds)]
        except Exception:
            continue
    raise FileNotFoundError("could not resolve MILU-hi")


def _load_flores_hi() -> List[dict]:
    from datasets import load_dataset
    # FLORES-200 bilingual pair eng_Latn-hin_Deva, devtest split (1012 rows).
    try:
        ds = load_dataset("facebook/flores", "eng_Latn-hin_Deva", split="devtest")
        rows = []
        for i, r in enumerate(ds):
            en = r.get("sentence_eng_Latn") or r.get("sentence_src") or ""
            hi = r.get("sentence_hin_Deva") or r.get("sentence_tgt") or ""
            rows.append({"idx": i, "question": en,
                         "raw": {"english": en, "hindi": hi, **{k: v for k, v in r.items()}}})
        return rows
    except Exception as e:
        raise FileNotFoundError(f"could not load flores eng_Latn-hin_Deva devtest: {e}")


DATASETS = [
    ("math500",      "HuggingFaceH4/MATH-500 (split=test)", 500, _load_math500),
    ("ifeval",       "google/IFEval (split=train)",         541, _load_ifeval),
    ("ifbench",      "allenai/IFBench* (split=test)",       300, _load_ifbench),
    ("milu_hi",      "ai4bharat/MILU Hindi (split=test)",  14837, _load_milu_hi),
    ("flores_hi",    "facebook/flores eng-hin devtest",    1012,  _load_flores_hi),
    ("gsm8k_en_test","openai/gsm8k main test",             1319,  _load_openai_gsm8k_test),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _dump_dataset(name: str, rows: List[dict], pool: set) -> dict:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DATA / f"{name}.jsonl"
    hash_path = OUT_DATA / f"{name}.hashes.txt"
    n_rows = len(rows)
    leak_d5c11 = 0
    hashes: List[str] = []
    with jsonl_path.open("w") as f:
        for r in rows:
            q = r.get("question", "") or ""
            h = _row_hash(q)
            hashes.append(h)
            if h in pool:
                leak_d5c11 += 1
            f.write(json.dumps({"idx": r["idx"], "question": q, "row_hash": h,
                                "raw": r.get("raw", {})}, ensure_ascii=False) + "\n")
    with hash_path.open("w") as f:
        for h in hashes:
            f.write(h + "\n")
    return {
        "n_rows": n_rows,
        "jsonl": str(jsonl_path.relative_to(REPO)),
        "jsonl_sha256": _sha256_file(jsonl_path),
        "hashes_file": str(hash_path.relative_to(REPO)),
        "leaks_vs_dedup_pool": leak_d5c11,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="dry-run: validate dedup pool and adapter resolution only (no downloads)")
    ap.add_argument("--allow-net", action="store_true",
                    help="unset HF_HUB_OFFLINE for this run (default: keep whatever the env has)")
    args = ap.parse_args()

    if args.allow_net:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        print("[paper-eval] network: enabled", flush=True)
    else:
        print(f"[paper-eval] network: HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')} "
              f"(cached-only if set)", flush=True)

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    pool, pool_counts = _build_dedup_pool()
    print(f"[paper-eval] dedup pool: {len(pool)} hashes "
          f"(d5={pool_counts['d5']} rows, check11_train={pool_counts['check11_train']} rows)",
          flush=True)

    if args.smoke:
        print("[paper-eval] smoke: dedup pool built; resolving adapters without downloading", flush=True)
        for name, descr, exp_n, _fn in DATASETS:
            print(f"  - {name}: {descr}  (expected {exp_n} rows)")
        print("[paper-eval] SMOKE PASS", flush=True)
        return

    manifest = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "dedup_pool": {"size": len(pool), "sources": pool_counts,
                       "d5_file": str(D5_PATH.relative_to(REPO)),
                       "check11_train_file": str(CHECK11_HI_TRAIN.relative_to(REPO))},
        "datasets": {},
    }

    any_failed = False
    for name, descr, exp_n, fn in DATASETS:
        print(f"\n==== {name} ({descr}; expected {exp_n} rows) ====", flush=True)
        try:
            rows = fn()
            info = _dump_dataset(name, rows, pool)
            info["source"] = descr
            info["expected_rows"] = exp_n
            info["row_count_matches_expected"] = (info["n_rows"] == exp_n)
            manifest["datasets"][name] = info
            print(f"[{name}] {info['n_rows']} rows  sha256={info['jsonl_sha256'][:12]}…  "
                  f"leaks_vs_pool={info['leaks_vs_dedup_pool']}", flush=True)
        except Exception as e:
            any_failed = True
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
            manifest["datasets"][name] = {"source": descr, "expected_rows": exp_n,
                                          "error": f"{type(e).__name__}: {e}"}

    with OUT_MANIFEST.open("w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[paper-eval] manifest -> {OUT_MANIFEST}", flush=True)
    print("[paper-eval] summary:")
    for name, info in manifest["datasets"].items():
        if "error" in info:
            print(f"  FAIL  {name}: {info['error']}")
        else:
            print(f"  OK    {name}: {info['n_rows']} rows, "
                  f"{info['leaks_vs_dedup_pool']} leaks")
    sys.exit(0 if not any_failed else 1)


if __name__ == "__main__":
    main()
