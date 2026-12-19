"""
CHECK 1 — Tokenizer match across {student, π0, T_math, T_hindi, T_format}.

PASS iff for every one of the 20 test strings, the encoded token-id sequence
is byte-for-byte identical across all 5 models.

Dumps per-model per-string id lists into reports/check1/ and prints raw
discrepancies when they occur. Does NOT print a PASS/FAIL verdict — the
verdict is recomputed by hand in progress.md from the dumped values.
"""
from __future__ import annotations
import json, pathlib, sys
from transformers import AutoTokenizer

PROJ = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
OUT = PROJ / "scar_phase0" / "reports" / "check1"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "student":  PROJ / "baseline3" / "models" / "student_init",
    "pi0":      PROJ / "baseline3" / "models" / "student_init",  # same model (frozen init)
    "T_math":   PROJ / "models" / "teachers" / "T_math",
    "T_hindi":  PROJ / "models" / "teachers" / "T_language",
    "T_format": PROJ / "models" / "teachers" / "T_IF",
}

STRINGS = [
    # 5 English
    "The quick brown fox jumps over the lazy dog.",
    "Attention is all you need.",
    "Softmax over the vocabulary.",
    "Cross-entropy loss with label smoothing.",
    "Policy gradient methods for reinforcement learning.",
    # 5 Hindi / Devanagari
    "भारत की राजधानी नई दिल्ली है।",
    "हमें गणित के प्रश्न हल करने हैं।",
    "वर्गमूल और घनमूल अलग होते हैं।",
    "निम्नलिखित वाक्य का सारांश दीजिए।",
    "आप आज कैसे हैं?",
    # 5 numeric
    "3.14159",
    "2+3=5",
    "x^2 + 1",
    "10 * 20 = 200",
    "1,234,567.89",
    # 5 bullet/format
    "• item",
    "1. first",
    "- a",
    "<|im_start|>",
    "###",
]

def load_tok(path: pathlib.Path):
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)

def main():
    print("Loading 5 tokenizers...", flush=True)
    toks = {}
    for name, path in MODELS.items():
        print(f"  {name:8s} <- {path}", flush=True)
        toks[name] = load_tok(path)

    # Record vocab-level metadata first so we can see divergence structurally
    meta = {}
    for name, tok in toks.items():
        meta[name] = {
            "vocab_size":       tok.vocab_size,
            "len_tokenizer":    len(tok),
            "added_tokens":     list(tok.get_added_vocab().keys()),
            "pad_token":        tok.pad_token,
            "bos_token":        tok.bos_token,
            "eos_token":        tok.eos_token,
            "unk_token":        tok.unk_token,
            "pad_id":           tok.pad_token_id,
            "eos_id":           tok.eos_token_id,
            "bos_id":           tok.bos_token_id,
            "name_or_path":     tok.name_or_path,
        }
    (OUT / "tokenizer_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("\n--- Tokenizer metadata ---", flush=True)
    for name, m in meta.items():
        print(f"  {name:8s} vocab_size={m['vocab_size']:7d}  len={m['len_tokenizer']:7d}  "
              f"eos_id={m['eos_id']}  added={len(m['added_tokens'])}", flush=True)

    # Encode every string with every tokenizer
    results = []  # list of dicts, one per string
    all_match = True
    discrepancies = []

    for i, s in enumerate(STRINGS):
        row = {"idx": i, "string": s, "ids_per_model": {}}
        ids_lists = {}
        for name, tok in toks.items():
            ids = tok.encode(s, add_special_tokens=False)
            row["ids_per_model"][name] = ids
            ids_lists[name] = ids
        results.append(row)

        # Compare: do all 5 match?
        ref = ids_lists["student"]
        for name, ids in ids_lists.items():
            if ids != ref:
                all_match = False
                discrepancies.append({
                    "string_idx": i, "string": s, "model": name,
                    "student_ids": ref, "model_ids": ids,
                })

    (OUT / "ids_per_string.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (OUT / "discrepancies.json").write_text(json.dumps(discrepancies, indent=2, ensure_ascii=False))

    # Raw-dump summary (no PASS/FAIL text — the human recomputes)
    print("\n--- Raw per-string id lists (first 15 ids of each) ---", flush=True)
    for row in results:
        print(f"\nstring[{row['idx']:2d}] = {row['string']!r}", flush=True)
        for name in MODELS:
            ids = row["ids_per_model"][name]
            tail = "..." if len(ids) > 15 else ""
            print(f"  {name:8s}: len={len(ids):3d}  ids[:15]={ids[:15]}{tail}", flush=True)

    print(f"\n--- Discrepancy count: {len(discrepancies)} across {len(STRINGS)} strings ---", flush=True)
    if discrepancies:
        print("First 5 discrepancies:", flush=True)
        for d in discrepancies[:5]:
            print(f"  string[{d['string_idx']}] model={d['model']}", flush=True)
            print(f"    student: {d['student_ids']}", flush=True)
            print(f"    {d['model']:8s}: {d['model_ids']}", flush=True)
    print(f"\nFiles written to {OUT}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
