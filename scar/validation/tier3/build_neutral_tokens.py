"""Build the neutral-token set N for eq. 8 (language_carry).

Method: regex-on-decoded-string at build time (Ambiguity 2 sign-off 2026-12-14).
Loads the student tokenizer (Qwen2.5-7B -- same across all 5 models per Check 1),
decodes every id, classifies by regex, dumps the final set to
`scar_phase0/reports/scar_impl/neutral_tokens.json` for user eyeball review.

Paper (eq. 8 context quoted from scar_phase0/paper_equations.md sec 1.3):
  "the language decision is, however, re-taken after every language-neutral
   token (digits, mathematical symbols, LaTeX, punctuation, bullet markers,
   line breaks)"

Categories implemented (non-overlapping; first-match wins so the dump stays
clean):
  - whitespace     : pure whitespace (space, tab, newline). Includes line breaks.
  - digits         : pure digit runs (with optional surrounding whitespace).
  - math_symbols   : +, -, *, /, =, <, >, ≤, ≥, ≠, ±, ×, ÷, %, ^, etc.
  - latex          : contains \ { } $ anywhere (LaTeX markers).
  - punctuation    : ASCII + unicode punctuation.
  - bullet_markers : -, *, •, ·, –, —, ‣, ▪, ▫, ◦.

Each token id goes into at most one bucket; the union is N.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from collections import defaultdict

PROJ = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
STUDENT = PROJ / "baseline3" / "models" / "student_init"
OUT = PROJ / "scar_phase0" / "reports" / "scar_impl" / "neutral_tokens.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

WHITESPACE_RE = re.compile(r"^\s+$")   # one or more whitespace chars only
DIGITS_RE     = re.compile(r"^\s*\d+\s*$")
MATH_SYMBOL_RE = re.compile(r"^\s*[+\-*/=<>≤≥≠±×÷⋅%^&|]+\s*$")
LATEX_RE      = re.compile(r"[\\{}$]")
PUNCT_RE      = re.compile(
    r"^\s*["
    r".,!?;:'\"‘’“”…"
    r"()\[\]«»"      # brackets, guillemets
    r"、。！？，"  # CJK punctuation
    r"।॥"                     # Devanagari danda / double danda
    r"]+\s*$"
)
BULLET_RE     = re.compile(r"^\s*[\-\*•·–—‣▪▫◦]+\s*$")


def classify(decoded: str) -> str | None:
    """Return category name or None if token is language-informative (words, subwords)."""
    if WHITESPACE_RE.match(decoded):
        return "whitespace"
    if DIGITS_RE.match(decoded):
        return "digits"
    if MATH_SYMBOL_RE.match(decoded):
        return "math_symbols"
    if LATEX_RE.search(decoded):
        return "latex"
    if PUNCT_RE.match(decoded):
        return "punctuation"
    if BULLET_RE.match(decoded):
        return "bullet_markers"
    return None


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(STUDENT), trust_remote_code=True)
    V = len(tok)
    by_cat: dict[str, list[int]] = defaultdict(list)
    for v in range(V):
        s = tok.decode([v])
        cat = classify(s)
        if cat is not None:
            by_cat[cat].append(v)

    # also compute a line_breaks sub-set (subset of whitespace) for sanity.
    line_break_ids = []
    for v in by_cat.get("whitespace", []):
        s = tok.decode([v])
        if "\n" in s or "\r" in s:
            line_break_ids.append(v)

    all_ids = sorted({v for ids in by_cat.values() for v in ids})

    # sample a handful of decoded forms per category so the dump is eyeball-able
    samples = {}
    for cat, ids in by_cat.items():
        samples[cat] = [
            {"id": v, "decoded": repr(tok.decode([v]))} for v in ids[:8]
        ]

    dump = {
        "method": "regex-on-decoded-string at build-time (Ambiguity 2 sign-off 2026-12-14)",
        "tokenizer_path": str(STUDENT),
        "vocab_size": V,
        "neutral_set_size": len(all_ids),
        "per_category_counts": {k: len(v) for k, v in by_cat.items()},
        "line_breaks_subset_count": len(line_break_ids),
        "line_breaks_ids_sample": line_break_ids[:8],
        "samples_per_category": samples,
        "all_neutral_ids": all_ids,
    }
    with open(OUT, "w") as f:
        json.dump(dump, f, indent=2, ensure_ascii=False)
    print(f"wrote {OUT}")
    print(f"vocab_size = {V}, |N| = {len(all_ids)}")
    for k, v in dump["per_category_counts"].items():
        print(f"  {k:16s} {v}")


if __name__ == "__main__":
    main()
