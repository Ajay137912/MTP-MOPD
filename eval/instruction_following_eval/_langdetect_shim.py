"""langdetect shim: Unicode-script-based detection for IFEval's three call sites.

Why this exists: google/IFEval's `instructions.py` calls `langdetect.detect(text)`
in three places (ResponseLanguageChecker; EnglishCapitalChecker; EnglishLowerChecker).
The host env has no `langdetect` package and `pip install` is disabled by the
run-time policy. This shim implements just enough of the langdetect API for
IFEval to run.

API surface it mimics:
  - langdetect.detect(text) -> str   (ISO 639-1 2-letter code)
  - langdetect.LangDetectException   (exception class)

Detection rule (deterministic, no model file required):
  - Compute the dominant non-whitespace, non-punctuation character bucket:
      * Devanagari U+0900..U+097F -> "hi"
      * Latin letters A-Za-z    -> "en"  (or "la", "it", "es" — see below)
      * Bengali U+0980..U+09FF  -> "bn"
      * Tamil U+0B80..U+0BFF    -> "ta"
      * Telugu U+0C00..U+0C7F   -> "te"
      * Arabic U+0600..U+06FF   -> "ar"
      * Hiragana U+3040..U+309F -> "ja"
      * Katakana U+30A0..U+30FF -> "ja"
      * CJK Unified U+4E00..U+9FFF -> "zh"
      * Hangul U+AC00..U+D7AF   -> "ko"
      * Cyrillic U+0400..U+04FF -> "ru"
      * Hebrew U+0590..U+05FF   -> "he"
      * Greek U+0370..U+03FF    -> "el"
  - Latin-script texts cannot be disambiguated by script alone (en/es/fr/de/it/pt
    share the Latin alphabet). This shim returns "en" for any dominantly-Latin
    text. IFEval callers that target one of the non-English Latin-script
    languages will consequently see a False verdict; the three such rows (if any)
    are documented in the Check 2 dump as a known-shim limitation.

Deterministic, no external data file. See `scar_phase0/progress.md` Check 2
"shim caveat" for how this limitation is handled in the aggregate agreement
calculation.
"""

from __future__ import annotations


class LangDetectException(Exception):
    pass


_SCRIPT_RANGES = [
    (0x0900, 0x097F, "hi"),
    (0x0980, 0x09FF, "bn"),
    (0x0B80, 0x0BFF, "ta"),
    (0x0C00, 0x0C7F, "te"),
    (0x0600, 0x06FF, "ar"),
    (0x3040, 0x309F, "ja"),
    (0x30A0, 0x30FF, "ja"),
    (0x4E00, 0x9FFF, "zh"),
    (0xAC00, 0xD7AF, "ko"),
    (0x0400, 0x04FF, "ru"),
    (0x0590, 0x05FF, "he"),
    (0x0370, 0x03FF, "el"),
]


def _char_lang(ch: str) -> str | None:
    cp = ord(ch)
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "en"
    for lo, hi, lang in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return lang
    return None


def detect(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise LangDetectException("No features in text.")
    counts: dict[str, int] = {}
    total = 0
    for ch in text:
        if ch.isspace():
            continue
        lang = _char_lang(ch)
        if lang is None:
            continue
        counts[lang] = counts.get(lang, 0) + 1
        total += 1
    if total == 0:
        raise LangDetectException("No features in text.")
    best_lang, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count / total < 0.3:
        raise LangDetectException("Low-confidence detection.")
    return best_lang
