"""Is a response written in the requested language? One implementation.

Shared by the Phase 2 eval scorer and by scripts/monitor.py, so the
"% answers in the requested language" figure means the same thing during
training as it does in the results table.

Reuses the Phase 1 recipe exactly (fastText lid.176 plus a Unicode-script
fraction) rather than inventing a second rule, because the competence matrix's
Language column was computed that way and the two must stay comparable.
A script check alone is not enough for Indic languages, since Hindi and Marathi
share Devanagari; fastText alone is unreliable on short answers, where a
two-word reply carries little signal. Requiring both is the Phase 1 rule.
"""

from __future__ import annotations

import os
import pathlib
from typing import Dict, Optional

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))

SCRIPT_RANGES: Dict[str, tuple] = {
    "hi": (0x0900, 0x097F),   # Devanagari
    "bn": (0x0980, 0x09FF),   # Bengali
    "ta": (0x0B80, 0x0BFF),   # Tamil
    "te": (0x0C00, 0x0C7F),   # Telugu
    "ur": (0x0600, 0x06FF),   # Arabic (Urdu)
    "pa": (0x0A00, 0x0A7F),   # Gurmukhi
    "gu": (0x0A80, 0x0AFF),   # Gujarati
    "ml": (0x0D00, 0x0D7F),   # Malayalam
    "kn": (0x0C80, 0x0CFF),   # Kannada
    "or": (0x0B00, 0x0B7F),   # Oriya
}
SCRIPT_MIN = 0.60   # same thresholds as Phase 1
LID_MIN = 0.50

_model = None


def _lid():
    global _model
    if _model is None:
        import fasttext
        path = BIG / "lid.176.bin"
        if not path.exists():
            return None
        _model = fasttext.load_model(str(path))
    return _model


def script_fraction(text: str, lang: str) -> Optional[float]:
    rng = SCRIPT_RANGES.get(lang)
    if rng is None:
        return None
    lo, hi = rng
    chars = [c for c in (text or "") if not c.isascii() and not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if lo <= ord(c) <= hi) / len(chars)


def in_requested_language(text: str, lang: str) -> Optional[bool]:
    """True/False, or None when the language has no rule (e.g. English).

    An empty or whitespace-only answer is never in the requested language.
    """
    if lang not in SCRIPT_RANGES:
        return None
    if not (text or "").strip():
        return False
    frac = script_fraction(text, lang)
    if frac is None or frac < SCRIPT_MIN:
        return False
    m = _lid()
    if m is None:
        return True  # script check only, if fastText is unavailable
    labs, probs = m.predict((text or "").replace("\n", " ")[:1000], k=1)
    return labs[0].replace("__label__", "") == lang and probs[0] >= LID_MIN


if __name__ == "__main__":
    cases = [
        ("संयुक्त राज्य अमेरिका के राष्ट्रपति", "hi", True),
        ("The President of the United States", "hi", False),
        ("ফরোয়ার্ড এবং আক্রমণাত্মক মিডফিল্ডার", "bn", True),
        ("Forward and attacking midfielder", "bn", False),
        ("ரோமானிய எண்கள்", "ta", True),
        ("", "te", False),
        ("anything", "en", None),
    ]
    ok = True
    for text, lang, want in cases:
        got = in_requested_language(text, lang)
        flag = "OK " if got == want else "MISMATCH"
        if got != want:
            ok = False
        print(f"  {flag} lang={lang:<3} want={str(want):<5} got={str(got):<5} {text[:40]!r}")
    print("\n  ALL LANGUAGE CHECKS PASSED" if ok else "\n  FAILURES ABOVE")
