"""Normalize non-ASCII decimal digits to ASCII 0-9.

IndicTrans2's IndicProcessor emits numerals in the target script, so a
translated Hindi prompt can carry Devanagari digits (१९३१) where the English
source had 1931. Three things break if that is left alone:

  * a math answer is no longer numerically comparable,
  * the number post-check sees "1931" missing and wrongly drops a good prompt,
  * the eval answer checker scores a correct student answer as wrong.

So the same normalization is applied to translated prompts, to the post-check,
and to student outputs at scoring time.

Implemented over the Unicode decimal-digit property rather than per-script
tables, so Devanagari, Bengali, Tamil, Telugu, Gujarati, Gurmukhi,
Arabic-Indic and anything else are all covered by one rule.
"""

from __future__ import annotations

import re
import unicodedata

_DIGIT_RE = re.compile(r"\d", re.UNICODE)


def normalize_digits(text: str) -> str:
    """Map every non-ASCII decimal digit in `text` to its ASCII equivalent."""
    if not text:
        return text
    out = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
            continue
        if unicodedata.category(ch) == "Nd":
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


NUMBER_RE = re.compile(r"\d+")


def numbers_in(text: str) -> list[str]:
    """ASCII-normalized runs of digits, sorted.

    Deliberately matches bare \d+ and does NOT try to understand separators.
    An earlier version consumed [.,] inside a number so that 1,000 == 1000, but
    translators re-punctuate freely: "March 17, 1962" came back as "17,1962",
    which that version read as the single number 171962 and reported as a
    corrupted prompt. Treating every digit run separately is punctuation
    invariant, which is what a translation check needs.
    """
    return sorted(m.group(0) for m in NUMBER_RE.finditer(normalize_digits(text or "")))


def digit_stream(text: str) -> str:
    """Every digit, in order, with everything else removed.

    Invariant to spacing and grouping, so "56551" and "56 551" match. Used as
    the fallback check: translators sometimes regroup or reorder numerals, and
    a reorder is not corruption, whereas a lost or invented digit is.
    """
    return "".join(NUMBER_RE.findall(normalize_digits(text or "")))


def digit_multiset(text: str) -> list[str]:
    """Sorted individual digits - invariant to grouping AND to reordering."""
    return sorted(digit_stream(text))


if __name__ == "__main__":
    cases = [
        ("Devanagari", "सन् १९३१ में १०० घन फुट"),
        ("Bengali", "১৯৩১ সালে ১০০ ঘনফুট"),
        ("Tamil", "௧௯௩௧ ஆம் ஆண்டில் ௧௦௦"),
        ("Telugu", "౧౯౩౧ లో ౧౦౦"),
        ("mixed/ASCII", "In 1931 it was 100 cuft"),
        ("LaTeX untouched", r"$f(x) = e^{-x} - e^{x^2} + a$ at $x=1$"),
    ]
    for name, s in cases:
        print(f"  {name:<18} {s}\n  {'':<18} -> {normalize_digits(s)}")
        print(f"  {'':<18}    numbers: {numbers_in(s)}")
    assert numbers_in("सन् १९३१ में १०० घन फुट") == numbers_in("In 1931 it was 100 cuft")
    assert normalize_digits(r"$x=1$") == r"$x=1$"
    print("\n  ALL DIGIT-NORMALIZATION TESTS PASSED "
          "(Indic numerals == ASCII; LaTeX unchanged)")
