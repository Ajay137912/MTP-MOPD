"""Regression tests for rival_swaps — the "\\sqrt{2}" distinctness invariant
asked for by the user 2026-12-14.

Runnable standalone: `python scar_phase0/tier3_pipeline/test_rival_swaps_regression.py`.
"""
from __future__ import annotations

import pathlib
import sys

PROJ = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
sys.path.insert(0, str(PROJ / "scripts"))
from opd_train_scar import rival_swaps, RegistryGapError


def assert_distinct(rivals, msg):
    assert rivals[0] != rivals[1], f"{msg}: got identical rivals {rivals!r}"


def test_sqrt2_pure():
    """Pure \\sqrt{2} prompt (no narrative integer) must still produce two
    distinct rivals via the brace-bound-digit fallback."""
    x = "Compute $\\sqrt{2}$ for all x."
    riv = rival_swaps(x, R_x=["math"], slot_info={"math": {}})
    print(f"test_sqrt2_pure: {riv['math']}")
    assert_distinct(riv["math"], "pure \\sqrt{2}")


def test_sqrt2_with_narrative():
    """\\sqrt{2} with a narrative integer like '+ 7' must produce distinct
    rivals via (r_math_1 = narrative perturb, r_math_2 = symbolic swap)."""
    x = "In the equation $\\sqrt{2} + 7 = y$, what is y?"
    riv = rival_swaps(x, R_x=["math"], slot_info={"math": {}})
    print(f"test_sqrt2_with_narrative: {riv['math']}")
    assert_distinct(riv["math"], "\\sqrt{2} + narrative integer")


def test_hindi_two_rivals():
    x = "Please write in Hindi."
    riv = rival_swaps(x, R_x=["hindi"], slot_info={"hindi": {}})
    print(f"test_hindi_two_rivals: {riv['hindi']}")
    assert_distinct(riv["hindi"], "Hindi")
    assert "English" in riv["hindi"][0]
    assert "Tamil" in riv["hindi"][1]


def test_unknown_format_family_raises():
    try:
        rival_swaps("x", R_x=["format"], slot_info={"format": {"family": "fake:family"}})
    except RegistryGapError:
        print("test_unknown_format_family_raises: PASS")
        return
    raise AssertionError("expected RegistryGapError on unknown format family")


def test_letter_frequency_deterministic():
    kw = {"format": {"family": "keywords:letter_frequency",
                     "kwargs": {"letter": "s"},
                     "constraint_text": "letter 's'",
                     "prompt_id": "regression_demo_001"}}
    a = rival_swaps("Use letter 's'.", R_x=["format"], slot_info=kw)
    b = rival_swaps("Use letter 's'.", R_x=["format"], slot_info=kw)
    print(f"test_letter_frequency_deterministic: {a['format']}")
    assert a["format"] == b["format"], f"nondeterministic: {a['format']} vs {b['format']}"


if __name__ == "__main__":
    for fn in [
        test_sqrt2_pure,
        test_sqrt2_with_narrative,
        test_hindi_two_rivals,
        test_unknown_format_family_raises,
        test_letter_frequency_deterministic,
    ]:
        fn()
    print("\nALL RIVAL_SWAPS REGRESSION TESTS PASS")
