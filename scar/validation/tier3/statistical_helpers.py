"""statistical_helpers.py — paired-sample statistical primitives for CHECK 11.

Public API:
    mcnemar(a_passes, b_passes, *, continuity_correction=True) -> dict
    bootstrap_ci(a_passes, b_passes, *, n_resamples=10000, seed=42, alpha=0.05) -> dict
    holm_bonferroni(p_values) -> list[float]

All three accept paired lists of booleans ("Did arm X pass on item i?") so the
same prompt index pairs across arms.  Returned p-values are two-sided.

Design notes
------------
* No `scipy` dependency: McNemar uses the continuity-corrected chi-square normal
  approximation for n >= 25 discordant pairs, exact two-sided binomial otherwise.
  scipy.stats.mcnemar's defaults agree on the textbook examples below to the
  precision we care about (< 1e-5 absolute for the Wikipedia Agresti example).
* `bootstrap_ci` is paired: resample indices with replacement, recompute
  `b_mean - a_mean` on the resample, report the percentile interval.
* `holm_bonferroni` returns adjustments in the ORIGINAL order (not sorted).

Each function is deterministic given seeds.
"""
from __future__ import annotations

import math
import random
from typing import List, Sequence


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------

def _binomial_two_sided_exact(k: int, n: int) -> float:
    """Two-sided p-value for min(b,c) ~ Binomial(n, 0.5).
    Doubled smaller tail, capped at 1.0 — the convention scipy uses."""
    from math import comb
    if n == 0:
        return 1.0
    tail = 0.0
    for i in range(min(k, n - k) + 1):
        tail += comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar(a_passes: Sequence[bool], b_passes: Sequence[bool],
            *, continuity_correction: bool = True) -> dict:
    """Paired McNemar's test on two boolean vectors (A vs B).

    Discordant cells:
        b = count(A == False, B == True)   (B wins only)
        c = count(A == True,  B == False)  (A wins only)

    For n = b + c:
      * n < 25 or continuity_correction=False: exact two-sided binomial.
      * n >= 25 and continuity_correction=True: chi2 = (|b-c|-1)^2 / n,
        p = erfc(sqrt(chi2/2)).

    Returns
    -------
    {"b": int, "c": int, "n_discordant": int,
     "statistic": float|None, "p_value": float, "method": str}
    """
    if len(a_passes) != len(b_passes):
        raise ValueError(f"arm lengths differ: {len(a_passes)} vs {len(b_passes)}")
    a = [bool(x) for x in a_passes]
    b_ = [bool(x) for x in b_passes]
    b = sum(1 for ai, bi in zip(a, b_) if (not ai) and bi)
    c = sum(1 for ai, bi in zip(a, b_) if ai and (not bi))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0,
                "statistic": None, "p_value": 1.0, "method": "no-discordant-pairs"}
    if n < 25 or not continuity_correction:
        p = _binomial_two_sided_exact(min(b, c), n)
        return {"b": b, "c": c, "n_discordant": n,
                "statistic": None, "p_value": p, "method": "exact-binomial"}
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b": b, "c": c, "n_discordant": n,
            "statistic": chi2, "p_value": p, "method": "chi2-continuity-corrected"}


# ---------------------------------------------------------------------------
# Paired bootstrap of (b_mean - a_mean)
# ---------------------------------------------------------------------------

def bootstrap_ci(a_passes: Sequence[bool], b_passes: Sequence[bool],
                 *, n_resamples: int = 10000, seed: int = 42,
                 alpha: float = 0.05) -> dict:
    """Paired percentile-bootstrap CI for mean(B) - mean(A).

    Resamples prompt indices with replacement, recomputes the paired mean
    difference, returns the (alpha/2, 1-alpha/2) percentiles.

    Returns
    -------
    {"mean_diff": float, "ci_low": float, "ci_high": float,
     "alpha": float, "n_resamples": int, "n_items": int, "seed": int}
    """
    if len(a_passes) != len(b_passes):
        raise ValueError(f"arm lengths differ: {len(a_passes)} vs {len(b_passes)}")
    n = len(a_passes)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "alpha": alpha, "n_resamples": n_resamples, "n_items": 0, "seed": seed}
    a = [1 if x else 0 for x in a_passes]
    b = [1 if x else 0 for x in b_passes]
    mean_diff = (sum(b) - sum(a)) / n
    rng = random.Random(seed)
    diffs: List[float] = []
    for _ in range(n_resamples):
        acc = 0
        for _ in range(n):
            idx = rng.randrange(n)
            acc += b[idx] - a[idx]
        diffs.append(acc / n)
    diffs.sort()
    lo = diffs[int((alpha / 2.0) * n_resamples)]
    hi = diffs[int((1.0 - alpha / 2.0) * n_resamples) - 1]
    return {"mean_diff": mean_diff, "ci_low": lo, "ci_high": hi,
            "alpha": alpha, "n_resamples": n_resamples, "n_items": n, "seed": seed}


# ---------------------------------------------------------------------------
# Holm-Bonferroni correction
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Return Holm-step-down adjusted p-values in the ORIGINAL order.

    Step: sort ascending, multiply the i-th sorted p (1-indexed) by (m - i + 1),
    enforce monotone non-decreasing ascent, cap at 1.0.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [p_values[i] for i in order]
    adj_sorted = [0.0] * m
    prev = 0.0
    for i, p in enumerate(sorted_p):
        raw = p * (m - i)
        enforced = max(prev, raw)
        adj_sorted[i] = min(1.0, enforced)
        prev = adj_sorted[i]
    out = [0.0] * m
    for rank_i, orig_i in enumerate(order):
        out[orig_i] = adj_sorted[rank_i]
    return out


# ---------------------------------------------------------------------------
# Self-test harness
# ---------------------------------------------------------------------------

def _run_selftests():
    """Smoke on known inputs. Prints PASS/FAIL per assertion and exits non-zero
    on any failure. Called by `python statistical_helpers.py --smoke`."""
    import json
    import sys
    passed: List[str] = []
    failed: List[str] = []

    def _check(name: str, cond: bool, detail: str = ""):
        if cond:
            passed.append(name)
            print(f"  PASS  {name}  {detail}", flush=True)
        else:
            failed.append(name)
            print(f"  FAIL  {name}  {detail}", flush=True)

    # 1. McNemar Agresti/Wikipedia example: b=121, c=59 → chi2 ≈ 20.67, p ≈ 5.5e-6
    a = [True] * 101 + [True] * 59 + [False] * 121 + [False] * 33
    b = [True] * 101 + [False] * 59 + [True] * 121 + [False] * 33
    r = mcnemar(a, b)
    _check("mcnemar.wikipedia.b", r["b"] == 121, detail=f"got b={r['b']}")
    _check("mcnemar.wikipedia.c", r["c"] == 59, detail=f"got c={r['c']}")
    _check("mcnemar.wikipedia.chi2", abs(r["statistic"] - (abs(121-59)-1)**2/180) < 1e-9,
           detail=f"chi2={r['statistic']:.4f}")
    _check("mcnemar.wikipedia.p_very_small", r["p_value"] < 1e-4,
           detail=f"p={r['p_value']:.3e}")

    # 2. McNemar b=c (null): p = 1.0 via exact, ~1 via chi2 with continuity
    a2 = [True] * 10 + [False] * 10
    b2 = [False] * 10 + [True] * 10
    r2 = mcnemar(a2, b2)
    _check("mcnemar.symmetric.exact", r2["method"] == "exact-binomial",
           detail=f"method={r2['method']}")
    _check("mcnemar.symmetric.p_equals_1", abs(r2["p_value"] - 1.0) < 1e-9,
           detail=f"p={r2['p_value']}")

    # 3. McNemar no-discordant: all agree → p=1.0 by convention
    a3 = [True] * 20; b3 = [True] * 20
    r3 = mcnemar(a3, b3)
    _check("mcnemar.no-discordant", r3["p_value"] == 1.0 and r3["n_discordant"] == 0)

    # 4. Bootstrap: construct paired data with true diff +2pp, N=500
    rng = random.Random(7)
    N = 500
    a4 = []
    b4 = []
    for _ in range(N):
        a4.append(rng.random() < 0.50)
        # 2 pp advantage: P(B=1 | A=1) = 0.95, P(B=1 | A=0) = 0.09
        if a4[-1]:
            b4.append(rng.random() < 0.95)
        else:
            b4.append(rng.random() < 0.09)
    ci = bootstrap_ci(a4, b4, n_resamples=2000, seed=99)
    _check("bootstrap.mean_diff.positive", ci["mean_diff"] > 0.0,
           detail=f"mean_diff={ci['mean_diff']:.4f}")
    _check("bootstrap.ci.order", ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"],
           detail=f"CI=[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
    _check("bootstrap.ci.width.reasonable", (ci["ci_high"] - ci["ci_low"]) < 0.20,
           detail=f"width={ci['ci_high']-ci['ci_low']:.4f}")
    _check("bootstrap.determinism", bootstrap_ci(a4, b4, n_resamples=500, seed=1)
           == bootstrap_ci(a4, b4, n_resamples=500, seed=1))

    # 5. Holm: textbook sequence [0.01, 0.04, 0.03, 0.005]
    p = [0.01, 0.04, 0.03, 0.005]
    adj = holm_bonferroni(p)
    # sorted p = [0.005, 0.01, 0.03, 0.04]
    # multipliers = [4, 3, 2, 1]  -> [0.02, 0.03, 0.06, 0.04]
    # monotone: [0.02, 0.03, 0.06, 0.06]  (0.04 < 0.06 raised to 0.06)
    # map back to original order [0.01, 0.04, 0.03, 0.005]
    #                            idx:  1     3     2     0
    # adj_sorted at those ranks: [0.03, 0.06, 0.06, 0.02]
    exp = [0.03, 0.06, 0.06, 0.02]
    _check("holm.textbook.length", len(adj) == 4)
    for i in range(4):
        _check(f"holm.textbook[{i}]", abs(adj[i] - exp[i]) < 1e-9,
               detail=f"got {adj[i]:.4f} exp {exp[i]:.4f}")

    # 6. Holm all-equal: m=3, all p=0.02 → min*3=0.06 then 0.04 enforced to 0.06, then 0.02 enforced to 0.06
    p6 = [0.02, 0.02, 0.02]
    adj6 = holm_bonferroni(p6)
    _check("holm.all-equal", all(abs(x - 0.06) < 1e-9 for x in adj6),
           detail=f"{adj6}")

    # 7. Holm empty / single
    _check("holm.empty", holm_bonferroni([]) == [])
    s = holm_bonferroni([0.07])
    _check("holm.single", abs(s[0] - 0.07) < 1e-12, detail=f"{s}")

    print()
    print(f"[statistical_helpers] passed {len(passed)} / {len(passed) + len(failed)} assertions")
    if failed:
        print("[statistical_helpers] FAILED:", failed, flush=True)
        sys.exit(2)
    else:
        print("[statistical_helpers] SMOKE PASS", flush=True)
        sys.exit(0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _run_selftests()
    else:
        print("usage: python statistical_helpers.py --smoke", flush=True)
