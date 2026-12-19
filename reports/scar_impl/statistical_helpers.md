# statistical_helpers.py walkthrough

## Public API

```python
from scar_phase0.tier3_pipeline.statistical_helpers import (
    mcnemar, bootstrap_ci, holm_bonferroni,
)

r  = mcnemar(a_passes, b_passes)
#   -> {"b": int, "c": int, "n_discordant": int,
#       "statistic": float|None, "p_value": float, "method": str}

ci = bootstrap_ci(a_passes, b_passes, n_resamples=10000, seed=42, alpha=0.05)
#   -> {"mean_diff": float, "ci_low": float, "ci_high": float,
#       "alpha": float, "n_resamples": int, "n_items": int, "seed": int}

adj = holm_bonferroni([p1, p2, p3, ...])     # returns in ORIGINAL order
```

All three accept paired lists (same prompt index across arms).

## Method choices

### `mcnemar`

- Discordant counts `b` = #(A=F, B=T), `c` = #(A=T, B=F); total `n = b + c`.
- `n == 0`: `p = 1.0`, method `no-discordant-pairs`.
- `n < 25` OR `continuity_correction=False`: two-sided exact binomial —
  `p = min(1, 2 * P(X <= min(b,c)))`, `X ~ Binomial(n, 0.5)`. Matches
  `scipy.stats.mcnemar(exact=True)`.
- `n >= 25` (default): chi-square with continuity correction —
  `chi2 = (|b-c|-1)^2 / n`, `p = erfc(sqrt(chi2/2))`. Matches
  `scipy.stats.mcnemar(exact=False, correction=True)`.

### `bootstrap_ci` (paired, percentile)

- Resample row indices with replacement from `[0, n)` for `n_resamples` draws.
- On each draw, compute `mean(B_resample) - mean(A_resample)`.
- Return the `[alpha/2, 1-alpha/2]` percentiles of the resample distribution.
- Seeded via `random.Random(seed)` for determinism (same call twice returns
  identical dicts — asserted in smoke).

### `holm_bonferroni`

- Sort `p` ascending; for rank `i` (0-indexed), raw adjusted = `p * (m - i)`.
- Enforce monotone non-decreasing (each step at least the previous), cap at 1.
- Map back to the input's original order (so callers can zip adjusted values
  with their original test names).

## Smoke assertions — 19 / 19 PASS (2026-12-15)

| # | Assertion | Expected | Got |
|---|---|---|---|
| 1-4 | McNemar on Wikipedia/Agresti 2×2 (b=121, c=59) | chi2≈20.67, p≪1e-4 | chi2=20.6722, p=5.450e-06 |
| 5-6 | McNemar symmetric b=c=10 → exact-binomial branch | p=1.0 | p=1.0 |
| 7 | McNemar no-discordant (all agree) | p=1.0, n_discordant=0 | ✓ |
| 8-10 | Bootstrap 2pp-advantage synthetic (N=500, seed=7, n_resamples=2000) | mean_diff>0, CI contains truth, width<0.2 | mean_diff=0.024 CI=[0.002, 0.048] width=0.046 |
| 11 | Bootstrap determinism (same call twice) | identical dict | ✓ |
| 12-16 | Holm textbook `[0.01, 0.04, 0.03, 0.005]` → `[0.03, 0.06, 0.06, 0.02]` | element-wise match | ✓ |
| 17 | Holm all-equal `[0.02]*3` → `[0.06]*3` | enforcement propagates | ✓ |
| 18-19 | Holm empty / single-element | `[]` / passthrough | ✓ |

Run it with:

```
/mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python \
  scar_phase0/tier3_pipeline/statistical_helpers.py --smoke
```

Exit 0 on all-pass, 2 on any failure.

## Integration note

`check11_mini_pilot.py` currently has an inline `mcnemar_two_sided(b, c)` that
duplicates the same math. It can be replaced by:

```python
from statistical_helpers import mcnemar, bootstrap_ci
r = mcnemar(jlA, jlC)
# r["p_value"] feeds pass_criteria[i_...]
ci = bootstrap_ci(jlA, jlC, n_resamples=10000, seed=42)
# publish mean_diff ± CI alongside the McNemar p in verdict.json
```

This refactor is **not applied yet** (per user "DO NOT silently patch — audit
is read-only" policy for Task 5). It's a candidate for review, surfaced in
`runner_audit.md`.
