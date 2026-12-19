"""Check 6 — base matters in routing.

Pre-declared criterion (scar_phase0/progress.md), tightened per user 2026-12-14:
  Fix teacher k's A_fix. Run base_de_bias twice:
    1. Insensitive pi_0: q_{0,t} ≈ q_tilde^{(k,j)}_{0,t} → base_sig ≈ 0, A^db ≈ A_fix.
    2. Sensitive pi_0:   q_{0,t} and q_tilde^{(k,j)}_{0,t} far apart.
  PASS iff
    (a) A^db_insens > A^db_sens, AND
    (b) relative drop (A^db_insens - A^db_sens) / A^db_insens >= 0.1
        (user addition 2026-12-14; a 1e-6 difference would technically satisfy
         the direction but not be meaningful).

Pure tensor math; no model forward passes.
"""
from __future__ import annotations

import json
import pathlib
import sys

import torch

PROJ = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
sys.path.insert(0, str(PROJ / "scripts"))
from opd_train_scar import counterfactual_attribution, base_de_bias

OUT = PROJ / "scar_phase0" / "reports" / "check6"
OUT.mkdir(parents=True, exist_ok=True)


def run() -> dict:
    # Teacher side: fixed. Rival 1 differs clearly; rival 2 identical (→ JS=0).
    q_kt         = torch.tensor([0.5, 0.3, 0.1, 0.1])
    q_tilde_kt   = [torch.tensor([0.1, 0.1, 0.4, 0.4]),
                    torch.tensor([0.5, 0.3, 0.1, 0.1])]
    A_fix = counterfactual_attribution(q_kt, q_tilde_kt).item()

    # Scenario 1: Insensitive pi_0 (q_{0,t} ≈ q_tilde^{(k,j)}_{0,t})
    q0_insens          = torch.tensor([0.25, 0.25, 0.25, 0.25])
    q0_tilde_insens    = [torch.tensor([0.25, 0.25, 0.25, 0.25]),  # identical
                          torch.tensor([0.25, 0.25, 0.25, 0.25])]  # identical
    base_sig_insens = counterfactual_attribution(q0_insens, q0_tilde_insens).item()
    A_db_insens = base_de_bias(torch.tensor(A_fix),
                               q0_insens, q0_tilde_insens).item()

    # Scenario 2: Sensitive pi_0 (far apart for one rival, identical for the other,
    # matching the teacher-side asymmetry so base_sig is non-trivial but < A_fix).
    q0_sens            = torch.tensor([0.5, 0.3, 0.1, 0.1])
    q0_tilde_sens      = [torch.tensor([0.2, 0.2, 0.3, 0.3]),      # notably different
                          torch.tensor([0.5, 0.3, 0.1, 0.1])]      # identical → JS=0
    base_sig_sens = counterfactual_attribution(q0_sens, q0_tilde_sens).item()
    A_db_sens = base_de_bias(torch.tensor(A_fix),
                             q0_sens, q0_tilde_sens).item()

    # Verdict
    direction_ok = A_db_insens > A_db_sens
    rel_drop = ((A_db_insens - A_db_sens) / A_db_insens) if A_db_insens > 0 else 0.0
    magnitude_ok = rel_drop >= 0.1

    verdict = {
        "A_fix": A_fix,
        "scenario_insensitive_pi0": {
            "base_sig": base_sig_insens,
            "A_db": A_db_insens,
        },
        "scenario_sensitive_pi0": {
            "base_sig": base_sig_sens,
            "A_db": A_db_sens,
        },
        "direction_A_db_insens_gt_sens": direction_ok,
        "relative_drop": rel_drop,
        "relative_drop_threshold": 0.1,
        "magnitude_ok": magnitude_ok,
        "pass": direction_ok and magnitude_ok,
    }
    return verdict


def main():
    v = run()
    print(json.dumps(v, indent=2))
    OUT.joinpath("verdict.json").write_text(json.dumps(v, indent=2))
    print(f"\n==> Check 6 verdict: {'PASS' if v['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
