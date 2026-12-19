"""Build the 6x11 skill matrix and 6x5 domain matrix; run gates and the
differentiation check.

Gates (as corrected by the user):
  specialists  T_IF, T_language, T_evidence, T_math, T_code must beat base
               Qwen2.5-7B on their OWN domain by >= 5 absolute points
  generalist   T_gen is exempt from the per-domain rule; it must beat base on
               the MEAN across all 5 domains by >= 5. Not winning any single
               domain is by design, not a failure.

Differentiation check -- the "is it alive" test for the routing premise:
  (a) is each specialist the strongest teacher on its own domain?
  (b) does any single trained teacher top every domain? If so, flag loudly:
      a dominating generalist collapses the routing problem the paper poses.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict, List, Optional

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))
PROJ = pathlib.Path(os.environ.get("PROJ", "/fsx/ajay-stu/ACL Paper experiments"))
SCOREDIR = BIG / "data" / "scores"

TEACHERS = ["T_IF", "T_language", "T_evidence", "T_gen", "T_math", "T_code"]
BASE_TAG = "base"
SKILLS = ["Math", "Code", "Length", "Lexical", "Format", "Affix",
          "Hindi", "Bengali", "Tamil", "Telugu", "Evidence"]
DOMAIN_OF = {"Math": "Math", "Code": "Code",
             "Length": "IF", "Lexical": "IF", "Format": "IF", "Affix": "IF",
             "Hindi": "Language", "Bengali": "Language",
             "Tamil": "Language", "Telugu": "Language",
             "Evidence": "Evidence"}
DOMAINS = ["IF", "Language", "Evidence", "Math", "Code"]
OWN_DOMAIN = {"T_IF": "IF", "T_language": "Language", "T_evidence": "Evidence",
              "T_math": "Math", "T_code": "Code"}
GATE_MARGIN = 5.0

# Optional overrides so a rescore can be built WITHOUT touching the live
# competence_matrix.json. The 6 running OPD jobs freeze their gates at startup,
# but a watchdog resume recomputes them from this file, so overwriting it
# mid-run could mix two gate sets inside one job. Both default to the live
# paths, so existing behaviour is unchanged when unset.
TAG_SUFFIX = os.environ.get("MATRIX_TAG_SUFFIX", "")
MATRIX_OUT = os.environ.get("MATRIX_OUT", "")


import sys as _sys, os as _os, pathlib as _pl  # noqa: E402
_sys.path.insert(0, str(_pl.Path(_os.environ.get(
    'PROJ', '/fsx/ajay-stu/ACL Paper experiments')) / 'scripts'))
from code_version import scoring_fingerprint  # noqa: E402


def load(tag: str) -> Optional[Dict[str, Any]]:
    p = SCOREDIR / f"{tag}{TAG_SUFFIX}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def table(headers: List[str], rows: List[List[str]], w0: int = 12) -> str:
    widths = [w0] + [max(len(h), 7) for h in headers[1:]]
    out = ["  " + " ".join(h.ljust(w) if i == 0 else h.rjust(w)
                           for i, (h, w) in enumerate(zip(headers, widths)))]
    out.append("  " + " ".join("-" * w for w in widths))
    for r in rows:
        out.append("  " + " ".join(c.ljust(w) if i == 0 else c.rjust(w)
                                   for i, (c, w) in enumerate(zip(r, widths))))
    return "\n".join(out)


def main() -> None:
    scores: Dict[str, Dict[str, Optional[float]]] = {}
    missing: List[str] = []
    for tag in [BASE_TAG] + TEACHERS:
        d = load(tag)
        if d is None:
            missing.append(tag)
            continue
        scores[tag] = {s: (d["skills"].get(s) or {}).get("score") for s in SKILLS}
    if missing:
        print(f"  WARNING missing score files: {missing}")

    # ---- domain aggregation: unweighted mean over that domain's skills
    def dom(tag: str, d: str) -> Optional[float]:
        vals = [scores[tag][s] for s in SKILLS
                if DOMAIN_OF[s] == d and scores[tag].get(s) is not None]
        return sum(vals) / len(vals) if vals else None

    domain_scores = {t: {d: dom(t, d) for d in DOMAINS} for t in scores}

    # ---- print both matrices
    f = lambda v: "  n/a" if v is None else f"{v:6.2f}"  # noqa: E731
    print("\n" + "=" * 100)
    print("6x11 SKILL COMPETENCE MATRIX  (score 0-100, higher is better)")
    print("=" * 100)
    print(table(["model"] + SKILLS,
                [[t] + [f(scores[t][s]) for s in SKILLS]
                 for t in [BASE_TAG] + [x for x in TEACHERS if x in scores]]))
    print("\n" + "=" * 70)
    print("6x5 DOMAIN COMPETENCE MATRIX  (mean over that domain's skills)")
    print("=" * 70)
    print(table(["model"] + DOMAINS,
                [[t] + [f(domain_scores[t][d]) for d in DOMAINS]
                 for t in [BASE_TAG] + [x for x in TEACHERS if x in scores]]))

    # ---- gates
    print("\n" + "=" * 70)
    print("QUALITY GATES")
    print("=" * 70)
    gates: List[Dict[str, Any]] = []
    base_dom = domain_scores.get(BASE_TAG, {})

    for t in TEACHERS:
        if t not in scores:
            gates.append({"teacher": t, "verdict": "NO_DATA"})
            print(f"  NO_DATA  {t}")
            continue
        if t == "T_gen":
            mine = [v for v in domain_scores[t].values() if v is not None]
            theirs = [base_dom.get(d) for d in DOMAINS if base_dom.get(d) is not None]
            m1 = sum(mine) / len(mine) if mine else 0.0
            m0 = sum(theirs) / len(theirs) if theirs else 0.0
            delta = m1 - m0
            ok = delta >= GATE_MARGIN
            gates.append({"teacher": t, "rule": "mean over 5 domains >= base + 5",
                          "teacher_mean": round(m1, 2), "base_mean": round(m0, 2),
                          "delta": round(delta, 2), "margin_required": GATE_MARGIN,
                          "verdict": "PASS" if ok else "FAIL"})
            print(f"  {'PASS' if ok else 'FAIL'}     T_gen (generalist, exempt from "
                  f"per-domain rule): mean {m1:.2f} vs base {m0:.2f} "
                  f"= {delta:+.2f} (need >= +{GATE_MARGIN})")
            continue
        d = OWN_DOMAIN[t]
        mine, theirs = domain_scores[t].get(d), base_dom.get(d)
        if mine is None or theirs is None:
            gates.append({"teacher": t, "domain": d, "verdict": "NO_DATA"})
            print(f"  NO_DATA  {t} on {d}")
            continue
        delta = mine - theirs
        ok = delta >= GATE_MARGIN
        gates.append({"teacher": t, "rule": "own domain >= base + 5", "domain": d,
                      "teacher_score": round(mine, 2), "base_score": round(theirs, 2),
                      "delta": round(delta, 2), "margin_required": GATE_MARGIN,
                      "verdict": "PASS" if ok else "FAIL"})
        print(f"  {'PASS' if ok else 'FAIL'}     {t:12s} on {d:9s} "
              f"{mine:6.2f} vs base {theirs:6.2f} = {delta:+.2f} "
              f"(need >= +{GATE_MARGIN})")

    failed = [g["teacher"] for g in gates if g["verdict"] == "FAIL"]
    # NO_DATA is not a pass. A missing score file means the gate was never
    # evaluated, and reporting ALL_GATES_PASS over an incomplete matrix would
    # claim a result that was never measured.
    no_data = [g["teacher"] for g in gates if g["verdict"] == "NO_DATA"]
    if no_data:
        print(f"\n  *** {len(no_data)} teacher(s) have NO DATA: {no_data}")
        print("      These gates were NOT evaluated. The matrix is incomplete "
              "and ALL_GATES_PASS cannot be asserted.")

    # ---- differentiation
    print("\n" + "=" * 70)
    print("DIFFERENTIATION CHECK")
    print("=" * 70)
    trained = [t for t in ("T_IF", "T_language", "T_evidence", "T_gen") if t in scores]
    all_teachers = [t for t in TEACHERS if t in scores]
    winner: Dict[str, Optional[str]] = {}
    for d in DOMAINS:
        cand = [(t, domain_scores[t][d]) for t in all_teachers
                if domain_scores[t][d] is not None]
        winner[d] = max(cand, key=lambda kv: kv[1])[0] if cand else None
    print("  strongest teacher per domain:")
    for d in DOMAINS:
        w = winner[d]
        sc = domain_scores[w][d] if w else None
        print(f"    {d:9s} -> {w or 'n/a'}" + (f" ({sc:.2f})" if sc is not None else ""))

    own: Dict[str, Any] = {}
    print("\n  (a) is each specialist strongest on its own domain?")
    for t, d in OWN_DOMAIN.items():
        if t not in scores or domain_scores[t][d] is None:
            own[t] = None
            continue
        is_best = winner[d] == t
        own[t] = is_best
        print(f"    {t:12s} on {d:9s} {'YES' if is_best else 'NO  (beaten by ' + str(winner[d]) + ')'}")

    dominator = None
    for t in trained:
        if all(winner[d] == t for d in DOMAINS):
            dominator = t
    print("\n  (b) does any single trained teacher top every domain?")
    if dominator:
        print(f"    *** FLAG: {dominator} IS BEST ON ALL {len(DOMAINS)} DOMAINS ***")
        print("    A teacher that dominates everywhere collapses the routing problem:")
        print("    competence-gating has nothing to gate if one expert always wins.")
    else:
        print("    NO -- no trained teacher tops every domain. Competence is")
        print("    differentiated, so routing has something to decide.")

    n_distinct = len({winner[d] for d in DOMAINS if winner[d]})
    print(f"\n  distinct domain winners: {n_distinct}/{len(DOMAINS)}")

    out = {
        "skills": SKILLS, "domains": DOMAINS, "domain_of_skill": DOMAIN_OF,
        # Provenance: which scoring code produced these numbers. Without it the
        # matrix cannot be tied to a scoring version, and the Math column alone
        # was re-scored three times on 2026-10-10.
        "scoring_code": scoring_fingerprint(),
        "domain_matrix_derivation": (
            "IF = mean(Length, Lexical, Format, Affix); "
            "Language = mean(Hindi, Bengali, Tamil, Telugu); "
            "Math/Code/Evidence = the single skill. Derived from skill_matrix "
            "in this same file, never from the Phase 1 matrix."),
        "skill_matrix": scores, "domain_matrix": domain_scores,
        "gate_margin": GATE_MARGIN, "gates": gates,
        "gates_failed": failed, "gates_no_data": no_data,
        "all_gates_pass": (not failed) and (not no_data),
        "matrix_complete": not no_data,
        "differentiation": {
            "domain_winner": winner,
            "specialist_best_on_own_domain": own,
            "dominating_teacher": dominator,
            "distinct_domain_winners": n_distinct,
            "routing_problem_intact": dominator is None,
        },
        "missing_score_files": missing,
    }
    p = pathlib.Path(MATRIX_OUT) if MATRIX_OUT \
        else PROJ / "logs" / "competence_matrix.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    complete = not no_data
    print(f"MATRIX_COMPLETE = {complete}"
          + (f"  missing: {no_data}" if no_data else ""))
    print(f"ALL_GATES_PASS = {(not failed) and complete}"
          + (f"  failed: {failed}" if failed else "")
          + ("  (incomplete: some gates unevaluated)" if no_data else ""))


if __name__ == "__main__":
    main()
