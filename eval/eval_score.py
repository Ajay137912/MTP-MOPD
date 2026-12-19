"""Score generations for one model across all 11 skills. CPU only.

Verifiers, one per domain:

  Math      final-answer match: \\boxed{} first, else last numeric token,
            compared after light numeric normalisation
  Code      unit-test pass@1 in the sandbox (scripts/sandbox_exec.py)
  IF        per-constraint checker driven by RLVR-IFeval's verifier args,
            one function per constraint_type
  Language  all three must hold: fastText LID == target, target script >= 60%
            of non-ASCII chars, chrF++ >= 20 against the reference
  Evidence  answer F1 (token overlap, SQuAD-style normalisation) scored as
            correct at F1 >= 0.6, plus mean F1 reported separately

Every skill reports a single 0-100 score so the matrix is comparable, with the
component figures kept alongside.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import string
import sys
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))
PROJ = pathlib.Path(os.environ.get("PROJ", "/fsx/ajay-stu/ACL Paper experiments"))
PROBES = BIG / "data" / "probes"
GENDIR = BIG / "data" / "generations"
SCOREDIR = BIG / "data" / "scores"

sys.path.insert(0, str(PROJ / "scripts"))

from code_version import scoring_fingerprint  # noqa: E402
from digit_norm import normalize_digits  # noqa: E402

SCRIPT_RANGES = {"Hindi": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF),
                 "Tamil": (0x0B80, 0x0BFF), "Telugu": (0x0C00, 0x0C7F)}
LID_CODE = {"Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te"}
SCRIPT_MIN = 0.60
LID_MIN = 0.50
CHRF_MIN = 20.0
EVIDENCE_F1_MIN = 0.6

_lid_model = None


def lid():
    global _lid_model
    if _lid_model is None:
        import fasttext
        _lid_model = fasttext.load_model(str(BIG / "lid.176.bin"))
    return _lid_model


# ------------------------------------------------------------------ Math

_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


# LaTeX percent and spacing macros carry no numeric content, but made
# "15\%" != "15" and marked 17 correct answers wrong (2.9% of the checkable
# Math probes). Stripped from BOTH sides before comparison.
_UNIT_NOISE = re.compile(r"(\\%|%|\\!|\\,|\\;|\\:|\\quad|\\qquad|\s)")


def _norm_num(s: str) -> str:
    s = normalize_digits(s or "")
    s = _UNIT_NOISE.sub("", s)
    s = s.strip().replace(",", "").replace("$", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "").rstrip(".")
    s = re.sub(r"\\text\{[^}]*\}", "", s).strip()
    s = re.sub(r"^\\?\(|\\?\)$", "", s).strip()
    try:
        f = float(s)
        # A model can emit a literal so large that float() yields inf (and nan
        # from things like "nan"); int(inf) raises OverflowError, which killed
        # three models' scoring runs. Non-finite values are never a valid
        # answer, so fall through to the string form.
        if f != f or f in (float("inf"), float("-inf")):
            return re.sub(r"\s+", "", s.lower())
        return str(int(f)) if f == int(f) else f"{f:.6g}"
    except (ValueError, OverflowError):
        return re.sub(r"\s+", "", s.lower())


def extract_answer(text: str) -> Optional[str]:
    b = _BOXED.findall(text)
    if b:
        return _norm_num(b[-1])
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    for src in (tail, text):
        n = _NUM.findall(src)
        if n:
            return _norm_num(n[-1])
    return None


_MV = None


def _math_verify():
    """math_verify, or None if unavailable."""
    global _MV
    if _MV is None:
        try:
            from math_verify import parse, verify
            _MV = (parse, verify)
        except Exception:  # noqa: BLE001
            _MV = (None, None)
    return _MV


def score_math(rows, gens) -> Dict[str, Any]:
    """LaTeX-aware answer equivalence via math_verify.

    String comparison of normalised \boxed{} contents was failing the whole
    symbolic-gold class: T_math scored 28.6% on symbolic golds versus 65.1% on
    numeric ones, because "15\%" != "15", "(2,+\infty)" != "(2, \infty)" and
    "\frac{1}{2}" != "0.5" as strings. math_verify compares them
    mathematically. The old string path is kept as a fallback for rows
    math_verify cannot parse, and the counts of each are reported so the split
    is auditable.
    """
    parse, verify = _math_verify()
    ok = n = 0
    # correct_* count CORRECT rows; decided_* count rows the path adjudicated.
    # The earlier field name "decided_by_math_verify" incremented only on a
    # True verdict, so it read as 360 of 589 and looked like a coverage gap
    # when it was in fact the correct-answer count.
    correct_mv = correct_str = unparsed = 0
    decided_mv = decided_str = 0
    for r, g in zip(rows, gens):
        ref_raw = r.get("reference") or ""
        hyp_raw = g.get("output") or ""
        ref = extract_answer(ref_raw)
        if ref is None:
            continue
        n += 1
        decided = False
        if parse is not None:
            try:
                pg, pp = parse(ref_raw), parse(hyp_raw)
                if pg and pp:
                    decided_mv += 1
                    if verify(pg, pp):
                        ok += 1
                        correct_mv += 1
                    decided = True
                else:
                    unparsed += 1
            except Exception:  # noqa: BLE001
                unparsed += 1
        if not decided:
            decided_str += 1
            hyp = extract_answer(hyp_raw)
            if hyp is not None and hyp == ref:
                ok += 1
                correct_str += 1
    return {"score": 100.0 * ok / n if n else 0.0, "correct": ok, "scored": n,
            "metric": "math_verify_latex_equivalence",
            "decided_by_math_verify": decided_mv,
            "decided_by_string_fallback": decided_str,
            "correct_by_math_verify": correct_mv,
            "correct_by_string_fallback": correct_str,
            "unparsed_by_math_verify": unparsed}


# ------------------------------------------------------------------ Code

_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = _FENCE.findall(text or "")
    if m:
        return max(m, key=len).strip()
    return (text or "").strip()


def score_code(rows, gens) -> Dict[str, Any]:
    from sandbox_exec import grade
    ok = 0
    n = 0
    part = 0.0
    for r, g in zip(rows, gens):
        tests = r.get("tests") or {}
        if not tests:
            continue
        n += 1
        res = grade(extract_code(g.get("output") or ""), tests)
        if res["all_passed"]:
            ok += 1
        if res["total"]:
            part += res["passed"] / res["total"]
    return {"score": 100.0 * ok / n if n else 0.0, "correct": ok, "scored": n,
            "mean_test_pass_rate": round(100.0 * part / n, 2) if n else 0.0,
            "metric": "unit_test_pass@1"}


# ------------------------------------------------------------------ IF

def _words(t: str) -> List[str]:
    return re.findall(r"\b[\w']+\b", t)


def _sentences(t: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


_DIVIDER_RE = re.compile(r"\n?\s*\*\s\*\s\*\s*\n?")


def _paras(t: str) -> List[str]:
    return [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]


def check_constraint(ct: str, resp: str, a: Dict[str, Any]) -> Optional[bool]:
    """Grade one IF constraint. True/False, or None if not checkable.

    Dispatches on RLVR-IFeval's own `func_name` rather than the human-readable
    `constraint_type`, and reads its actual argument schema: a single generic
    count `N`, a `quantifier` giving the relation, plus `word`, `letter`,
    `keyword_list`, `forbidden_words`, `i`/`first_word`, `section_splitter`,
    `postscript_marker`, `end_phrase`, `options`, `original_prompt`.

    An empty or whitespace-only response fails every constraint. Without that
    rule a blank answer trivially "satisfies" negative constraints such as
    forbidden-words or no-commas, which inflated those skills to 100%.
    """
    a = a or {}
    r = resp or ""
    if not r.strip():
        return False
    rl = r.lower()
    fn = a.get("func_name") or ""
    N = a.get("N")
    q = (a.get("quantifier") or "").lower()

    def cmp(actual: int) -> Optional[bool]:
        if N is None:
            return None
        n = int(N)
        if "least" in q or "minimum" in q or "more" in q:
            return actual >= n
        if "most" in q or "less" in q or "maximum" in q or "fewer" in q:
            return actual <= n
        return actual == n

    # ---- Length family
    if fn == "validate_word_constraint":
        return cmp(len(_words(r)))
    if fn == "verify_sentence_constraint":
        return cmp(len(_sentences(r)))
    if fn == "verify_paragraph_count":
        # The RLVR-IFeval prompt for this constraint says "You separate
        # paragraphs using the markdown divider: * * *", but _paras() counts
        # blank-line paragraphs. A response with exactly N correctly
        # "* * *"-separated paragraphs therefore scored False. Count by the
        # divider when the prompt asked for it, and fall back to blank lines.
        if "* * *" in r:
            parts = [x for x in _DIVIDER_RE.split(r) if x.strip()]
            return cmp(len(parts))
        return cmp(len(_paras(r)))
    if fn == "verify_bullet_points":
        return cmp(len(re.findall(r"^\s*[-*•]\s+", r, re.M)))
    if fn == "validate_placeholders":
        return cmp(len(re.findall(r"\[[^\]]+\]", r)))
    if fn == "validate_highlighted_sections":
        return cmp(len(re.findall(r"\*[^*\n]+\*", r)))
    if fn == "validate_sections":
        sp = a.get("section_splitter")
        if not sp or N is None:
            return None
        return cmp(len(re.findall(re.escape(str(sp)), r, re.I)))
    if fn == "validate_paragraphs":
        ps = _paras(r)
        if N is not None and len(ps) != int(N):
            return False
        i, fw = a.get("i"), a.get("first_word")
        if i and fw:
            idx = int(i)
            if len(ps) < idx:
                return False
            w = _words(ps[idx - 1])
            return bool(w) and w[0].lower() == str(fw).lower()
        return N is not None

    # ---- Lexical family
    if fn == "verify_keyword_frequency":
        w = a.get("word")
        return cmp(len(re.findall(re.escape(str(w).lower()), rl))) if w else None
    if fn == "verify_letter_frequency":
        le = a.get("letter")
        return cmp(rl.count(str(le).lower())) if le else None
    if fn == "validate_frequency_capital_words":
        return cmp(len([w for w in _words(r) if w.isupper() and len(w) > 1]))
    if fn == "verify_keywords":
        kws = a.get("keyword_list") or []
        return all(str(w).lower() in rl for w in kws) if kws else None
    if fn == "validate_forbidden_words":
        fw = a.get("forbidden_words") or []
        return all(str(w).lower() not in rl for w in fw) if fw else None

    # ---- Format family
    if fn == "validate_json_format":
        t = r.strip()
        m = _FENCE.findall(t)
        if m:
            t = m[0].strip()
        try:
            json.loads(t)
            return True
        except Exception:  # noqa: BLE001
            return False
    if fn == "validate_quotation":
        t = r.strip()
        return len(t) >= 2 and t[0] in '"“' and t[-1] in '"”'
    if fn == "validate_title":
        return bool(re.search(r"<<[^>]+>>", r))
    if fn == "validate_two_responses":
        return len(re.findall(r"\*\*\*\*\*\*", r)) >= 1
    if fn == "validate_no_commas":
        return "," not in r
    if fn == "validate_uppercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if fn == "validate_lowercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if fn == "validate_repeat_prompt":
        pr = a.get("original_prompt")
        if not pr:
            return None
        head = " ".join(str(pr).lower().split())[:120]
        return " ".join(rl.split()).startswith(head[:60])
    if fn == "validate_choice":
        opts = a.get("options") or []
        if not opts:
            return None
        stripped = " ".join(rl.split()).strip(" .\"'")
        return any(stripped == " ".join(str(o).lower().split()) for o in opts) \
            or any(str(o).lower() in rl for o in opts)

    # ---- Affix family
    if fn == "verify_postscript":
        pm = a.get("postscript_marker")
        return str(pm).lower() in rl if pm else None
    if fn == "validate_end":
        ep = a.get("end_phrase")
        return rl.rstrip().rstrip('"”').endswith(
            str(ep).lower().strip()) if ep else None
    return None


def score_if(rows, gens) -> Dict[str, Any]:
    ok = 0
    n = 0
    skipped = Counter()
    for r, g in zip(rows, gens):
        v = check_constraint(r.get("constraint_type"), g.get("output"),
                             r.get("verifier_args"))
        if v is None:
            skipped[r.get("constraint_type")] += 1
            continue
        n += 1
        ok += int(v)
    return {"score": 100.0 * ok / n if n else 0.0, "correct": ok, "scored": n,
            "unverifiable": dict(skipped), "metric": "constraint_satisfaction"}


# ------------------------------------------------------------------ Language

def script_frac(t: str, skill: str) -> float:
    lo, hi = SCRIPT_RANGES[skill]
    na = [c for c in t if ord(c) > 127]
    if not na:
        return 0.0
    return sum(1 for c in na if lo <= ord(c) <= hi) / len(na)


def score_language(rows, gens, skill: str) -> Dict[str, Any]:
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)  # chrF++
    m = lid()
    ok = 0
    n = 0
    lid_ok = script_ok = 0
    chrf_sum = 0.0
    for r, g in zip(rows, gens):
        out = (g.get("output") or "").strip()
        ref = (r.get("reference") or "").strip()
        if not ref:
            continue
        n += 1
        flat = out.replace("\n", " ").strip()
        if flat:
            labs, probs = m.predict(flat, k=1)
            li = labs[0].replace("__label__", "") == LID_CODE[skill] and probs[0] >= LID_MIN
        else:
            li = False
        sc = script_frac(out, skill) >= SCRIPT_MIN
        c = chrf.sentence_score(out, [ref]).score if out else 0.0
        chrf_sum += c
        lid_ok += int(li)
        script_ok += int(sc)
        if li and sc and c >= CHRF_MIN:
            ok += 1
    return {"score": 100.0 * ok / n if n else 0.0, "correct": ok, "scored": n,
            "lid_pass_pct": round(100.0 * lid_ok / n, 2) if n else 0.0,
            "script_pass_pct": round(100.0 * script_ok / n, 2) if n else 0.0,
            "mean_chrf": round(chrf_sum / n, 2) if n else 0.0,
            "metric": "lid+script+chrf++"}


# ------------------------------------------------------------------ Evidence

def _sq_norm(s: str) -> List[str]:
    # Indic numerals -> ASCII first: a Hindi student answer may write 1931 as
    # १९३१, which would otherwise never match the gold span.
    s = normalize_digits(s or "")
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def _f1(pred: str, gold: str) -> float:
    p, g = _sq_norm(pred), _sq_norm(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def _contains_gold(pred: str, gold: str) -> bool:
    """Does the gold answer appear as a contiguous token run inside pred?

    Token-level, not substring, so "no" does not match inside "nothing" and
    "China" does not match inside "Chinatown".
    """
    p, g = _sq_norm(pred), _sq_norm(gold)
    if not g or len(g) > len(p):
        return False
    return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))


def score_evidence(rows, gens) -> Dict[str, Any]:
    """Credit a retrieved fact whether it is stated bare or inside a sentence.

    Token-F1 alone measures answer *format*, not retrieval: a model that
    replies "Darren Jarman amassed a total of 386 games" has the right fact but
    scores F1 0.12 against gold "386", while a model that replies "386" scores
    1.00. On a 10-example eyeball that gap accounted for most of the spread
    between T_gen (terse) and base/T_IF (verbose), so the column was ranking
    verbosity. An answer therefore counts as correct if EITHER the first line
    reaches the F1 threshold OR the gold span appears as a token run anywhere
    in the response. Both components are reported so the effect is auditable.
    """
    ok = 0
    n = 0
    f1s = 0.0
    em = 0
    by_f1 = 0
    by_contain = 0
    for r, g in zip(rows, gens):
        gold = (r.get("reference") or "").strip()
        if not gold:
            continue
        n += 1
        raw = (g.get("output") or "").strip()
        lines = raw.splitlines()
        first = lines[0].strip() if lines else ""
        f = _f1(first, gold)
        f1s += f
        em += int(" ".join(_sq_norm(first)) == " ".join(_sq_norm(gold)))
        hit_f1 = f >= EVIDENCE_F1_MIN
        hit_con = _contains_gold(raw[:1200], gold)
        if hit_f1:
            by_f1 += 1
        if hit_con and not hit_f1:
            by_contain += 1
        ok += int(hit_f1 or hit_con)
    return {"score": 100.0 * ok / n if n else 0.0, "correct": ok, "scored": n,
            "credited_by_f1": by_f1, "credited_by_containment_only": by_contain,
            "mean_first_line_f1": round(100.0 * f1s / n, 2) if n else 0.0,
            "exact_match_pct": round(100.0 * em / n, 2) if n else 0.0,
            "metric": "answer_f1@0.6_or_gold_span_containment"}


# ------------------------------------------------------------------ main

# Minimum decode tokens each structural unit needs, used to drop Length probes
# whose N cannot fit the generation budget. RLVR-IFeval ships N up to 39 for
# every Length constraint type, so "38 sections" in a 640-token budget was
# scored as a model failure when it is arithmetically impossible. Measured
# against MAX_TOKENS[skill] from eval_generate.py.
LENGTH_UNIT_COST = {
    "Number Paragraphs": 25,
    "Number Paragraphs + First Word in i-th Paragraph": 25,
    "Multiple Sections": 25,
    "Number Sentences": 10,
    "Number Bullets": 8,
    "Minimum Number Highlighted Section": 6,
    "Number Placeholder": 4,
    "Number Words": 1.4,
}


def _math_gold_exclusions() -> set:
    """Math probes whose gold is a proof, a bare choice letter, or unboxed.

    41.1% of the NuminaMath-derived Math probes have no checkable scalar final
    answer, and extract_answer silently returned junk for them ('x' from
    \\boxed{\\text{...two circles on the sphere}}), so they contributed noise to
    every model's Math score. Frozen list, identical for all 7 models.
    """
    p = PROJ / "logs" / "math_probe_gold_exclusions.json"
    if not p.exists():
        return set()
    return set(json.loads(p.read_text()).get("probe_ids") or [])


def _excluded_probe_ids() -> set:
    """Probe ids dropped for prompt length; see logs/probe_length_exclusions.json."""
    p = PROJ / "logs" / "probe_length_exclusions.json"
    if not p.exists():
        return set()
    return set(json.loads(p.read_text()).get("probe_ids") or [])


def length_probe_feasible(constraint_type: str, verifier_args: Dict[str, Any],
                          budget_tokens: int) -> bool:
    """False when N units cannot physically fit in `budget_tokens`."""
    n = (verifier_args or {}).get("N")
    if n is None:
        return True
    try:
        n = int(n)
    except (TypeError, ValueError):
        return True
    return n * LENGTH_UNIT_COST.get(constraint_type, 10) <= budget_tokens


SKILLS = ["Math", "Code", "Length", "Lexical", "Format", "Affix",
          "Hindi", "Bengali", "Tamil", "Telugu", "Evidence"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    gd = GENDIR / args.tag
    SCOREDIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"tag": args.tag,
                           "scoring_code": scoring_fingerprint(),
                           "skills": {}}

    for skill in SKILLS:
        gf = gd / f"{skill}.jsonl"
        if not gf.exists():
            print(f"  {skill:9s} MISSING generations")
            out["skills"][skill] = {"score": None, "error": "no generations"}
            continue
        rows = [json.loads(l) for l in (PROBES / f"{skill}.jsonl").open(encoding="utf-8")]
        gens = [json.loads(l) for l in gf.open(encoding="utf-8")]
        byid = {g["probe_id"]: g for g in gens}
        # Same length exclusions the generator applied, so scores are computed
        # on exactly the probes that were generated.
        _drop = _excluded_probe_ids()
        _n0 = len(rows)
        rows = [r for r in rows if r.get("probe_id") not in _drop]
        if _n0 != len(rows):
            out.setdefault("probes_excluded_for_length", {})[skill] = _n0 - len(rows)
        if skill == "Math":
            _mdrop = _math_gold_exclusions()
            _m0 = len(rows)
            rows = [r for r in rows if r.get("probe_id") not in _mdrop]
            if _m0 != len(rows):
                out["math_probes_dropped_unusable_gold"] = _m0 - len(rows)
                print(f"[{args.tag}] Math: dropped {_m0 - len(rows)} probes with "
                      f"no checkable scalar gold", flush=True)
        gens = [byid.get(r["probe_id"], {"output": ""}) for r in rows]

        # Drop Length probes whose N cannot fit the decode budget, and record
        # how many, so the matrix reports a measurable skill rather than an
        # arithmetically impossible one.
        if skill == "Length":
            budget = int(os.environ.get("LENGTH_BUDGET_TOKENS", "2048"))
            keep = [length_probe_feasible(r.get("constraint_type", ""),
                                          r.get("verifier_args") or {}, budget)
                    for r in rows]
            n_before = len(rows)
            rows = [r for r, k in zip(rows, keep) if k]
            gens = [g for g, k in zip(gens, keep) if k]
            out["length_probes_dropped_infeasible"] = n_before - len(rows)
            out["length_budget_tokens"] = budget
            print(f"[{args.tag}] Length: dropped {n_before - len(rows)} of "
                  f"{n_before} probes as infeasible within {budget} tokens",
                  flush=True)

        if skill == "Math":
            res = score_math(rows, gens)
        elif skill == "Code":
            res = score_code(rows, gens)
        elif skill in SCRIPT_RANGES:
            res = score_language(rows, gens, skill)
        elif skill == "Evidence":
            res = score_evidence(rows, gens)
        else:
            res = score_if(rows, gens)
        out["skills"][skill] = res
        print(f"  {skill:9s} {res['score']:6.2f}  ({res['correct']}/{res['scored']})"
              f"  {res['metric']}", flush=True)

    p = SCOREDIR / f"{args.tag}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
