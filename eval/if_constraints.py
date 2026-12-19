"""Verifiable IF constraints, and the skill each one belongs to.

Two jobs:

1. **Taxonomy.** Map a constraint_type to its skill, so w(x) for an IF prompt
   lists only the constraint types that prompt actually carries. The old
   `build_opd_data.skill_vector("if")` assigned all four IF sub-skills to every
   IF prompt, which made 1,319 prompts share one identical 4-skill vector and
   contributed nothing the gate could differentiate on.

2. **Injection bank.** Concrete, already-verifiable constraint instances
   harvested from the 4,000 RLVR-IFeval IF probes, for composing IF skills onto
   a math / code / evidence seed. Every instance keeps its original
   `verifier_args`, so `eval_score.check_constraint` grades it unchanged.

Not every constraint type is safely injectable into an arbitrary seed, so
INJECTABLE is a curated subset - see EXCLUDED for what is left out and why.
"""

from __future__ import annotations

import json
import os
import pathlib
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))
PROBES = BIG / "data" / "probes"

IF_SKILLS = ["Length", "Lexical", "Format", "Affix"]

# constraint_type -> skill, exactly as the probe bank labels them.
CONSTRAINT_SKILL: Dict[str, str] = {
    # Length
    "Number Words": "Length",
    "Number Sentences": "Length",
    "Number Paragraphs": "Length",
    "Number Bullets": "Length",
    "Number Placeholder": "Length",
    "Multiple Sections": "Length",
    "Minimum Number Highlighted Section": "Length",
    "Number Paragraphs + First Word in i-th Paragraph": "Length",
    # Lexical
    "Keyword Frequency": "Lexical",
    "Letter Frequency": "Lexical",
    "Forbidden Words": "Lexical",
    "Include Keywords": "Lexical",
    "Frequency of All-capital Words": "Lexical",
    # Format
    "JSON Format": "Format",
    "Quotation": "Format",
    "Title": "Format",
    "Two Responses": "Format",
    "Choose": "Format",
    "Repeat Prompt": "Format",
    "No Commas": "Format",
    "All Uppercase": "Format",
    "All Lowercase": "Format",
    # Affix
    "Postscript": "Affix",
    "End Checker": "Affix",
}

# Safe to graft onto a seed prompt from another domain.
INJECTABLE = {
    "Number Words", "Number Sentences", "Number Paragraphs", "Number Bullets",
    "Minimum Number Highlighted Section", "Multiple Sections",
    "Keyword Frequency", "Letter Frequency", "Forbidden Words",
    "Include Keywords", "Frequency of All-capital Words",
    "JSON Format", "Quotation", "Title", "No Commas",
    "All Uppercase", "All Lowercase", "Two Responses",
    "Postscript", "End Checker",
}

EXCLUDED = {
    "Choose": "needs an options list; meaningless on a free-form math/code seed",
    "Repeat Prompt": "verifier compares against original_prompt, which breaks "
                     "once the seed is translated for a Language composite",
    "Number Placeholder": "asks for [bracketed] placeholders, which conflicts "
                          "with producing a real answer to the seed",
    "Number Paragraphs + First Word in i-th Paragraph": "probe instances carry "
                                                        "N up to 38 paragraphs",
}

# Pairs that cannot both hold in one response.
CONFLICTS = [
    {"All Uppercase", "All Lowercase"},
    {"All Uppercase", "JSON Format"},
    {"All Lowercase", "Title"},
    {"JSON Format", "No Commas"},
    {"JSON Format", "Number Paragraphs"},
    {"JSON Format", "Number Bullets"},
    {"JSON Format", "Quotation"},
    {"JSON Format", "Multiple Sections"},
    {"JSON Format", "Minimum Number Highlighted Section"},
    {"Two Responses", "JSON Format"},
    {"Quotation", "Number Paragraphs"},
    {"No Commas", "Number Bullets"},
]

# Keep injected counts answerable: a math answer told to write 38 paragraphs is
# not measuring instruction following, it is measuring absurdity tolerance.
N_CAPS = {
    "Number Words": (40, 150),
    "Number Sentences": (2, 6),
    "Number Paragraphs": (2, 4),
    "Number Bullets": (2, 5),
    "Multiple Sections": (2, 3),
    "Minimum Number Highlighted Section": (1, 3),
}


# ── Constraint types that cannot hold in an Indic-script response ──
# Excluded ONLY from composites that carry a language skill; still available for
# non-language composites. Keyed by the verifier's func_name, because that is
# what eval_score.check_constraint dispatches on.
LANGUAGE_INCOMPATIBLE = {
    "validate_frequency_capital_words":
        "Devanagari/Bengali/Tamil/Telugu are unicameral - there is no capital "
        "form, so an all-capital word frequency can never be satisfied",
    "validate_uppercase":
        "no uppercase form exists in these scripts",
    "validate_lowercase":
        "no lowercase form exists in these scripts; the constraint is vacuous",
    "verify_letter_frequency":
        "counts occurrences of a specific LATIN letter, which a response written "
        "in Indic script cannot contain",
    "validate_forbidden_words":
        "degenerate rather than impossible: the forbidden words are English, so "
        "an Indic answer satisfies it trivially and the constraint carries no "
        "signal about instruction following",
}

# Judgement call, recorded deliberately: `verify_keywords` (Include Keywords)
# and `verify_keyword_frequency` (Keyword Frequency) ARE kept for language
# composites. They force a few ASCII English tokens into an Indic answer, which
# is unusual but both satisfiable and verifiable, and lang_check.py requires
# only >=60% target-script characters, so a couple of English keywords cannot
# flip the language check. Dropping them would remove the Lexical skill from
# language composites entirely.


# ── Joint satisfiability: task type x constraint type ──
# Every composite must be answerable: no instruction may contradict another, and
# satisfying one must not force breaking another. Excluded by constraint_type
# per task type.
TASK_CONSTRAINT_EXCLUDE: Dict[str, Dict[str, str]] = {
    "code": {
        "No Commas": "code needs commas (argument lists, literals)",
        "All Lowercase": "source code is case-sensitive; lowercasing breaks it",
        "All Uppercase": "source code is case-sensitive; uppercasing breaks it",
        "JSON Format": "wrapping a program in a JSON string mangles newlines "
                       "and quotes, so the code can no longer be run",
        "Number Bullets": "a program is not a bullet list",
        "Number Paragraphs": "a program is not prose paragraphs",
        "Number Sentences": "a program has no sentences",
        "Multiple Sections": "section markers inside source code break it",
        "Minimum Number Highlighted Section": "markdown emphasis inside code "
                                              "breaks it",
    },
    "math": {
        "All Lowercase": "LaTeX is case-sensitive (\\Delta vs \\delta)",
        "All Uppercase": "LaTeX is case-sensitive",
        "No Commas": "maths needs commas in tuples, intervals and numerals",
        "JSON Format": "conflicts with the required \\boxed{} final answer",
    },
    "evidence": {
        # Evidence answers are short extracted spans; a large minimum length
        # forces padding, which the answer-F1 verifier then penalises.
        "Number Paragraphs": "an extracted span is not multi-paragraph",
        "Multiple Sections": "an extracted span is not sectioned",
    },
    "language": {},   # script issues are handled separately by R10
}

# Numeric bounds that make an otherwise-compatible constraint unsatisfiable.
# Checked against the instance's own verifier_args.
MIN_WORDS_FOR_REASONING = 120   # math/code need room to show work
MAX_WORDS_FOR_EVIDENCE = 80     # an extracted span must not be padded out


def constraint_ok_for_task(task: Optional[str], inst: Dict[str, Any]) -> Tuple[bool, str]:
    """Is this constraint instance jointly satisfiable with this task type?"""
    ct = inst["constraint_type"]
    a = inst.get("verifier_args") or {}
    if task:
        bad = TASK_CONSTRAINT_EXCLUDE.get(task, {})
        if ct in bad:
            return False, f"{task}+{ct}: {bad[ct]}"
    n, q = a.get("N"), (a.get("quantifier") or "").lower()
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    if n is not None and ct == "Number Words":
        if task in ("math", "code") and ("most" in q or "less" in q or "fewer" in q) \
                and n < MIN_WORDS_FOR_REASONING:
            return False, (f"{task}+at most {n} words: too tight to show working "
                           f"and still state an answer")
        if task == "evidence" and ("least" in q or "minimum" in q or "more" in q) \
                and n > MAX_WORDS_FOR_EVIDENCE:
            return False, (f"evidence+at least {n} words: forces padding a short "
                           f"extracted span, which answer-F1 then penalises")
    if n is not None and task == "evidence" and ct in ("Number Bullets",
                                                       "Number Sentences") and n > 4:
        return False, f"evidence+{ct} N={n}: a short span cannot be split that far"
    return True, "ok"


def injectable_types(has_language: bool) -> List[str]:
    """Constraint types available for a composite, given whether it has a language."""
    out = []
    for ct in sorted(INJECTABLE):
        if has_language:
            fn = FUNC_NAME_BY_TYPE.get(ct)
            if fn in LANGUAGE_INCOMPATIBLE:
                continue
        out.append(ct)
    return out


FUNC_NAME_BY_TYPE: Dict[str, str] = {
    "Number Words": "validate_word_constraint",
    "Number Sentences": "verify_sentence_constraint",
    "Number Paragraphs": "verify_paragraph_count",
    "Number Bullets": "verify_bullet_points",
    "Minimum Number Highlighted Section": "validate_highlighted_sections",
    "Multiple Sections": "validate_sections",
    "Keyword Frequency": "verify_keyword_frequency",
    "Letter Frequency": "verify_letter_frequency",
    "Forbidden Words": "validate_forbidden_words",
    "Include Keywords": "verify_keywords",
    "Frequency of All-capital Words": "validate_frequency_capital_words",
    "JSON Format": "validate_json_format",
    "Quotation": "validate_quotation",
    "Title": "validate_title",
    "No Commas": "validate_no_commas",
    "All Uppercase": "validate_uppercase",
    "All Lowercase": "validate_lowercase",
    "Two Responses": "validate_two_responses",
    "Postscript": "verify_postscript",
    "End Checker": "validate_end",
}


def skills_from_constraints(constraints: Iterable[Dict[str, Any]]) -> List[str]:
    """The distinct IF skills a prompt's constraints actually exercise."""
    out: List[str] = []
    for c in constraints or []:
        skill = CONSTRAINT_SKILL.get(c.get("constraint_type", ""))
        if skill and skill not in out:
            out.append(skill)
    return out


def compatible(a: str, b: str) -> bool:
    return not any({a, b} == pair for pair in CONFLICTS)


def _cap(inst: Dict[str, Any]) -> Dict[str, Any]:
    ct = inst["constraint_type"]
    rng = N_CAPS.get(ct)
    args = dict(inst.get("verifier_args") or {})
    if rng and args.get("N") is not None:
        lo, hi = rng
        try:
            args["N"] = max(lo, min(hi, int(args["N"])))
        except (TypeError, ValueError):
            args["N"] = lo
    inst = dict(inst)
    inst["verifier_args"] = args
    return inst


def load_bank(seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """Injectable constraint instances, grouped by constraint_type."""
    bank: Dict[str, List[Dict[str, Any]]] = {}
    for skill in IF_SKILLS:
        path = PROBES / f"{skill}.jsonl"
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            d = json.loads(line)
            ct = d.get("constraint_type")
            if ct not in INJECTABLE:
                continue
            bank.setdefault(ct, []).append(fill_missing_args(_cap({
                "constraint_type": ct,
                "skill": CONSTRAINT_SKILL[ct],
                "constraint": d.get("constraint", ""),
                "verifier_args": d.get("verifier_args") or {},
                "origin_probe_id": d.get("probe_id"),
            })))
    rng = random.Random(seed)
    for ct in bank:
        rng.shuffle(bank[ct])
    return bank


def render(inst: Dict[str, Any]) -> str:
    """Natural-language instruction text for an instance.

    The probe `constraint` string is a template with {placeholders}; fill them
    from verifier_args so the model is told the actual numbers it is graded on.
    """
    a = inst.get("verifier_args") or {}
    text = inst.get("constraint") or inst["constraint_type"]

    # RLVR-IFeval templates spell some placeholders with spaces ("{end phrase}")
    # and some with underscores, so both spellings are registered. A leftover
    # "{...}" in a rendered prompt is a silent bug: the model is then told to
    # satisfy a literal brace while the verifier grades the real argument.
    fw = a.get("forbidden_words") or []
    kl = a.get("keyword_list") or []
    subs = {
        "N": a.get("N"), "n": a.get("N"), "i": a.get("i"),
        "word": a.get("word"), "letter": a.get("letter"),
        "quantifier": a.get("quantifier"),
        "first_word": a.get("first_word"),
        "end_phrase": a.get("end_phrase"),
        "end phrase": a.get("end_phrase"),
        "postscript marker": a.get("postscript_marker"),
        "postscript_marker": a.get("postscript_marker"),
        "section_splitter": a.get("section_splitter"),
        "section splitter": a.get("section_splitter"),
        "forbidden_words": ", ".join(str(w) for w in fw) if fw else None,
        "forbidden words": ", ".join(str(w) for w in fw) if fw else None,
    }
    for idx, kw in enumerate(kl or fw, start=1):
        subs[f"keyword{idx}"] = kw
    if kl:
        subs["keywords"] = ", ".join(str(k) for k in kl)
    for key, val in subs.items():
        if val is not None:
            text = text.replace("{" + key + "}", str(val))

    # These templates offer every quantifier at once ("at least / around / at
    # most N words"); keep only the one the verifier will actually enforce.
    q = (a.get("quantifier") or "").strip()
    if "at least / around / at most" in text:
        text = text.replace("at least / around / at most", q or "exactly")
    return text.strip()


DEFAULT_SPLITTER = "SECTION"


def fill_missing_args(inst: Dict[str, Any]) -> Dict[str, Any]:
    """Supply arguments RLVR-IFeval left empty, so nothing renders as a brace.

    Only `section_splitter` is ever absent in the injectable subset; it is set
    on both the instance and its verifier_args so prompt and grader agree.
    """
    args = dict(inst.get("verifier_args") or {})
    if inst["constraint_type"] == "Multiple Sections" and not args.get("section_splitter"):
        args["section_splitter"] = DEFAULT_SPLITTER
    inst = dict(inst)
    inst["verifier_args"] = args
    return inst


if __name__ == "__main__":
    bank = load_bank()
    total = sum(len(v) for v in bank.values())
    print(f"injectable constraint types: {len(bank)}  instances: {total:,}")
    by_skill: Dict[str, int] = {}
    for ct, items in bank.items():
        by_skill[CONSTRAINT_SKILL[ct]] = by_skill.get(CONSTRAINT_SKILL[ct], 0) + len(items)
    print("by skill:", by_skill)
    print(f"excluded types: {len(EXCLUDED)}")
    for ct, why in EXCLUDED.items():
        print(f"   {ct}: {why}")
    print("\nrendered samples:")
    for ct in list(bank)[:6]:
        inst = bank[ct][0]
        print(f"   [{inst['skill']}/{ct}] {render(inst)[:110]}")
    print("\ntaxonomy check:")
    demo = [bank["JSON Format"][0], bank["Postscript"][0]]
    print("   skills_from_constraints(JSON Format + Postscript) ->",
          skills_from_constraints(demo))
    assert skills_from_constraints(demo) == ["Format", "Affix"]
    assert not compatible("All Uppercase", "All Lowercase")
    assert compatible("JSON Format", "Include Keywords")
    print("   OK")
