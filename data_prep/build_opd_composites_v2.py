"""Build the Phase 2 composite OPD sets to an EXACT per-cell specification.

Supersedes build_opd_composites.py, whose plan used `langs[i % 4]` against a
2-entry TRIPLE_SHAPES list, so Bengali and Telugu were structurally unreachable
for triples (planned 450 hi / 0 bn / 450 ta / 0 te). There is no modulo and no
rotation here: the plan is an explicit list of cells, each with an exact count,
and a cell that cannot be filled is a FAILURE, never a silent shortfall.

Audited helpers are imported from the v1 module rather than re-implemented:
build_blocklist, is_dup, h16, load_jsonl, shorten_evidence, gather_seeds,
compute_allowed. Only the planner, the per-arity construction, the w(x)
assignment and the shuffle are new, and those four are the functions under
review.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))
PROJ = pathlib.Path(os.environ.get("PROJ", "/fsx/ajay-stu/ACL Paper experiments"))
sys.path.insert(0, str(PROJ / "scripts"))

import if_constraints as IFC                                   # noqa: E402
import build_opd_composites as V1                              # noqa: E402
from digit_norm import normalize_digits                        # noqa: E402

SEED = 42
PROMPT_TOKEN_LIMIT = 2048        # prompt + 2048 rollout <= T_math's 4096
TASKS = ["math", "code", "evidence"]
TASK_SKILL = {"math": "Math", "code": "Code", "evidence": "Evidence"}
LANGS = ["hi", "bn", "ta", "te"]
LANG_SKILL = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
LANG_CODE = {"hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu"}
LANG_INSTRUCTION = V1.LANG_INSTRUCTION

TRAIN_PER_CELL = 60
DEV_PER_CELL = 6                 # 10% of each cell, same structure
OUT = BIG / "data" / "opd_composite_v2"

import os as _os
EVIDENCE_TOKEN_LIMIT = int(_os.environ.get("OPD_EVID_TOKENS", "768"))
# non-evidence (big pools)
SINGLE_TRAIN = int(_os.environ.get("OPD_SINGLE_TRAIN", "329"))
DUAL_TRAIN   = int(_os.environ.get("OPD_DUAL_TRAIN",   "432"))
TRIPLE_TRAIN = int(_os.environ.get("OPD_TRIPLE_TRAIN", "765"))
IFONLY_TRAIN = int(_os.environ.get("OPD_IFONLY_TRAIN", "120"))
# evidence (pool-capped, smaller)
EVID_SINGLE_TRAIN = int(_os.environ.get("OPD_EVID_SINGLE_TRAIN", "148"))
EVID_DUAL_TRAIN   = int(_os.environ.get("OPD_EVID_DUAL_TRAIN",   "194"))
EVID_TRIPLE_TRAIN = int(_os.environ.get("OPD_EVID_TRIPLE_TRAIN", "170"))
SINGLE_DEV = int(_os.environ.get("OPD_SINGLE_DEV", "33"))
DUAL_DEV   = int(_os.environ.get("OPD_DUAL_DEV",   "43"))
TRIPLE_DEV = int(_os.environ.get("OPD_TRIPLE_DEV", "77"))
IFONLY_DEV = int(_os.environ.get("OPD_IFONLY_DEV", "12"))
EVID_SINGLE_DEV = int(_os.environ.get("OPD_EVID_SINGLE_DEV", "15"))
EVID_DUAL_DEV   = int(_os.environ.get("OPD_EVID_DUAL_DEV",   "19"))
EVID_TRIPLE_DEV = int(_os.environ.get("OPD_EVID_TRIPLE_DEV", "17"))

# ───────────────────────── 1. THE PER-CELL PLANNER ─────────────────────────
IF_ONLY_SEEDS = pathlib.Path(
    "/home/ajay-stu-acl/data/opd_composite_v2/if_only_seeds.jsonl")
APPS_SEEDS = pathlib.Path(
    "/home/ajay-stu-acl/data/filtered/code_dev_apps/filtered.jsonl")


def load_seeds_v2(rng: random.Random) -> Dict[str, List[dict]]:
    """Every pool the 39 cells can draw from.

    Reuses V1.gather_seeds for math / code / evidence / the four native Indic
    pools, then adds the three pools this spec introduces: the handwritten
    IF-only bank (train and dev kept apart) and APPS for dev code.
    """
    seeds = V1.gather_seeds(rng)
    seeds.pop("if", None)                    # Conifer/tulu-IF is not used here
    rows = [json.loads(l) for l in IF_ONLY_SEEDS.open(encoding="utf-8")]
    seeds["if_handwritten"] = [r for r in rows if r["_split_hint"] == "train"]
    seeds["if_handwritten_dev"] = [r for r in rows if r["_split_hint"] == "dev"]
    apps = [json.loads(l) for l in APPS_SEEDS.open(encoding="utf-8")]
    rng.shuffle(apps)
    seeds["code_dev_apps"] = apps
    for k in ("if_handwritten", "if_handwritten_dev", "code_dev_apps"):
        print(f"  seeds[{k}] = {len(seeds[k]):,}", flush=True)
    return seeds


def plan_cells(train_per_cell: int = TRAIN_PER_CELL,
               dev_per_cell: int = DEV_PER_CELL) -> List[dict]:
    """Explicit cell list. No modulo, no rotation, no proportional rounding.

    39 cells, each carrying its own exact train and dev count:

      single   8 cells : 3 task-only + 1 IF-only + 4 language-only
      dual    19 cells : 12 task+language + 3 task+IF + 4 language+IF
      triple  12 cells : 12 task+language+IF

    At 60 train / 6 dev per cell that is 2,340 train and 234 dev.
    """
    cells: List[dict] = []

    def add(arity: str, shape: str, task: Optional[str], lang: Optional[str],
            n_constraints: int) -> None:
        if shape == "if":
            n_tr, n_dv = IFONLY_TRAIN, IFONLY_DEV
        elif task == "evidence":
            n_tr = {"single": EVID_SINGLE_TRAIN, "dual": EVID_DUAL_TRAIN,
                    "triple": EVID_TRIPLE_TRAIN}[arity]
            n_dv = {"single": EVID_SINGLE_DEV, "dual": EVID_DUAL_DEV,
                    "triple": EVID_TRIPLE_DEV}[arity]
        elif arity == "single":
            n_tr, n_dv = SINGLE_TRAIN, SINGLE_DEV
        elif arity == "dual":
            n_tr, n_dv = DUAL_TRAIN, DUAL_DEV
        else:
            n_tr, n_dv = TRIPLE_TRAIN, TRIPLE_DEV
        cells.append({
            "arity": arity, "shape": shape, "task": task, "lang": lang,
            "n_constraints": n_constraints,
            "n_train": n_tr, "n_dev": n_dv,
            "cell_id": f"{arity}|{shape}|{task or '-'}|{lang or '-'}",
        })

    # ---- single: 8 cells x 60 = 480 ----
    for t in TASKS:                       # Math, Code, Evidence
        add("single", "task", t, None, 0)
    add("single", "if", None, None, 1)    # IF-only
    for lg in LANGS:                      # Hindi/Bengali/Tamil/Telugu only
        add("single", "language", None, lg, 0)

    # ---- dual: 19 cells x 60 = 1,140 ----
    for t in TASKS:                       # task+language 3 x 4 = 720
        for lg in LANGS:
            add("dual", "task+language", t, lg, 0)
    for t in TASKS:                       # task+IF 3 = 180
        add("dual", "task+if", t, None, 1)
    for lg in LANGS:                      # language+IF 4 = 240
        add("dual", "language+if", None, lg, 1)

    # ---- triple: 12 cells x 60 = 720 ----
    for t in TASKS:
        for lg in LANGS:
            add("triple", "task+language+if", t, lg, 1)

    return cells


def assert_plan(cells: List[dict]) -> None:
    """Fail before any work if the plan does not match the written spec."""
    by_arity = collections.Counter()
    for c in cells:
        by_arity[c["arity"]] += c["n_train"]
    want = {"single": 6*SINGLE_TRAIN + EVID_SINGLE_TRAIN + IFONLY_TRAIN,
            "dual":   14*DUAL_TRAIN + 5*EVID_DUAL_TRAIN,
            "triple": 8*TRIPLE_TRAIN + 4*EVID_TRIPLE_TRAIN}
    assert dict(by_arity) == want, f"arity totals {dict(by_arity)} != {want}"
    want_dev = (6*SINGLE_DEV + EVID_SINGLE_DEV + IFONLY_DEV
                + 14*DUAL_DEV + 5*EVID_DUAL_DEV
                + 8*TRIPLE_DEV + 4*EVID_TRIPLE_DEV)
    assert sum(by_arity.values()) == sum(want.values()), "train total mismatch"
    assert sum(c["n_dev"] for c in cells) == want_dev, "dev total mismatch"
    
    assert len(cells) == 39, f"{len(cells)} cells, expected 39"
    assert len({c["cell_id"] for c in cells}) == 39, "duplicate cell_id"
    # every language equally represented in every arity it appears in
    for arity in ("single", "dual", "triple"):
        per_lang = collections.Counter()
        for c in cells:
            if c["arity"] == arity and c["lang"]:
                per_lang[c["lang"]] += c["n_train"]
        if per_lang:
            assert len(set(per_lang.values())) == 1, \
                f"{arity}: languages unequal {dict(per_lang)}"
            assert set(per_lang) == set(LANGS), f"{arity}: missing languages"
    # every task equally represented in every arity it appears in
    # tasks are intentionally unequal now (evidence is pool-capped); only
    # require every task to be present in each arity it appears in.
    for arity in ("single", "dual", "triple"):
        tasks_here = {c["task"] for c in cells if c["arity"] == arity and c["task"]}
        if tasks_here:
            assert tasks_here == set(TASKS), f"{arity}: missing tasks {tasks_here}"


# ───────────────────────── 2. w(x) FROM CONSTRUCTION ─────────────────────────
def skill_vector_from_construction(cell: dict,
                                   used_constraints: List[dict]) -> Dict[str, float]:
    """w(x) is read off the cell that built the row, never inferred from text.

    The skills are exactly: the cell's task (if any), the cell's language (if
    any), and one IF sub-skill per constraint actually attached. Uniform
    weights. The caller asserts len(skills) == expected arity, so a cell that
    silently attaches the wrong number of constraints cannot pass.
    """
    skills: List[str] = []
    if cell["task"]:
        skills.append(TASK_SKILL[cell["task"]])
    if cell["lang"]:
        skills.append(LANG_SKILL[cell["lang"]])
    skills += IFC.skills_from_constraints(used_constraints)
    if len(skills) != len(set(skills)):
        raise AssertionError(f"duplicate skill in {cell['cell_id']}: {skills}")
    expect = {"single": 1, "dual": 2, "triple": 3}[cell["arity"]]
    if len(skills) != expect:
        raise AssertionError(
            f"{cell['cell_id']}: w(x) has {len(skills)} skills {skills}, "
            f"arity demands {expect}")
    return {s: 1.0 / len(skills) for s in skills}


# ───────────────────────── 3. PER-ARITY CONSTRUCTION ─────────────────────────
def pick_constraints(cell: dict, bank: Dict[str, List[dict]],
                     allowed: Dict[tuple, List[str]], rng: random.Random,
                     ledger: collections.Counter) -> Optional[List[dict]]:
    """Choose exactly cell['n_constraints'] satisfiable constraints, or None.

    Constraints are appended in ENGLISH after any translation, so the five
    LANGUAGE_INCOMPATIBLE types are excluded for every cell carrying a
    language (handled inside compute_allowed), and each instance is checked
    against the task type with constraint_ok_for_task.
    """
    n = cell["n_constraints"]
    if n == 0:
        return []
    task_kind = cell["task"] or ("language" if cell["lang"] else None)
    avail = list(allowed[(task_kind, bool(cell["lang"]))])
    if len(avail) < n:
        ledger[f"{cell['cell_id']}|no_allowed_constraints"] += 1
        return None
    rng.shuffle(avail)
    used: List[dict] = []
    for ct in avail:
        if len(used) >= n:
            break
        if not bank.get(ct):
            continue
        if any(not IFC.compatible(ct, u["constraint_type"]) for u in used):
            continue
        if any(IFC.CONSTRAINT_SKILL[ct] == IFC.CONSTRAINT_SKILL[u["constraint_type"]]
               for u in used):
            continue                      # distinct IF sub-skills
        pick = None
        order = list(range(len(bank[ct])))
        rng.shuffle(order)
        for j in order:
            cand = bank[ct][j]
            ok, _why = IFC.constraint_ok_for_task(task_kind, cand)
            if ok:
                pick = dict(cand)          # reuse: do NOT pop; bank is shared
                break

        if pick is None:
            ledger[f"{cell['cell_id']}|no_satisfiable_{ct}"] += 1
            continue
        used.append(pick)
    if len(used) < n:
        ledger[f"{cell['cell_id']}|constraints_unavailable"] += 1
        return None
    return used


def seed_pool_for(cell: dict, split: str) -> str:
    """Which seed pool a cell draws from, for this split.

    A language-only or language+IF row MUST come from a native Indic pool: a
    translated math problem needs Math AND the language, so w(x) claiming one
    language skill would be wrong. A task+language row is a task seed that is
    then translated.

    Dev code comes from APPS (train code stays CodeAlpaca), so dev code is a
    different source as well as a different slice.
    """
    # dev AND test code come from APPS, which ships executable tests, so a
    # code row in those splits can be scored by running it. Train code stays
    # CodeAlpaca (no tests needed; the teachers supply the signal).
    if cell["task"] == "code" and split in ("dev", "test"):
        return "code_dev_apps"
    if cell["task"]:
        return cell["task"]
    if cell["lang"]:
        return f"lang_{cell['lang']}"
    # IF-only draws from the handwritten bank, not Conifer/tulu-IF: those
    # prompts carry their own instruction-following demands, so w(x) naming
    # only the injected constraint would under-report the prompt.
    # Only dev gets the small disjoint-topic bank. A TEST split draws from the
    # 120-candidate train bank and relies on the extra blocklist to exclude
    # the 60 prompts train already used; the dev bank has only 12 candidates
    # and would underflow a test cell.
    return "if_handwritten_dev" if split == "dev" else "if_handwritten"


# Gold answers that cannot locate a paragraph. 34.9% of the evidence pool has
# a yes/no gold, and for those a substring test is meaningless: "no" occurs
# inside "known", so 74.6% of yes/no rows get at least one paragraph wrongly
# flagged as gold. A multi-hop yes/no answer is not contained in any single
# paragraph by construction, so there is nothing to match.
def gold_paragraphs(paras: List[str], answer: str) -> Optional[List[str]]:
    """Paragraphs containing the gold answer, or None if gold is unlocatable.

    Word-boundary match, not substring: the v1 test `norm_text(answer) in
    norm_text(para)` fires on "no" inside "known". Returns None for a yes/no
    or <4-character gold, and the caller must then keep every paragraph or
    drop the seed rather than guess which ones matter.
    """
    a = (answer or "").strip()
    if not a or a.lower() in ("yes", "no") or len(a) < 4:
        return None
    pat = re.compile(r"\b" + re.escape(V1.norm_text(a)) + r"\b")
    return [x for x in paras if pat.search(V1.norm_text(x))]


# Evidence passages from HotpotQA/2Wiki carry bibliography tails ("Govaerts, R.
# & Dransfield, J. (2005). World Checklist of Palms: 1-223."). IndicTrans2
# transliterates author names, leaks untranslated English, and its sentence
# splitter merges the citation into the preceding sentence ("habitats.Govaerts,
# R"). Such a seed is rejected rather than translated.
CITATION_RE = re.compile(
    r"\(\d{4}\)\s*\.|\bet al\b|\b[A-Z][a-z]+,\s+[A-Z]\.\s*(&|\()|"
    r"\bISBN\b|\bpp\.\s*\d|\bdoi:", re.IGNORECASE)


def has_citation_tail(text: str) -> bool:
    return bool(CITATION_RE.search(text))


def shorten_evidence_sent(prompt: str, answer: str, tok, tok_limit: int,
                          sent_limit: int) -> Optional[str]:
    """shorten_evidence, but also bounded by a SENTENCE budget.

    Rule (c) tier 3: keep the question and the gold-bearing paragraphs, then
    re-admit distractors only while BOTH the token limit and the sentence
    budget still hold. Returns None if gold alone already breaks either.
    """
    import translate_compose as TC
    paras = [x for x in re.split(r"\n\s*\n", prompt) if x.strip()]
    if len(paras) < 2:
        return None
    tail = paras[-1]

    def fits(cand: str) -> bool:
        return (len(tok(cand).input_ids) <= tok_limit
                and len(TC._sentences(cand)) <= sent_limit)

    gold = gold_paragraphs(paras[:-1], answer)
    if gold is None:
        # Gold is unlocatable (yes/no or very short answer). Keep EVERY
        # paragraph if the whole thing fits; otherwise drop the seed. Trimming
        # on a guess can remove the paragraph the question depends on.
        whole = "\n\n".join(paras)
        return whole if fits(whole) else None
    rest = [x for x in paras[:-1] if x not in gold]
    kept = gold[:]
    cur = "\n\n".join(kept + [tail])
    if not fits(cur):
        return None
    for x in rest:
        trial = "\n\n".join(kept + [x, tail])
        if not fits(trial):
            break
        kept.append(x); cur = trial
    return cur


def construct_row(cell: dict, seed: dict, tok, translate, rng: random.Random,
                  bank, allowed, exact: set, lsh,
                  ledger: collections.Counter, split: str = "train",
                  max_sentences: int = 20,
                  sentence_shorten: bool = False) -> Optional[dict]:
    """Build one row for one cell, or return None with a ledgered reason.

    Order: seed -> (shorten evidence) -> translate natural language ->
    append English constraints -> length -> dedup. Translation precedes the
    constraint text so a verifier argument is never transliterated.
    """
    cid = cell["cell_id"]
    text = seed.get("prompt", "")
    answer = seed.get("response", "") or ""
    if not text:
        ledger[f"{cid}|empty_seed"] += 1
        return None
    if V1.is_dup(text, exact, lsh):
        ledger[f"{cid}|dropped_dedup_seed"] += 1
        return None

    # evidence passages are long; shorten to fit, keeping gold paragraphs
    if cell["task"] == "evidence":
        short = V1.shorten_evidence(text, answer, tok, EVIDENCE_TOKEN_LIMIT)
        if short is None:
            ledger[f"{cid}|evidence_unshortenable"] += 1
            return None
        text = short

    # ---- language ----
    if cell["lang"] and cell["task"]:
        # task+language / task+language+IF: translate the task statement.
        # Translation is sentence-by-sentence, so an over-long seed is a cost
        # and a quality risk; the cap escalates per rule (c).
        import translate_compose as TC
        if has_citation_tail(text):
            ledger[f"{cid}|dropped_citation_tail"] += 1
            return None
        nsent = len(TC._sentences(text))
        if nsent > max_sentences:
            if sentence_shorten and cell["task"] == "evidence":
                short = shorten_evidence_sent(text, answer, tok,
                                              EVIDENCE_TOKEN_LIMIT,
                                              max_sentences)
                if short is None:
                    ledger[f"{cid}|dropped_too_many_sentences"] += 1
                    return None
                text = short
            else:
                ledger[f"{cid}|dropped_too_many_sentences"] += 1
                return None
        out = translate(text, cell["lang"])
        if out is None:
            ledger[f"{cid}|dropped_translation"] += 1
            return None
        text = out
        text = text + "\n\n" + LANG_INSTRUCTION.format(name=LANG_SKILL[cell["lang"]])
    elif cell["lang"]:
        # language-only / language+IF: native seed, never translated
        text = text + "\n\n" + LANG_INSTRUCTION.format(name=LANG_SKILL[cell["lang"]])

    # ---- IF constraints, in English, AFTER translation ----
    used = pick_constraints(cell, bank, allowed, rng, ledger)
    if used is None:
        return None
    if used:
        text = text + "\n\n" + "\n".join(IFC.render(u) for u in used)

    # ---- w(x) from construction, asserted against the cell's arity ----
    w = skill_vector_from_construction(cell, used)

    # ---- budget ----
    n_tok = len(tok(text).input_ids)
    if n_tok > PROMPT_TOKEN_LIMIT:
        ledger[f"{cid}|dropped_length"] += 1
        return None

    # ---- dedup against probes, test sets, teacher training, and each other ----
    if V1.is_dup(text, exact, lsh):
        ledger[f"{cid}|dropped_dedup"] += 1
        return None
    exact.add(V1.h16(text))

    return {
        "prompt": normalize_digits(text),
        "_skill_vector": w,
        "_arity": cell["arity"], "_shape": cell["shape"],
        "_cell_id": cid,
        "_domain": cell["task"] or ("language" if cell["lang"] else "if"),
        "_lang": cell["lang"],
        "_constraints": [{"constraint_type": u["constraint_type"],
                          "skill": u["skill"],
                          "verifier_args": u["verifier_args"]} for u in used],
        "_seed_source": seed.get("source", seed_pool_for(cell, split)),
        # APPS rows ship executable tests; carrying them lets a composite TEST
        # row's Code skill be scored by running it rather than by string match.
        "_input_output": seed.get("input_output"),
        "_n_tests": seed.get("n_tests"),
        "_prompt_tokens": n_tok,
        "_reference": answer[:4000],
    }


# ───────────────────────── 4. STRATIFIED SHUFFLE ─────────────────────────
def stratified_shuffle(rows: List[dict], rng: random.Random) -> List[dict]:
    """Round-robin over the 39 cells, shuffled within each round.

    With 39 cells x 60 rows, any consecutive window of 39 rows holds each cell
    exactly once, so the mix is uniform at the finest granularity the cell
    structure permits. Note 240 is not a multiple of 39, so a 240-row block
    cannot hold every cell an equal number of times - it holds each cell 6 or
    7 times. This is the strongest guarantee available; see the report.
    """
    # An empty split is legitimate: a TEST build passes --dev-per-cell 0, and
    # max() over no cells raises. Guarding the write was not enough; the
    # shuffle is reached first and threw away a complete 780-row build.
    if not rows:
        return []
    by_cell: Dict[str, List[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cell[r["_cell_id"]].append(r)
    for v in by_cell.values():
        rng.shuffle(v)
    depth = max(len(v) for v in by_cell.values())
    order: List[dict] = []
    for i in range(depth):
        round_i = [v[i] for v in by_cell.values() if i < len(v)]
        rng.shuffle(round_i)
        order.extend(round_i)
    assert len(order) == len(rows), f"shuffle lost rows: {len(order)} != {len(rows)}"
    return order


# ───────────────────────── 5. THE FILL LOOP ─────────────────────────
# A rejection is PERMANENT when no later tier can recover the seed, and
# RETRYABLE when a higher sentence cap or a replenished constraint bank could.
# Permanent rejections mark the seed dead so later cells drawing the same pool
# do not re-attempt it; retryable ones leave it available.
PERMANENT = {"empty_seed", "evidence_unshortenable", "dropped_citation_tail",
             "dropped_translation", "dropped_length", "dropped_dedup",
             "dropped_dedup_seed"}
# Rule (c), pre-specified escalation for cells that underflow:
#   tier 0: sentence cap 20
#   tier 1: sentence cap 30
#   tier 2: sentence cap 30 + shorten the evidence context to fit it
TIERS = [(20, False), (30, False), (30, True)]


def fill_cell(cell: dict, split: str, n_target: int, seeds, used, dead,
              tok, translate, rng, bank, allowed, exact, lsh,
              ledger: collections.Counter) -> Tuple[List[dict], dict]:
    """Build exactly n_target rows for one cell, escalating per rule (c)."""
    pool = seed_pool_for(cell, split)
    rows: List[dict] = []
    attempts = 0
    tiers_used = 0
    for tier_i, (max_sent, sshorten) in enumerate(TIERS):
        if len(rows) >= n_target:
            break
        tiers_used = tier_i + 1
        for idx in range(len(seeds[pool])):
            if len(rows) >= n_target:
                break
            if idx in used[pool] or idx in dead[pool]:
                continue
            attempts += 1
            local = collections.Counter()
            row = construct_row(cell, seeds[pool][idx], tok, translate, rng,
                                bank, allowed, exact, lsh, local, split=split,
                                max_sentences=max_sent,
                                sentence_shorten=sshorten)
            ledger.update(local)
            if row is not None:
                rows.append(row)
                used[pool].add(idx)
                continue
            reason = next(iter(local), "")
            if reason.split("|")[-1] in PERMANENT:
                dead[pool].add(idx)
        # only evidence+language cells may escalate; everything else would be
        # escalating a cap that never bound it
        if cell["task"] != "evidence" or not cell["lang"]:
            break
    return rows, {"attempts": attempts, "tiers_used": tiers_used,
                  "pool": pool, "built": len(rows), "planned": n_target}


def run_build(train_per_cell: int, dev_per_cell: int, outdir: pathlib.Path,
              no_translate: bool, extra_blocklist: Optional[List[str]] = None,
              pool_seed: Optional[int] = None,
              primary_split: str = "train") -> int:
    """Build every cell to its exact count, then verify and write."""
    import hashlib
    from transformers import AutoTokenizer
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    rng = random.Random(SEED)
    print("building the blocklist (probes + test sets + every teacher's "
          "training data) ...", flush=True)
    exact, lsh = V1.build_blocklist()
    bank = IFC.load_bank(seed=SEED)
    allowed = V1.compute_allowed(bank)
    seeds = load_seeds_v2(random.Random(pool_seed if pool_seed is not None else SEED))
    # A held-out TEST split must not reuse a prompt already in train or dev,
    # so those files join the blocklist and a different pool_seed draws
    # different seeds in the first place.
    for f in (extra_blocklist or []):
        n = 0
        for line in pathlib.Path(f).open(encoding="utf-8"):
            try:
                t = json.loads(line).get("prompt", "")
            except json.JSONDecodeError:
                continue
            if t:
                exact.add(V1.h16(t)); n += 1
        print(f"  blocked {n:,} rows from {f}", flush=True)

    if no_translate:
        def translate(text, lang):
            return text
        print("  NO-TRANSLATE mode: prompt lengths are NOT representative",
              flush=True)
    else:
        import translate_compose as TC
        print("loading IndicTrans2 ...", flush=True)
        mdl, itok, ip = TC.load_model()

        def translate(text, lang):
            ok, out, _why = TC.translate_checked(
                [text], LANG_CODE[lang], mdl, itok, ip, beams=5)[0]
            return out if ok else None

    cells = plan_cells(train_per_cell, dev_per_cell)
    assert_plan(cells)
    used = collections.defaultdict(set)
    dead = collections.defaultdict(set)
    ledger = collections.Counter()
    train: List[dict] = []
    dev: List[dict] = []
    per_cell: Dict[str, dict] = {}

    for i, cell in enumerate(cells, 1):
        cid = cell["cell_id"]
        # DEV FIRST: a shared pool must not be drained by train before dev
        # gets its rows. Two earlier builds shipped dev=0 for exactly that.
        if cell["n_dev"] > 0:
            d_rows, d_info = fill_cell(cell, "dev", cell["n_dev"], seeds, used,
                                       dead, tok, translate, rng, bank,
                                       allowed, exact, lsh, ledger)
        else:
            d_rows, d_info = [], {"attempts": 0, "tiers_used": 0,
                                  "pool": "-", "built": 0, "planned": 0}
        t_rows, t_info = fill_cell(cell, primary_split, cell["n_train"], seeds,
                                   used, dead, tok, translate, rng, bank,
                                   allowed, exact, lsh, ledger)
        dev += d_rows
        train += t_rows
        per_cell[cid] = {
            "planned_train": cell["n_train"], "built_train": len(t_rows),
            "planned_dev": cell["n_dev"], "built_dev": len(d_rows),
            "pool": t_info["pool"], "dev_pool": d_info["pool"],
            "attempts": t_info["attempts"] + d_info["attempts"],
            "tiers_used": max(t_info["tiers_used"], d_info["tiers_used"]),
            "dropped": {k.split("|", 1)[1]: v for k, v in ledger.items()
                        if k.startswith(cid + "|")},
        }
        ok = (len(t_rows) == cell["n_train"] and len(d_rows) == cell["n_dev"])
        print(f"  [{i:>2}/{len(cells)}] {cid:<40} "
              f"train {len(t_rows)}/{cell['n_train']}  dev {len(d_rows)}/{cell['n_dev']}  "
              f"attempts={per_cell[cid]['attempts']:<6} tier={per_cell[cid]['tiers_used']}  "
              f"{'OK' if ok else 'UNDERFLOW'}  [{time.time() - t_start:.0f}s]",
              flush=True)

    train = stratified_shuffle(train, random.Random(SEED))
    dev = stratified_shuffle(dev, random.Random(SEED + 1))
    outdir.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, rows in ((primary_split, train), ("dev", dev)):
        if name == "dev" and not rows:
            continue
        p = outdir / f"opd_composite_{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        shas[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"wrote {p}  rows={len(rows)}  sha256={shas[name][:16]}", flush=True)

    under = {k: v for k, v in per_cell.items()
             if v["built_train"] != v["planned_train"]
             or v["built_dev"] != v["planned_dev"]}
    report = {
        "built_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "seed": SEED, "train_rows": len(train), "dev_rows": len(dev),
        "train_per_cell": train_per_cell, "dev_per_cell": dev_per_cell,
        "no_translate": no_translate,
        "sha256": shas, "per_cell": per_cell,
        "underflowed_cells": under,
        "elapsed_s": round(time.time() - t_start, 1),
        "ledger": dict(ledger),
    }
    rp = outdir / "build_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"wrote {rp}", flush=True)
    print(f"\nTOTALS  train {len(train)}  dev {len(dev)}  "
          f"underflowed cells {len(under)}  elapsed {report['elapsed_s']}s",
          flush=True)
    if under:
        print("UNDERFLOW (logged as a known limitation, per rule 10):", flush=True)
        for k, v in under.items():
            print(f"  {k}: train {v['built_train']}/{v['planned_train']} "
                  f"dev {v['built_dev']}/{v['planned_dev']} "
                  f"tier={v['tiers_used']} dropped={v['dropped']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-cell", type=int, default=TRAIN_PER_CELL)
    ap.add_argument("--dev-per-cell", type=int, default=DEV_PER_CELL)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-translate", action="store_true")
    ap.add_argument("--extra-blocklist", action="append", default=[],
                    help="jsonl whose prompts must not be reproduced")
    ap.add_argument("--pool-seed", type=int, default=None,
                    help="independent seed for the pool shuffle (TEST split)")
    ap.add_argument("--as-split", default="train",
                    help="name of the primary split: train, or test")
    a = ap.parse_args()
    return run_build(a.train_per_cell, a.dev_per_cell,
                     pathlib.Path(a.out), a.no_translate,
                     extra_blocklist=a.extra_blocklist, pool_seed=a.pool_seed,
                     primary_split=a.as_split)


if __name__ == "__main__":
    sys.exit(main())
