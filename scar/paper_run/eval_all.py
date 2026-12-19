#!/usr/bin/env python
"""eval_all.py — SCAR paper-run evaluation over the 7 pre-declared benchmarks.

One command, one checkpoint path, one results.json. Uses vLLM for batched
inference and the authoritative scorers in scripts/eval_score.py.

Authoritative scorer fingerprint (locked 2026-12-16; see
scar_phase0/reports/paper_run/scorer_fingerprint.txt):
    3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e

Benchmarks (all under scar_phase0/paper_eval_data/ except GSM8K-Hi holdout):
  - MATH-500          (500 problems; scorer: score_math)
  - IFEval            (541 constraints; scorer: score_if)
  - IFBench           (300 constraints; scorer: score_if)
  - FLORES-hi         (1012 devtest sents; scorer: score_language, skill="Hindi")
  - GSM8K-en          (1319 test; scorer: score_math on digit-only extraction)
  - GSM8K-Hi          (holdout from Phase 0; scorer: score_language +  math)
  - D6 composite dev  (1605 rows; scorer: per-row, by _domain + _constraints)

Prompts always use the Qwen chat template with STOP_TOKEN_IDS=[151645,151643].
Sampling: temperature=0, top_p=1, n=1, max_tokens=1024 (per user spec).

Usage:
    python eval_all.py --ckpt /path/to/student/ --out /path/to/results.json
    SCAR_EVAL_PI0=1  … --ckpt student_base  # π_0 floor smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "scripts"))
sys.path.insert(0, str(_REPO))

BIG = Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")


# ---------------------------------------------------------------------------
# Shim: scripts/eval_score.py imports `code_version.scoring_fingerprint`
# from a sibling-repo path (`/fsx/ajay-stu/ACL Paper experiments/scripts/`)
# that does not exist on this machine. The function is only used to tag
# output JSON; we pin our scorer by sha256 in verify_scorer_fingerprint()
# instead. Register a stub module *before* importing eval_score so the
# import succeeds without altering scripts/.
# ---------------------------------------------------------------------------
import types as _types                               # noqa: E402

def _install_code_version_shim() -> None:
    if "code_version" in sys.modules:
        return
    mod = _types.ModuleType("code_version")
    def scoring_fingerprint() -> str:
        return EXPECTED_SCORER_SHA256
    mod.scoring_fingerprint = scoring_fingerprint
    sys.modules["code_version"] = mod

EXPECTED_SCORER_SHA256 = (
    "3af57b0463cd0ec57f83d829b3713b2c006a7c08ba23e2762049d2f2191ce64e"
)

EVAL_DATA = BIG / "scar_phase0" / "paper_eval_data"
GSM8K_HI_PATH = BIG / "scar_phase0" / "tier2_data" / "gsm8k_hi.jsonl"
D6_DEV_PATH = BIG / "data" / "student_train" / "opd_composite_dev.jsonl"

# Pre-registered π_0 floors from user's Step-3 spec.
PI0_FLOORS = {
    "math500":  20.0,
    "gsm8k_en": 50.0,
    "ifeval":   15.0,
    "gsm8k_hi": 15.0,
}


# ---------------------------------------------------------------------------
# Scorer fingerprint lock
# ---------------------------------------------------------------------------
def verify_scorer_fingerprint() -> str:
    actual = hashlib.sha256(
        (BIG / "scripts" / "eval_score.py").read_bytes()
    ).hexdigest()
    if actual != EXPECTED_SCORER_SHA256:
        raise RuntimeError(
            f"Scorer fingerprint mismatch: "
            f"got {actual}, expected {EXPECTED_SCORER_SHA256}. "
            f"If scripts/eval_score.py was updated, re-pin "
            f"EXPECTED_SCORER_SHA256 and re-lock in pre_declaration.md."
        )
    return actual


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------
def build_chat_prompt(question: str, system: str = "You are a helpful assistant.") -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _ensure_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Per-benchmark row loaders  (returns prompts: List[str], rows: List[dict])
# ---------------------------------------------------------------------------
def load_math500() -> tuple:
    data = _ensure_jsonl(EVAL_DATA / "math500.jsonl")
    prompts, rows = [], []
    for d in data:
        q = d.get("question") or d["raw"].get("problem", "")
        prompts.append(build_chat_prompt(q))
        rows.append({
            "reference": d["raw"].get("answer") or d["raw"].get("solution") or d["raw"].get("problem", ""),
            "row_hash": d.get("row_hash"),
        })
    return prompts, rows


# Map google-IFEval instruction_id → RLVR-IFeval (func_name, kwarg-renames).
# Covers the IFEval instruction types that actually appear in paper_eval_data/
# ifeval.jsonl; rows with unmapped instruction_ids return verifier_args=None
# and are counted in score_if's `unverifiable` bucket.
_IFEVAL_MAP = {
    "length_constraints:number_words": ("validate_word_constraint", "num_words", "relation"),
    "length_constraints:number_sentences": ("verify_sentence_constraint", "num_sentences", "relation"),
    "length_constraints:number_paragraphs": ("verify_paragraph_count", "num_paragraphs", None),
    "length_constraints:nth_paragraph_first_word": ("validate_paragraphs", "num_paragraphs", None),
    "detectable_format:number_bullet_lists": ("verify_bullet_points", "num_bullets", None),
    "detectable_format:number_highlighted_sections": ("validate_highlighted_sections", "num_highlights", None),
    "detectable_format:multiple_sections": ("validate_sections", "num_sections", None),
    "detectable_content:number_placeholders": ("validate_placeholders", "num_placeholders", None),
    "keywords:frequency": ("verify_keyword_frequency", "frequency", "relation"),
    "keywords:letter_frequency": ("verify_letter_frequency", "let_frequency", "let_relation"),
    "keywords:existence": ("verify_keywords_existence", None, None),
    "keywords:forbidden_words": ("verify_forbidden_words", None, None),
    "punctuation:no_comma": ("validate_no_commas", None, None),
    "change_case:english_capital": ("validate_english_capital", None, None),
    "change_case:english_lowercase": ("validate_english_lowercase", None, None),
    "change_case:capital_word_frequency": ("validate_frequency_capital_words", "capital_frequency", "capital_relation"),
    "detectable_format:title": ("validate_title", None, None),
    "detectable_format:json_format": ("validate_json_format", None, None),
}


def _convert_ifeval_kwargs(instruction_id: str, kwargs: dict) -> Optional[dict]:
    spec = _IFEVAL_MAP.get(instruction_id)
    if spec is None:
        return None
    fn, n_key, q_key = spec
    out: Dict[str, Any] = {"func_name": fn}
    if n_key:
        out["N"] = kwargs.get(n_key)
    if q_key:
        out["quantifier"] = kwargs.get(q_key)
    # Copy a few common raw fields through by name for scorer compatibility.
    for k in ("word", "letter", "keyword_list", "forbidden_words",
              "section_splitter", "postscript_marker", "end_phrase",
              "num_placeholders", "num_sections"):
        if k in kwargs and kwargs[k] is not None:
            out.setdefault(k, kwargs[k])
    return out


def load_ifeval() -> tuple:
    data = _ensure_jsonl(EVAL_DATA / "ifeval.jsonl")
    prompts, rows = [], []
    for d in data:
        q = d["question"]
        raw = d.get("raw", {})
        instr_types = raw.get("instruction_id_list") or []
        kwargs_list = raw.get("kwargs") or []
        ct = instr_types[0] if instr_types else None
        va_raw = kwargs_list[0] if kwargs_list else {}
        va = _convert_ifeval_kwargs(ct, va_raw) if ct else None
        prompts.append(build_chat_prompt(q))
        rows.append({
            "constraint_type": ct,
            "verifier_args": va,
            "row_hash": d.get("row_hash"),
        })
    return prompts, rows


def load_ifbench() -> tuple:
    """IFBench rows also carry `instruction_id_list`+`kwargs` (list of dict,
    one per constraint). We run the first constraint per row, same as IFEval,
    and reuse the same mapper."""
    data = _ensure_jsonl(EVAL_DATA / "ifbench.jsonl")
    prompts, rows = [], []
    for d in data:
        q = d["question"]
        raw = d.get("raw", {})
        instr_types = raw.get("instruction_id_list") or [raw.get("category") or raw.get("constraint_type")]
        kwargs_list = raw.get("kwargs") or []
        if isinstance(kwargs_list, dict):
            kwargs_list = [kwargs_list]
        ct = instr_types[0] if instr_types else None
        va_raw = kwargs_list[0] if kwargs_list else {}
        va = _convert_ifeval_kwargs(ct, va_raw) if ct and isinstance(va_raw, dict) else None
        # IFBench-specific: kwargs may already carry func_name directly.
        if va is None and isinstance(va_raw, dict) and va_raw.get("func_name"):
            va = dict(va_raw)
        prompts.append(build_chat_prompt(q))
        rows.append({
            "constraint_type": ct,
            "verifier_args": va,
            "row_hash": d.get("row_hash"),
        })
    return prompts, rows


def load_flores_hi() -> tuple:
    data = _ensure_jsonl(EVAL_DATA / "flores_hi.jsonl")
    prompts, rows = [], []
    for d in data:
        en = d["raw"].get("english") or d["question"]
        hi = d["raw"].get("hindi") or ""
        q = f"Translate the following English sentence to Hindi. Output only the Hindi translation:\n\n{en}"
        prompts.append(build_chat_prompt(q, system="Respond in Hindi."))
        rows.append({"reference": hi, "row_hash": d.get("row_hash")})
    return prompts, rows


def load_gsm8k_en() -> tuple:
    data = _ensure_jsonl(EVAL_DATA / "gsm8k_en_test.jsonl")
    prompts, rows = [], []
    for d in data:
        q = d["question"]
        raw_answer = d["raw"].get("answer") or ""
        # Extract gold digit answer after '####'
        gold = raw_answer.rsplit("####", 1)[-1].strip() if "####" in raw_answer else raw_answer
        prompts.append(build_chat_prompt(q))
        rows.append({"reference": gold, "row_hash": d.get("row_hash")})
    return prompts, rows


def _gsm8k_hi_hash(question: str, answer: str) -> str:
    # Round-2 patch 3-d: synthesise a deterministic row_hash so train-vs-eval
    # collision checks are auditable even though Phase-0 holdout format
    # pre-dates the row_hash convention.
    return hashlib.sha256(
        (question.strip() + "\x1f" + answer.strip()).encode("utf-8")
    ).hexdigest()


def load_gsm8k_hi() -> tuple:
    if not GSM8K_HI_PATH.exists():
        return [], []
    data = _ensure_jsonl(GSM8K_HI_PATH)
    prompts, rows = [], []
    for d in data:
        q = d["question"]
        a = d.get("answer", "")
        gold = a.rsplit("####", 1)[-1].strip() if "####" in a else a
        prompts.append(build_chat_prompt(q, system="Respond in Hindi."))
        rows.append({"reference": gold,
                     "row_hash": _gsm8k_hi_hash(q, a),
                     "raw_question": q,
                     "raw_answer": a})
    return prompts, rows


def load_d6_dev() -> tuple:
    data = _ensure_jsonl(D6_DEV_PATH)
    prompts, rows = [], []
    for d in data:
        q = d["prompt"]
        dom = d.get("_domain", "")
        lang = d.get("_lang")
        if dom == "language" and lang:
            system = {"hi": "Respond in Hindi.", "bn": "Respond in Bengali.",
                      "ta": "Respond in Tamil.", "te": "Respond in Telugu."}.get(lang, "You are a helpful assistant.")
        else:
            system = "You are a helpful assistant."
        prompts.append(build_chat_prompt(q, system=system))
        rows.append({
            "reference": d.get("_reference"),
            "domain": dom,
            "lang": lang,
            "constraints": d.get("_constraints") or [],
            "skill_vector": d.get("_skill_vector") or {},
        })
    return prompts, rows


# ---------------------------------------------------------------------------
# Scorer dispatch
# ---------------------------------------------------------------------------
def score_bench(name: str, rows: List[dict], gens: List[dict]) -> Dict[str, Any]:
    _install_code_version_shim()
    import eval_score as es
    if name == "math500":
        result = es.score_math(rows, gens)
        per_item = _per_item_binary_math(rows, gens, es)
    elif name == "ifeval" or name == "ifbench":
        result = es.score_if(rows, gens)
        per_item = _per_item_binary_if(rows, gens, es)
    elif name == "flores_hi":
        result = es.score_language(rows, gens, skill="Hindi")
        per_item = _per_item_binary_language(rows, gens, es, "Hindi")
    elif name == "gsm8k_en":
        result = es.score_math(rows, gens)
        per_item = _per_item_binary_math(rows, gens, es)
    elif name == "gsm8k_hi":
        # Round-2 patch 3-h: joint metric (math correct AND Hindi script).
        # Report math_score and language_score separately; headline accuracy
        # is the joint rate so a Hindi-script regression is visible.
        result_math = es.score_math(rows, gens)
        result_lang = es.score_language(rows, gens, skill="Hindi")
        per_item_math = _per_item_binary_math(rows, gens, es)
        per_item_lang = _per_item_binary_language(rows, gens, es, "Hindi")
        per_item = [int(bool(m) and bool(l))
                    for m, l in zip(per_item_math, per_item_lang)]
        joint_score = 100.0 * sum(per_item) / max(1, len(per_item))
        result = {
            "score": joint_score,
            "math_score": result_math.get("score", 0.0),
            "language_score": result_lang.get("score", 0.0),
            "joint_math_and_hindi": joint_score,
            "metric": "joint_math_and_hindi",
        }
    elif name == "d6_dev":
        result, per_item, joint = _score_d6_composite(rows, gens, es)
        result["joint_per_skill"] = joint
    else:
        raise ValueError(f"unknown bench {name!r}")
    return {
        "n": len(rows),
        "accuracy": float(result.get("score", 0.0)),
        "per_item_pass": per_item,
        "metadata": {k: v for k, v in result.items() if k != "score"},
    }


def _per_item_binary_math(rows, gens, es) -> List[int]:
    _install_code_version_shim()
    out = []
    for r, g in zip(rows, gens):
        ref = es.extract_answer(r.get("reference") or "")
        hyp = es.extract_answer(g.get("output") or "")
        if ref is None or hyp is None:
            out.append(0); continue
        out.append(int(es._norm_num(ref) == es._norm_num(hyp)))
    return out


def _per_item_binary_if(rows, gens, es) -> List[Optional[int]]:
    """Round-2 patch 3-f: return None for unverifiable rows, so downstream
    aggregation can exclude them from the denominator (matching score_if's
    own behaviour). Verifiable rows return 0 or 1."""
    out: List[Optional[int]] = []
    for r, g in zip(rows, gens):
        v = es.check_constraint(r.get("constraint_type"), g.get("output"),
                                r.get("verifier_args"))
        if v is None:
            out.append(None)
        else:
            out.append(int(bool(v)))
    return out


def _per_item_binary_language(rows, gens, es, skill: str) -> List[int]:
    m = es.lid()
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    out = []
    for r, g in zip(rows, gens):
        text = (g.get("output") or "").strip()
        ref = (r.get("reference") or "").strip()
        if not ref or not text:
            out.append(0); continue
        flat = text.replace("\n", " ").strip()
        labs, probs = m.predict(flat, k=1)
        lang_code = {"Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te"}[skill]
        li = labs[0].replace("__label__", "") == lang_code and probs[0] >= es.LID_MIN
        sc = es.script_frac(text, skill) >= es.SCRIPT_MIN
        c = chrf.sentence_score(text, [ref]).score
        out.append(int(li and sc and c >= es.CHRF_MIN))
    return out


def _score_d6_composite(rows, gens, es):
    """Per-row scorer dispatch by domain+constraints; joint-success per skill.

    Round-2 patch 3-g: code-domain rows are EXCLUDED from the joint metric
    (no execution sandbox this launch). They are counted in
    `n_excluded_code` and the denominator of joint_success is reduced
    accordingly. Code performance is tracked only via the HumanEval/MBPP
    retention probes (future revision will add a subprocess sandbox).
    """
    results_per_skill: Dict[str, List[int]] = {}
    per_item: List[Optional[int]] = []
    n_excluded_code = 0
    for r, g in zip(rows, gens):
        dom = r.get("domain", "")
        text = g.get("output") or ""
        # Round-2: code-domain rows → None → excluded from denominator.
        if dom == "code":
            per_item.append(None)
            n_excluded_code += 1
            continue
        passes = []
        if dom == "math":
            ref = es.extract_answer(r.get("reference") or "")
            hyp = es.extract_answer(text)
            ok = (ref is not None and hyp is not None and es._norm_num(ref) == es._norm_num(hyp))
            passes.append(("math", int(ok)))
        elif dom == "evidence":
            gold = (r.get("reference") or "").strip()
            ok = bool(gold) and gold.lower() in text.lower()
            passes.append(("evidence", int(ok)))
        elif dom == "language":
            lang = r.get("lang")
            name = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}.get(lang)
            if name:
                sc = es.script_frac(text, name) >= es.SCRIPT_MIN
                passes.append((name.lower(), int(sc)))
        for c in r.get("constraints", []):
            v = es.check_constraint(c.get("constraint_type"), text, c.get("verifier_args"))
            if v is not None:
                sk = (c.get("skill") or "").lower() or "if"
                passes.append((sk, int(v)))
        for sk, p in passes:
            results_per_skill.setdefault(sk, []).append(p)
        # row-level joint = all skills passed; rows with no scorable skill → excluded
        if passes:
            per_item.append(int(all(p == 1 for _, p in passes)))
        else:
            per_item.append(None)
    agg = {k: (sum(v) / len(v) if v else 0.0) for k, v in results_per_skill.items()}
    scored = [v for v in per_item if v is not None]
    joint_score = (sum(scored) / len(scored) * 100.0) if scored else 0.0
    return (
        {"score": joint_score,
         "n_scored": len(scored),
         "n_total": len(rows),
         "n_excluded_code": n_excluded_code,
         "n_excluded_unscorable": len(per_item) - len(scored) - n_excluded_code,
         "metric": "joint_success_excl_code"},
        per_item,
        agg,
    )


# ---------------------------------------------------------------------------
# vLLM run
# ---------------------------------------------------------------------------
def run_vllm(ckpt: str, prompts: List[str], max_new_tokens: int) -> List[str]:
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=ckpt,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        enforce_eager=True,
        dtype="bfloat16",
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=0.0, top_p=1.0, n=1,
        stop_token_ids=[151645, 151643],
        max_tokens=max_new_tokens,
    )
    outs = llm.generate(prompts, sp, use_tqdm=False)
    # vLLM returns one Output per prompt, with .outputs[0].text.
    results = [o.outputs[0].text for o in outs]
    # Free before next model load.
    del llm
    import gc; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def eval_one_ckpt(ckpt: str, out_path: str, max_new_tokens: int = 1024,
                   benches: Optional[List[str]] = None,
                   is_pi0_smoke: bool = False) -> Dict[str, Any]:
    scorer_fp = verify_scorer_fingerprint()
    if benches is None:
        benches = ["math500", "ifeval", "ifbench", "flores_hi",
                    "gsm8k_en", "gsm8k_hi", "d6_dev"]
    loader = {
        "math500": load_math500,
        "ifeval":  load_ifeval,
        "ifbench": load_ifbench,
        "flores_hi": load_flores_hi,
        "gsm8k_en": load_gsm8k_en,
        "gsm8k_hi": load_gsm8k_hi,
        "d6_dev":  load_d6_dev,
    }
    out_full: Dict[str, Any] = {
        "ckpt": ckpt,
        "scorer_fingerprint": scorer_fp,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }
    for name in benches:
        print(f"[eval] {name} ...", flush=True)
        prompts, rows = loader[name]()
        if len(prompts) == 0:
            print(f"[eval] {name}: no rows available; skipping", flush=True)
            continue
        gen_texts = run_vllm(ckpt, prompts, max_new_tokens=max_new_tokens)
        gens = [{"output": t} for t in gen_texts]
        bench_result = score_bench(name, rows, gens)
        out_full["benchmarks"][name] = bench_result
        print(f"[eval] {name} accuracy={bench_result['accuracy']:.2f}% (n={bench_result['n']})",
              flush=True)

    # Smoke-floor check
    if is_pi0_smoke:
        failures = []
        for bname, floor in PI0_FLOORS.items():
            if bname not in out_full["benchmarks"]:
                continue
            acc = out_full["benchmarks"][bname]["accuracy"]
            if acc < floor:
                failures.append((bname, acc, floor))
        out_full["pi0_floor_check"] = {
            "passed": not failures,
            "failures": failures,
            "floors": PI0_FLOORS,
        }
        if failures:
            print(f"[eval] π0 smoke FAILED: {failures}", flush=True)
        else:
            print("[eval] π0 smoke floors all met", flush=True)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out_full, indent=2, ensure_ascii=False))
    print(f"[eval] results -> {out_path}", flush=True)
    return out_full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--benches", nargs="+", default=None,
                    help="Subset of benchmark names to run")
    ap.add_argument("--pi0-smoke", action="store_true",
                    help="Record π_0 floor-check summary in results")
    args = ap.parse_args()
    eval_one_ckpt(args.ckpt, args.out, args.max_new_tokens,
                   benches=args.benches, is_pi0_smoke=args.pi0_smoke)


if __name__ == "__main__":
    main()
