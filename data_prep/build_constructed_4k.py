"""Build a Constructed 4K test set for evaluation.

Composite benchmark: Math + IF + Language + Evidence prompts.
Uses seed prompts from competence/probes, IndicTrans2-1B translation
for Indic language components.

Mix: 20% single, 40% dual, 40% triple (same as training composites).
Dedup against all training data, probes, competence, and other test sets.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import re
import sys
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))

from digit_norm import normalize_digits

SEED = 456
TARGET = 4000
PROMPT_TOKEN_LIMIT = 2048

LANGS = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
FLORES_CODES = {"hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu"}
LANG_INSTRUCTION = "Write your entire response, including the reasoning, in {name}."

MIX = {"single": 0.20, "dual": 0.40, "triple": 0.40}
SINGLE_SHAPES = ["task", "language", "if"]
DUAL_SHAPES = ["task+language", "task+if", "language+if"]
TRIPLE_SHAPES = ["task+language+if", "task+if+if"]

IF_CONSTRAINTS = [
    {"type": "keywords:existence",
     "desc": "Your response must contain the following keywords: {kw}.",
     "gen": lambda rng: {"keywords": rng.sample(["important", "result", "solution", "method", "analysis",
                                                   "therefore", "conclude", "calculate", "equation", "function",
                                                   "value", "total", "answer", "step", "final"], k=rng.randint(1, 3))}},
    {"type": "punctuation:no_comma",
     "desc": "Do not use any commas in your response.", "gen": lambda rng: {}},
    {"type": "detectable_format:number_highlighted_sections",
     "desc": "Highlight at least {n} sections in your response with markdown (e.g., *section*).",
     "gen": lambda rng: {"num_highlights": rng.randint(1, 3)}},
    {"type": "detectable_format:number_bullet_lists",
     "desc": "Use at least {n} bullet points in your response.",
     "gen": lambda rng: {"num_bullets": rng.randint(2, 5)}},
    {"type": "length_constraint_checkers:number_words",
     "desc": "Your response must have at least {n} words.",
     "gen": lambda rng: {"num_words": rng.choice([50, 100, 150, 200]), "relation": "at least"}},
    {"type": "startend:quotation",
     "desc": "Wrap your entire response in double quotation marks.", "gen": lambda rng: {}},
    {"type": "change_case:english_lowercase",
     "desc": "Write your entire response in lowercase.", "gen": lambda rng: {}},
]


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", (s or "")).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def h16(s: str) -> str:
    return hashlib.blake2b(norm_text(s).encode(), digest_size=16).hexdigest()


def sample_constraint(rng: random.Random) -> dict:
    c = rng.choice(IF_CONSTRAINTS)
    args = c["gen"](rng)
    desc = c["desc"]
    if "{kw}" in desc:
        desc = desc.format(kw=", ".join(args.get("keywords", [])))
    if "{n}" in desc:
        desc = desc.format(n=args.get("num_highlights", args.get("num_bullets", args.get("num_words", 1))))
    return {"constraint_type": c["type"], "constraint_desc": desc, "constraint_args": args}


def build_blocklist() -> set:
    hashes = set()
    for f in ["data/student_train/opd_composite_train.jsonl",
              "data/student_train/opd_composite_dev.jsonl"]:
        fp = PROJ / f
        if fp.exists():
            for line in open(fp):
                line = line.strip()
                if not line:
                    continue
                hashes.add(h16(json.loads(line).get("prompt", "")))

    for subdir in ["data/probes", "data/competence"]:
        dp = PROJ / subdir
        if dp.exists():
            for f in dp.glob("*.jsonl"):
                for line in open(f):
                    line = line.strip()
                    if not line:
                        continue
                    hashes.add(h16(json.loads(line).get("prompt", "")))

    for subdir in ["data/student_eval/mathif", "data/student_eval/indicqa",
                    "data/student_eval/xhotpotqa", "data/student_eval/mhumaneval_expert"]:
        dp = PROJ / subdir
        if dp.exists():
            for f in dp.glob("*.jsonl"):
                for line in open(f):
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    for field in ["prompt", "question"]:
                        if field in d and d[field]:
                            hashes.add(h16(str(d[field])))

    print(f"  Blocklist: {len(hashes)} hashes")
    return hashes


def load_seeds(skill: str, domain: str, lang: str = None) -> List[dict]:
    rows = []
    for subdir in ["data/competence", "data/probes"]:
        fp = PROJ / subdir / f"{skill}.jsonl"
        if fp.exists():
            for line in open(fp):
                d = json.loads(line)
                rows.append({
                    "prompt": d.get("prompt", ""),
                    "reference": d.get("reference", ""),
                    "source": d.get("source", skill.lower()),
                    "domain": domain,
                    "lang": lang,
                })
    return rows


class Translator:
    """IndicTrans2-1B translator for English → Indic languages."""

    INDICTRANS_LANG_MAP = {
        "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu",
    }

    def __init__(self, device="cuda:0"):
        from IndicTransToolkit import IndicProcessor
        model_name = "ai4bharat/indictrans2-en-indic-1B"
        print(f"  Loading IndicTrans2-1B on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, trust_remote_code=True, dtype=torch.float16,
        ).to(device).eval()
        self.ip = IndicProcessor(inference=True)
        self.device = device

    @torch.no_grad()
    def translate_batch(self, texts: List[str], tgt_lang: str, batch_size: int = 32) -> List[str]:
        """Translate a batch of English texts to target language."""
        tgt_code = self.INDICTRANS_LANG_MAP[tgt_lang]
        src_code = "eng_Latn"
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            preprocessed = self.ip.preprocess_batch(batch, src_lang=src_code, tgt_lang=tgt_code)
            inputs = self.tokenizer(
                preprocessed, return_tensors="pt", padding=True,
                truncation=True, max_length=512,
            ).to(self.device)
            out = self.model.generate(
                **inputs, max_new_tokens=512, num_beams=1, use_cache=False,
            )
            with self.tokenizer.as_target_tokenizer():
                decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            decoded = self.ip.postprocess_batch(decoded, lang=tgt_code)
            results.extend(decoded)
        return results


def main():
    print("=" * 60)
    print("  Building Constructed 4K Test Set")
    print("=" * 60)

    rng = random.Random(SEED)

    print("\nBuilding blocklist...")
    blocklist = build_blocklist()

    print("\nLoading seed pools...")
    math_seeds = load_seeds("Math", "math")
    evidence_seeds = load_seeds("Evidence", "evidence")
    if_seeds = []
    for skill in ["Format", "Length", "Lexical", "Affix"]:
        if_seeds.extend(load_seeds(skill, "if"))
    lang_seeds = {}
    for short, name in LANGS.items():
        lang_seeds[short] = load_seeds(name, "language", short)

    for name, pool in [("Math", math_seeds), ("Evidence", evidence_seeds), ("IF", if_seeds)]:
        print(f"  {name}: {len(pool)} seeds")
    for short in LANGS:
        print(f"  Language-{short}: {len(lang_seeds[short])} seeds")

    rng.shuffle(math_seeds)
    rng.shuffle(evidence_seeds)
    rng.shuffle(if_seeds)
    for v in lang_seeds.values():
        rng.shuffle(v)

    print("\nLoading Qwen tokenizer for prompt length check...")
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)

    # Check for free GPU (not 1 or 6 which run training)
    gpu_for_nllb = None
    for g in [0, 2, 3, 4, 5, 7]:
        try:
            torch.cuda.set_device(g)
            torch.cuda.mem_get_info(g)
            gpu_for_nllb = g
            break
        except Exception:
            continue

    if gpu_for_nllb is not None:
        print(f"\nLoading IndicTrans2-1B translator on GPU {gpu_for_nllb}...")
        translator = Translator(device=f"cuda:{gpu_for_nllb}")
    else:
        print("\nLoading IndicTrans2-1B translator on CPU (slower)...")
        translator = Translator(device="cpu")

    # Pre-translate task seeds that will need language variants
    # Estimate: ~60% of task seeds need translation (dual+triple with language)
    task_seeds_needing_translation = math_seeds[:1500] + evidence_seeds[:1500]
    task_prompts_en = [s["prompt"] for s in task_seeds_needing_translation]

    print("\nPre-translating task prompts to all 4 languages...")
    translated_prompts = {}
    for lang in LANGS:
        print(f"  Translating to {LANGS[lang]}...")
        translated_prompts[lang] = translator.translate_batch(task_prompts_en, lang)
        print(f"    Done: {len(translated_prompts[lang])} translations")

    # Build prompt-to-translation mapping
    translation_map = {}
    for idx, en_prompt in enumerate(task_prompts_en):
        key = h16(en_prompt)
        translation_map[key] = {}
        for lang in LANGS:
            translation_map[key][lang] = translated_prompts[lang][idx]

    # Plan mix
    counts = {k: int(round(TARGET * v)) for k, v in MIX.items()}
    counts["single"] += TARGET - sum(counts.values())

    specs = []
    doms = ["math", "evidence"]
    langs = list(LANGS.keys())
    for arity, shapes in [("single", SINGLE_SHAPES), ("dual", DUAL_SHAPES), ("triple", TRIPLE_SHAPES)]:
        n = counts[arity]
        for i in range(n):
            shape = shapes[i % len(shapes)]
            specs.append({
                "arity": arity, "shape": shape,
                "domain": doms[i % len(doms)] if "task" in shape else None,
                "lang": langs[i % len(langs)] if "language" in shape else None,
                "n_constraints": 2 if shape == "task+if+if" else (1 if "if" in shape else 0),
            })
    rng.shuffle(specs)

    cursors = {"math": 0, "evidence": 0, "if": 0}
    lang_cursors = {k: 0 for k in langs}
    pools = {"math": math_seeds, "evidence": evidence_seeds, "if": if_seeds}

    rows = []
    stats = Counter()

    print(f"\nBuilding {TARGET} constructed prompts...")
    for spec in specs:
        if len(rows) >= TARGET:
            break

        dom = spec["domain"]
        lang = spec["lang"]
        n_constraints = spec["n_constraints"]

        if dom:
            pool = pools[dom]
            if cursors[dom] >= len(pool):
                stats[f"exhausted_{dom}"] += 1
                continue
            seed = pool[cursors[dom]]
            cursors[dom] += 1
            text = seed["prompt"]
            reference = seed.get("reference", "")
        elif lang:
            pool = lang_seeds[lang]
            if lang_cursors[lang] >= len(pool):
                stats[f"exhausted_lang_{lang}"] += 1
                continue
            seed = pool[lang_cursors[lang]]
            lang_cursors[lang] += 1
            text = seed["prompt"]
            reference = seed.get("reference", "")
            dom = "language"
        else:
            pool = pools["if"]
            if cursors["if"] >= len(pool):
                stats["exhausted_if"] += 1
                continue
            seed = pool[cursors["if"]]
            cursors["if"] += 1
            text = seed["prompt"]
            reference = seed.get("reference", "")
            dom = "if"

        if not text.strip():
            continue

        skills = []
        constraints = []

        if spec["domain"]:
            skills.append(spec["domain"].capitalize())

        if lang:
            # Use translated version if available
            key = h16(text)
            if key in translation_map and lang in translation_map[key]:
                text = translation_map[key][lang]
            text = text + "\n\n" + LANG_INSTRUCTION.format(name=LANGS[lang])
            skills.append(LANGS[lang])

        for _ in range(n_constraints):
            c = sample_constraint(rng)
            text = text + "\n\n" + c["constraint_desc"]
            constraints.append(c)
            skills.append("IF")

        n_tok = len(qwen_tok.encode(text))
        if n_tok > PROMPT_TOKEN_LIMIT:
            stats["over_limit"] += 1
            continue

        if h16(text) in blocklist:
            stats["dedup"] += 1
            continue
        blocklist.add(h16(text))

        w = {s: 1.0 / len(skills) for s in skills} if skills else {}

        rows.append({
            "prompt": normalize_digits(text),
            "_skill_vector": w,
            "_arity": spec["arity"],
            "_shape": spec["shape"],
            "_domain": spec["domain"] or dom,
            "_lang": lang,
            "_constraints": constraints,
            "_reference": reference[:4000],
            "_prompt_tokens": n_tok,
        })
        stats[f"built_{spec['arity']}"] += 1

        if len(rows) % 500 == 0:
            print(f"  Progress: {len(rows)}/{TARGET}")

    print(f"\n  Built {len(rows)}/{TARGET} test samples")
    print(f"  Stats: {dict(stats)}")

    out = PROJ / "data" / "student_eval" / "constructed_4k"
    out.mkdir(parents=True, exist_ok=True)
    fp = out / "test.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  Written to {fp}")

    by_arity = Counter(r["_arity"] for r in rows)
    by_shape = Counter(r["_shape"] for r in rows)
    by_domain = Counter(r["_domain"] for r in rows)
    by_lang = Counter(r["_lang"] for r in rows if r["_lang"])
    print(f"\n  By arity: {dict(by_arity)}")
    print(f"  By shape: {dict(by_shape)}")
    print(f"  By domain: {dict(by_domain)}")
    print(f"  By lang: {dict(by_lang)}")

    # Cleanup GPU
    del translator
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
