"""Build mHumanEval-Expert eval set with true Indic docstrings.

Sources:
- md-nishat-008/mHumanEval-Benchmark (HuggingFace): translated docstrings
- Existing mhumaneval_expert/ data: Python function signatures, tests, solutions

Steps:
1. Download translated docstrings from Java parquets (4 Indic langs)
2. Load existing Python HumanEval prompts
3. Replace English docstrings with native Indic ones
4. Output eval-ready jsonl files
"""
import json, re, os, sys
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

PROJ = os.environ.get("PROJ", "/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mhumaneval_scratch"

HF_REPO = "md-nishat-008/mHumanEval-Benchmark"
LANG_MAP = {
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
}


def extract_docstring_from_java(prompt):
    """Extract translated description from a Java mHumanEval prompt."""
    lines = prompt.split('\n')
    doc_parts = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('class ') or not stripped:
            continue
        if stripped.startswith('public ') or stripped.startswith('private '):
            break

        # Cut before >>> examples and // output lines
        cut = re.split(r'//\s*>>>|//\s*\(', stripped)[0]
        # Clean comment markers
        cut = re.sub(r'^[\s/*]+', '', cut)
        cut = re.sub(r'[\s/*]+$', '', cut)
        # Split on / separators used in the translation
        parts = [p.strip() for p in cut.split('/') if p.strip()]
        doc_parts.extend(parts)
    return ' '.join(doc_parts)


def replace_python_docstring(original_prompt, translated_desc):
    """Replace the English docstring in a Python prompt with translated text."""
    # Find the docstring boundaries
    triple_dq = '"""'
    triple_sq = "'''"

    for delim in [triple_dq, triple_sq]:
        start = original_prompt.find(delim)
        if start >= 0:
            end = original_prompt.find(delim, start + 3)
            if end >= 0:
                # Get indentation from original docstring
                line_start = original_prompt.rfind('\n', 0, start)
                indent = original_prompt[line_start+1:start].replace(delim, '')
                if not indent:
                    indent = "    "

                # Build new docstring
                new_doc = f'{delim}{translated_desc}\n{indent}{delim}'
                return original_prompt[:start] + new_doc + original_prompt[end+3:]

    # Fallback: prepend as comment
    return f'# {translated_desc}\n{original_prompt}'


def normalize_task_id(tid):
    """Normalize task IDs: 'mHumanEval/0_hi' -> 0, 'HumanEval_0' -> 0"""
    m = re.search(r'(\d+)', tid)
    return int(m.group(1)) if m else None


def main():
    os.makedirs(SCRATCH, exist_ok=True)

    # Step 1: Download translated docstrings from Java parquets
    print("Downloading translated docstrings from mHumanEval-Benchmark...")
    translated = {}
    for lang, flores_code in LANG_MAP.items():
        fname = f'java/{flores_code}-00000-of-00001.parquet'
        local = hf_hub_download(HF_REPO, fname, repo_type='dataset', local_dir=SCRATCH)
        table = pq.read_table(local)
        translated[lang] = {}
        for i in range(table.num_rows):
            tid = table.column('task_id')[i].as_py()
            prompt = table.column('prompt')[i].as_py()
            idx = normalize_task_id(tid)
            if idx is not None:
                translated[lang][idx] = extract_docstring_from_java(prompt)
        print(f"  {lang}: {len(translated[lang])} docstrings")

    # Step 2: Load existing Python HumanEval data
    print("\nLoading existing mHumanEval-Expert data...")
    existing = {}
    for lang in LANG_MAP:
        path = os.path.join(PROJ, f"data/student_eval/mhumaneval_expert/{lang}.jsonl")
        existing[lang] = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    existing[lang].append(json.loads(line.strip()))
        print(f"  {lang}: {len(existing[lang])} rows")

    # Step 3: Replace docstrings and build output
    print("\nBuilding eval files with Indic docstrings...")
    out_dir = os.path.join(PROJ, "data/student_eval/mhumaneval_expert")
    os.makedirs(out_dir, exist_ok=True)

    total_replaced = 0
    total_fallback = 0

    for lang in LANG_MAP:
        out_path = os.path.join(out_dir, f"{lang}.jsonl")
        rows = []
        for row in existing[lang]:
            idx = normalize_task_id(row['task_id'])
            original_prompt = row.get('original_prompt') or row.get('indic_prompt', '')

            if idx in translated[lang]:
                desc = translated[lang][idx]
                new_prompt = replace_python_docstring(original_prompt, desc)
                total_replaced += 1
            else:
                new_prompt = original_prompt
                total_fallback += 1

            out_row = {
                "task_id": row["task_id"],
                "prompt": new_prompt,
                "canonical_solution": row.get("canonical_solution", ""),
                "test": row.get("test", ""),
                "entry_point": row.get("entry_point", ""),
                "lang": lang,
            }
            rows.append(out_row)

        with open(out_path, 'w') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f"  {lang}: {len(rows)} rows written to {out_path}")

    print(f"\nDone! Replaced: {total_replaced}, Fallback (English): {total_fallback}")

    # Show sample
    print("\nSample output (hi, task 0):")
    with open(os.path.join(out_dir, "hi.jsonl")) as f:
        row = json.loads(f.readline())
        print(f"  prompt[:300]: {row['prompt'][:300]}")


if __name__ == "__main__":
    main()
