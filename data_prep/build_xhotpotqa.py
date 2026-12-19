"""Build XHotpotQA eval set with overlap removal.

Overlap paths:
1. Training hotpot rows (hi/ta/te/bn/en) → extract core question → compare vs XHotpotQA source_question (English) and question (translated)
2. Competence probes (English context+question) → extract question → compare vs XHotpotQA source_question

Uses blake2b exact + MinHash LSH (Jaccard>0.8).
"""
import json, hashlib, os, glob, re
from collections import defaultdict

PROJ = os.environ.get("PROJ", "/mnt/md0/ajay/MTP1_experiment/mtp-experiments")


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def blake2b_hash(text):
    return hashlib.blake2b(normalize(text).encode(), digest_size=16).hexdigest()


def shingles(text, k=3):
    words = normalize(text).split()
    if len(words) < k:
        return set(words)
    return {" ".join(words[i:i+k]) for i in range(len(words) - k + 1)}


def extract_question_from_training_prompt(prompt):
    """Extract the core question from a training prompt.

    Translated prompts: first line is "प्रश्न: ..." or similar
    English prompts: "Question: ..." appears near the end
    """
    lines = prompt.strip().split('\n')

    # Try "Question:" pattern (English prompts)
    for line in reversed(lines):
        m = re.match(r'^Question:\s*(.+)', line.strip())
        if m:
            return m.group(1).strip()

    # For translated prompts, first line IS the question (e.g. "प्रश्न: ...")
    first_line = lines[0].strip()
    # Remove common question prefixes in Indic languages
    for prefix in ['प्रश्न:', 'প্রশ্ন:', 'கேள்வி:', 'ప్రశ్న:', 'Question:']:
        if first_line.startswith(prefix):
            return first_line[len(prefix):].strip()

    # Fallback: return first line (it's likely the question)
    return first_line


def extract_question_from_competence_probe(prompt):
    """Extract question from competence probe (English, "Question: ..." near end)."""
    m = re.search(r'Question:\s*(.+?)$', prompt, re.MULTILINE)
    if m:
        return m.group(1).strip()
    # Fallback: last non-empty line
    lines = [l.strip() for l in prompt.strip().split('\n') if l.strip()]
    return lines[-1] if lines else prompt


def main():
    raw_path = os.path.join(PROJ, "data/student_eval/xhotpotqa/raw.jsonl")
    out_path = os.path.join(PROJ, "data/student_eval/xhotpotqa/test.jsonl")

    print("Loading XHotpotQA raw data...")
    with open(raw_path) as f:
        rows = [json.loads(line.strip()) for line in f if line.strip()]
    print(f"  Raw rows: {len(rows)}")

    # Collect reference questions from training data
    print("\nExtracting questions from training data...")
    train_questions = []  # (extracted_question, lang)
    for p in glob.glob(os.path.join(PROJ, "data/student_train/*.jsonl")):
        with open(p) as f:
            for line in f:
                row = json.loads(line.strip())
                if 'hotpot' in row.get('_seed_source', '').lower():
                    q = extract_question_from_training_prompt(row['prompt'])
                    lang = row.get('_lang')
                    train_questions.append((q, lang))
    print(f"  HotpotQA training questions: {len(train_questions)}")

    # Collect reference questions from competence probes
    print("Extracting questions from competence probes...")
    probe_questions = []
    for p in glob.glob(os.path.join(PROJ, "data/competence/*.jsonl")):
        with open(p) as f:
            for line in f:
                row = json.loads(line.strip())
                if 'hotpot' in row.get('source', '').lower() or \
                   'hotpot' in row.get('probe_source', '').lower():
                    q = extract_question_from_competence_probe(row['prompt'])
                    probe_questions.append(q)
    print(f"  HotpotQA probe questions: {len(probe_questions)}")

    # Build blake2b hash sets
    print("\nBuilding blake2b index...")
    ref_hashes = set()

    # Hash training questions (translated)
    for q, lang in train_questions:
        ref_hashes.add(blake2b_hash(q))

    # Hash probe questions (English)
    for q in probe_questions:
        ref_hashes.add(blake2b_hash(q))

    # Also hash full training prompts and probe prompts for broader catch
    for p in glob.glob(os.path.join(PROJ, "data/student_train/*.jsonl")):
        with open(p) as f:
            for line in f:
                row = json.loads(line.strip())
                if 'hotpot' in row.get('_seed_source', '').lower():
                    ref_hashes.add(blake2b_hash(row['prompt']))
    for p in glob.glob(os.path.join(PROJ, "data/competence/*.jsonl")):
        with open(p) as f:
            for line in f:
                row = json.loads(line.strip())
                if 'hotpot' in row.get('source', '').lower():
                    ref_hashes.add(blake2b_hash(row['prompt']))

    print(f"  Reference hashes: {len(ref_hashes)}")

    # blake2b exact match on XHotpotQA questions
    exact_overlap = set()
    for i, row in enumerate(rows):
        # Check source_question (English) against English refs
        sq = row.get('source_question', '')
        if sq and blake2b_hash(sq) in ref_hashes:
            exact_overlap.add(i)
            continue
        # Check translated question against translated refs
        q = row.get('question', '')
        if q and blake2b_hash(q) in ref_hashes:
            exact_overlap.add(i)
            continue
    print(f"  blake2b exact overlap: {len(exact_overlap)} rows")

    # MinHash LSH (Jaccard > 0.8) on extracted questions
    print("\nBuilding MinHash LSH index on extracted questions...")
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=0.8, num_perm=128)

    ref_id = 0
    for q, lang in train_questions:
        m = MinHash(num_perm=128)
        for s in shingles(q):
            m.update(s.encode('utf8'))
        try:
            lsh.insert(f"train_{ref_id}", m)
        except ValueError:
            pass
        ref_id += 1

    for q in probe_questions:
        m = MinHash(num_perm=128)
        for s in shingles(q):
            m.update(s.encode('utf8'))
        try:
            lsh.insert(f"probe_{ref_id}", m)
        except ValueError:
            pass
        ref_id += 1

    print(f"  LSH index: {ref_id} entries")

    fuzzy_overlap = set()
    for i, row in enumerate(rows):
        if i in exact_overlap:
            continue
        # Check source_question (English)
        sq = row.get('source_question', '')
        if sq:
            m = MinHash(num_perm=128)
            for s in shingles(sq):
                m.update(s.encode('utf8'))
            if lsh.query(m):
                fuzzy_overlap.add(i)
                continue
        # Check translated question
        q = row.get('question', '')
        if q:
            m = MinHash(num_perm=128)
            for s in shingles(q):
                m.update(s.encode('utf8'))
            if lsh.query(m):
                fuzzy_overlap.add(i)
                continue

    print(f"  MinHash fuzzy overlap (Jaccard>0.8): {len(fuzzy_overlap)} rows")

    all_overlap = exact_overlap | fuzzy_overlap
    print(f"\n  Total overlap removed: {len(all_overlap)}")

    # Write filtered output
    kept = [row for i, row in enumerate(rows) if i not in all_overlap]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    print(f"\nXHotpotQA filter complete:")
    print(f"  Pre-filter:  {len(rows)}")
    print(f"  Exact overlap: {len(exact_overlap)}")
    print(f"  Fuzzy overlap: {len(fuzzy_overlap)}")
    print(f"  Post-filter: {len(kept)}")

    # Language breakdown of removed rows
    removed_langs = defaultdict(int)
    for i in all_overlap:
        removed_langs[rows[i].get('question_language_name', 'unknown')] += 1
    print(f"\n  Overlap by language: {dict(sorted(removed_langs.items(), key=lambda x: -x[1]))}")


if __name__ == "__main__":
    main()
