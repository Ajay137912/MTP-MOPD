import json, re, unicodedata, sys
from datasets import load_dataset

PROBE = "/home/ajay-stu-acl/data/probes/Math.jsonl"
TGEN  = "/home/ajay-stu-acl/data/final/T_gen/train.jsonl"
TESTS = {
    "MATH-500": "/home/ajay-stu-acl/data/testsets/MATH-500.jsonl",
    "AIME24":   "/home/ajay-stu-acl/data/testsets/AIME24.jsonl",
    "AIME25":   "/home/ajay-stu-acl/data/testsets/AIME25.jsonl",
    "HMMT25":   "/home/ajay-stu-acl/data/testsets/HMMT25.jsonl",
}

def norm(t):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    return re.sub(r"\s+", " ", t).strip()

def load_field(path, fields):
    out = set()
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            for fd in fields:
                if fd in d and d[fd]:
                    out.add(norm(d[fd])); break
    return out

# 1. Math probe questions
probe = load_field(PROBE, ["prompt", "question", "problem"])
print(f"Math probe questions: {len(probe)}")

# 2. GSM8K (download)
gsm = set()
for split in ["train", "test"]:
    for r in load_dataset("openai/gsm8k", "main", split=split):
        gsm.add(norm(r["question"]))
print(f"GSM8K questions: {len(gsm)}")
hit = sum(1 for q in probe for g in [q] if g in gsm)  # exact
print(f"  Probe ∩ GSM8K (exact): {len(probe & gsm)}")

# 3. Test sets
for name, path in TESTS.items():
    try:
        t = load_field(path, ["problem", "question", "prompt"])
        print(f"  Probe ∩ {name}: {len(probe & t)}")
    except FileNotFoundError:
        print(f"  {name}: file not found")

# 4. T_gen training (NuminaMath slice)
tgen = load_field(TGEN, ["prompt", "question", "problem"])
print(f"  Probe ∩ T_gen train: {len(probe & tgen)}")