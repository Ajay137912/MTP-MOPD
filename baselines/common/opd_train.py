"""Phase 2: Competence-Gated On-Policy Distillation (OPD).

Runs 6 experiments × 2 teacher-assignment ways = 12 total runs.

Architecture (single-node, 8×H100):
  - GPUs 0-3: vLLM teacher server (TP=4) — serves log-probs for gated teachers.
  - GPUs 4-7: Student model (4 GPUs via DeepSpeed ZeRO-3 or DDP).

Each experiment:
  1. Student generates rollout y ~ π_θ(·|x) for each OPD prompt.
  2. Query each gated teacher for log π_k(y_t | x, y_{<t}).
  3. Compute per-token reward r_t = log q(y_t) - log π_θ(y_t).
  4. Update student with REINFORCE-style gradient.

Teacher assignment:
  Way 1 (performance): Use whoever scored highest on each skill in the matrix.
  Way 2 (provenance): Use the teacher trained on that domain's data.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import copy
import datetime
import gc
import json
import math
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BIG = pathlib.Path(os.environ.get("BIG", "/home/ajay-stu-acl"))
PROJ = pathlib.Path(os.environ.get("PROJ", "/fsx/ajay-stu/ACL Paper experiments"))

# ── All 11 skills ──
from lang_check import in_requested_language  # noqa: E402

SKILLS = ["Math", "Code", "Length", "Lexical", "Format", "Affix",
          "Hindi", "Bengali", "Tamil", "Telugu", "Evidence"]

# ── Domain → trained teacher (Way 2: provenance-based) ──
DOMAIN_TRAINED_TEACHER = {
    "if":       "T_IF",
    "language": "T_language",
    "evidence": "T_evidence",
    "math":     "T_math",
    "code":     "T_code",
}

from qwen_stop import (  # noqa: E402
    PAD_TOKEN_ID, STOP_TOKEN_IDS, verify as verify_stop_tokens,
)


# ── Skill → domain ──
# Mirrors competence_matrix.json's "domain_of_skill", but normalised to the
# lowercase keys DOMAIN_TRAINED_TEACHER uses: the matrix spells domains
# capitalised ("Math", "IF", "Language"), so looking a skill's domain up in
# DOMAIN_TRAINED_TEACHER without normalising silently returns None.
DOMAIN_OF_SKILL = {
    "Math": "math",
    "Code": "code",
    "Length": "if", "Lexical": "if", "Format": "if", "Affix": "if",
    "Hindi": "language", "Bengali": "language",
    "Tamil": "language", "Telugu": "language",
    "Evidence": "evidence",
}


# ── Model paths ──
# Restored after a region replacement removed them: the four SFT teachers live
# on /home (the node-local NVMe copies recorded in the training summaries are
# gone), and the two off-the-shelf experts come from the HF cache.
TEACHER_PATHS = {
    "T_IF":       str(BIG / "models" / "teachers" / "T_IF"),
    "T_language": str(BIG / "models" / "teachers" / "T_language"),
    "T_evidence": str(BIG / "models" / "teachers" / "T_evidence"),
    "T_gen":      str(BIG / "models" / "teachers" / "T_gen"),
    "T_math":     str(BIG / "models" / "teachers" / "T_math"),
    "T_code":     str(BIG / "models" / "teachers" / "T_code"),
}

BASE_MODEL = str(BIG / "models" / "student_base")


EXPERIMENTS = {
    # exp_name: (description, routing_type)   -- PHASE2_SPEC addendum item 6
    "single_generalist":       ("Distill from T_gen only", "single_gen"),
    "uniform":                 ("1/6 on every teacher", "uniform"),
    "hard_routing_label":      ("One teacher, by LABEL for the highest-w skill",
                                "hard_label"),
    "hard_routing_competence": ("One teacher, by measured COMPETENCE for the "
                                "highest-w skill", "hard_competence"),
    "ls_mopd":                 ("Domain-matrix rank, K=3 at 0.6/0.2/0.2",
                                "ls_mopd"),
    "ours_gated":              ("Per-prompt competence gating", "gated"),
}

# `base` is the student's own initialisation, not a teacher (spec answer 9.1).
TEACHERS = ["T_IF", "T_language", "T_evidence", "T_gen", "T_math", "T_code"]

# Label routing: the teacher nominally responsible for a skill.
SKILL_LABEL_TEACHER = {
    "Math": "T_math", "Code": "T_code", "Evidence": "T_evidence",
    "Length": "T_IF", "Lexical": "T_IF", "Format": "T_IF", "Affix": "T_IF",
    "Hindi": "T_language", "Bengali": "T_language",
    "Tamil": "T_language", "Telugu": "T_language",
}

# Tie-break for the highest-w skill: task > language > IF (spec item 3c).
SKILL_TIE_RANK = {
    "Math": 0, "Code": 0, "Evidence": 0,
    "Hindi": 1, "Bengali": 1, "Tamil": 1, "Telugu": 1,
    "Length": 2, "Lexical": 2, "Format": 2, "Affix": 2,
}

SKILL_DOMAIN_COL = {
    "Math": "Math", "Code": "Code", "Evidence": "Evidence",
    "Length": "IF", "Lexical": "IF", "Format": "IF", "Affix": "IF",
    "Hindi": "Language", "Bengali": "Language",
    "Tamil": "Language", "Telugu": "Language",
}

_SMOKE_MAX = int(os.environ.get("SMOKE_MAX_PROMPTS", "0"))
# Checkpoint cadence. 500 for real runs (the evaluation points);
# the resume test lowers it so the check takes a minute, not half an hour.
_CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "500"))

GATE_TOLERANCE = 1e-9          # spec answer 9.2: boundary teachers are INCLUDED
LS_MOPD_WEIGHTS = [0.6, 0.2, 0.2]


def dominant_skill(skill_vector: Dict[str, float]) -> Optional[str]:
    """Highest-weight skill; ties broken task > language > IF, then by name."""
    if not skill_vector:
        return None
    return sorted(skill_vector.items(),
                  key=lambda kv: (-kv[1], SKILL_TIE_RANK.get(kv[0], 9), kv[0]))[0][0]


def primary_domain(skill_vector: Dict[str, float]) -> str:
    """LS-MOPD category: task domain if present, else language, else IF."""
    cols = {SKILL_DOMAIN_COL.get(s) for s in skill_vector}
    for d in ("Math", "Code", "Evidence"):
        if d in cols:
            return d
    return "Language" if "Language" in cols else "IF"


def load_competence_matrix() -> Dict[str, Dict[str, float]]:
    """The 11-skill matrix, read from disk AT LAUNCH (never hardcoded).

    A file read on purpose: the Math column was re-scored twice on 2026-10-10,
    and a corrected column must not require a code change. Every run prints the
    file's sha256 and records it in the telemetry.
    """
    with open(PROJ / "logs" / "competence_matrix.json") as f:
        data = json.load(f)
    return {t: v for t, v in data["skill_matrix"].items() if t in TEACHERS}


def load_domain_matrix() -> Dict[str, Dict[str, float]]:
    """The 6x5 domain matrix for LS-MOPD, same file, same rule."""
    with open(PROJ / "logs" / "competence_matrix.json") as f:
        data = json.load(f)
    return {t: v for t, v in data["domain_matrix"].items() if t in TEACHERS}


def _normalise(alpha: Dict[str, float]) -> Dict[str, float]:
    alpha = {k: v for k, v in alpha.items() if v > 1e-12}
    tot = sum(alpha.values())
    return {k: v / tot for k, v in alpha.items()} if tot > 0 else {}


def gate_set(skill: str, skill_matrix: Dict[str, Dict[str, float]],
             delta: float) -> List[str]:
    """G_s = {k : C[k,s] >= max_j C[j,s] - delta}, with a 1e-9 tolerance.

    The tolerance matters: Lexical has T_gen 35.4 and T_IF 32.4, exactly delta
    apart, and T_IF must be INSIDE the gate.
    """
    scores = {t: skill_matrix[t].get(skill, 0.0) for t in skill_matrix}
    best = max(scores.values())
    return sorted(t for t, v in scores.items() if v >= best - delta - GATE_TOLERANCE)


def compute_gate_weights(
    skill_vector: Dict[str, float],
    skill_matrix: Dict[str, Dict[str, float]],
    routing_type: str,
    domain: str = "",
    teacher_assignment: str = "",     # kept for signature compatibility; unused
    delta: float = 3.0,
    top_k: int = 3,
    domain_matrix: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """alpha_k(x) for one prompt; always sums to 1 (empty only for no-op runs).

    The Way 1 / Way 2 flag is GONE from ls_mopd and ours_gated: both always use
    measured competence. Label-vs-competence survives only as the two separate
    hard-routing strategies (spec addendum item 6, ruling R4).
    """
    teachers = sorted(skill_matrix)

    if routing_type == "none":
        return {}
    if routing_type == "single_gen":
        return {"T_gen": 1.0}
    if routing_type == "uniform":
        w = 1.0 / len(teachers)
        return {t: w for t in teachers}
    if routing_type == "hard_label":
        sk = dominant_skill(skill_vector)
        t = SKILL_LABEL_TEACHER.get(sk, "T_gen")
        return {t if t in skill_matrix else "T_gen": 1.0}
    if routing_type == "hard_competence":
        sk = dominant_skill(skill_vector)
        if sk is None:
            return {"T_gen": 1.0}
        scores = {t: skill_matrix[t].get(sk, 0.0) for t in teachers}
        best = max(scores.values())
        return {sorted(t for t, v in scores.items()
                       if v >= best - GATE_TOLERANCE)[0]: 1.0}
    if routing_type == "ls_mopd":
        dm = domain_matrix or {}
        col = primary_domain(skill_vector)
        scores = {t: (dm.get(t, {}) or {}).get(col, 0.0) for t in teachers}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return _normalise({t: w for (t, _), w in zip(ranked, LS_MOPD_WEIGHTS)})
    if routing_type == "gated":
        alpha = {t: 0.0 for t in teachers}
        for skill, w_s in skill_vector.items():
            g = gate_set(skill, skill_matrix, delta)
            if not g:
                continue
            for t in g:
                alpha[t] += w_s / len(g)
        return _normalise(alpha)

    raise ValueError(f"Unknown routing type: {routing_type}")


class OPDDataset(Dataset):
    """Dataset for OPD: each item is a prompt with metadata."""

    def __init__(self, path: str):
        self.data = []
        with open(path) as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def build_chat_prompt(prompt: str, domain: str, lang: str | None = None) -> str:
    """Build chat-formatted prompt for generation."""
    if domain == "language" and lang:
        lang_names = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
        system = f"Respond in {lang_names.get(lang, 'Hindi')}."
    else:
        system = "You are a helpful assistant."

    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def save_resume_state(student, optimizer, scheduler, run_name: str, epoch: int,
                      n_batches: int, global_step: int, prompts_done: int,
                      keep: int = 2) -> Optional[pathlib.Path]:
    """A checkpoint that can actually be resumed from.

    Weights alone are not enough: without the optimizer moments, the scheduler
    step and the data position, a resumed run restarts the epoch and re-trains
    on prompts it has already seen. Written to .tmp then renamed, newest `keep`
    retained, and failures are swallowed so a bad save never kills the run.
    """
    import random as _random
    root = pathlib.Path(os.environ.get("OPD_OUTPUT_ROOT", str(BIG))) / "checkpoints" / "phase2" / run_name / "resume"
    tag = f"e{epoch}_p{prompts_done:07d}"
    tmp, final = root / (tag + ".tmp"), root / tag
    try:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(tmp)
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch, "n_batches": n_batches,
            "global_step": global_step, "prompts_done": prompts_done,
            "rng_python": _random.getstate(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_available() else None),
        }, tmp / "resume_state.pt")
        os.replace(tmp, final)
        existing = sorted(d for d in root.iterdir()
                          if d.is_dir() and not d.name.endswith(".tmp"))
        for stale in existing[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)
        print(f"[{run_name}] resume checkpoint -> {final}", flush=True)
        return final
    except Exception as e:  # noqa: BLE001
        print(f"[{run_name}] WARNING: resume save failed: {e}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            torch.cuda.empty_cache(); gc.collect()
        except Exception:
            pass
        return None


def find_resume_state(run_name: str) -> Optional[pathlib.Path]:
    root = pathlib.Path(os.environ.get("OPD_OUTPUT_ROOT", str(BIG))) / "checkpoints" / "phase2" / run_name / "resume"
    if not root.exists():
        return None
    cands = sorted(d for d in root.iterdir()
                   if d.is_dir() and (d / "resume_state.pt").exists())
    return cands[-1] if cands else None


def save_rolling_checkpoint(student, tokenizer, run_name: str, epoch: int,
                            n_batches: int, global_step: int,
                            keep: int = 2,
                            label: Optional[str] = None) -> Optional[pathlib.Path]:
    """Write a mid-epoch weights-only checkpoint, keeping only the newest `keep`.

    Writes to a .tmp dir then renames, so an interrupted save can never be
    mistaken for a good checkpoint. Failures here are logged and swallowed:
    losing a rolling checkpoint must never kill a 90-hour training run.
    """
    if keep < 1:
        return None
    roll_dir = pathlib.Path(os.environ.get("OPD_OUTPUT_ROOT", str(BIG))) / "checkpoints" / "phase2" / run_name / "rolling"
    tag = label or f"e{epoch}_b{n_batches:06d}_s{global_step:06d}"
    final = roll_dir / tag
    tmp = roll_dir / (tag + ".tmp")
    try:
        # Both paths may survive a previous crash or a re-run of the same epoch;
        # os.replace onto a non-empty dir raises, so clear them first.
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        student.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
        with open(tmp / "rolling_state.json", "w") as f:
            json.dump({
                "run_name": run_name,
                "epoch": epoch,
                "n_batches": n_batches,
                "global_step": global_step,
                "weights_only": True,
                "note": "no optimizer state - warm restart only, not an exact resume",
                "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }, f, indent=2)
        os.replace(tmp, final)
        print(f"[{run_name}] rolling checkpoint -> {final} ({time.time()-t0:.0f}s)",
              flush=True)

        # Prune: keep only the newest `keep` complete checkpoints. Ordered by
        # name, not mtime: the tag sorts chronologically (epoch first, then
        # zero-padded batch) and does not depend on shared-filesystem clocks.
        existing = sorted(
            d for d in roll_dir.iterdir()
            if d.is_dir() and not d.name.endswith(".tmp")
            and not d.name.startswith("p")      # keep every 500-prompt point
        )
        for stale in existing[:-keep] if keep > 0 else []:
            shutil.rmtree(stale, ignore_errors=True)
            print(f"[{run_name}] pruned old rolling checkpoint {stale.name}", flush=True)
        return final
    except Exception as e:  # noqa: BLE001
        # A failed save must never take the run down with it. Reclaim anything
        # the partial save pinned (save_pretrained copies weights via CPU and
        # GPU 0 runs within ~1 GiB of full) and carry on training.
        print(f"[{run_name}] WARNING: rolling checkpoint failed: {e}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            torch.cuda.empty_cache()
            gc.collect()
        except Exception:
            pass
        return None


def run_single_experiment(
    exp_name: str,
    routing_type: str,
    teacher_assignment: str,  # "performance" or "provenance"
    skill_matrix: Dict[str, Dict[str, float]],
    train_data: List[Dict],
    dev_data: List[Dict],
    device_student: str = "cuda",
    max_gen_tokens: int = 2048,
    lr: float = 1e-5,
    n_epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 8,
    delta: float = 3.0,
    log_dir: pathlib.Path = PROJ / "logs" / "phase2",
    rolling_hours: float = 4.0,
    rolling_keep: int = 2,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run one OPD experiment end-to-end."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # NOTE: OPD rollouts use HuggingFace generate(), not vLLM. The vLLM
    # import that used to sit here was dead code (zero LLM() calls) and is
    # removed: it implied a crash risk that training does not actually carry.

    # The Way flag is gone (ruling R4), so the run name is just the strategy.
    # monitor.py, the watchdog and the checkpoint paths all key on this name.
    run_name = exp_name
    run_log_dir = log_dir / run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {run_name}")
    print(f"  Routing: {routing_type}, Assignment: {teacher_assignment}")
    print(f"  Train: {len(train_data)}, Dev: {len(dev_data)}")
    print(f"{'='*70}\n")

    # ── Load student tokenizer ──
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    verify_stop_tokens(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = {
        "experiment": run_name,
        "routing_type": routing_type,
        "teacher_assignment": teacher_assignment,
        "train_size": len(train_data),
        "dev_size": len(dev_data),
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if routing_type == "none":
        # Baseline: no distillation, just evaluate base model
        print(f"[{run_name}] Base student baseline — no training needed.")
        results["status"] = "COMPLETE"
        results["note"] = "base student, no distillation"
        results["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with open(run_log_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)
        return results

    # ── Pre-compute gate weights for all prompts ──
    domain_matrix = load_domain_matrix()
    print(f"[{run_name}] Computing gate weights...")
    train_gates = []
    for row in train_data:
        sv = row.get("_skill_vector", {"Math": 1.0})
        domain = row.get("_domain", "math")
        alpha = compute_gate_weights(
            sv, skill_matrix, routing_type, domain,
            teacher_assignment, delta=delta, domain_matrix=domain_matrix,
        )
        train_gates.append(alpha)

    # Determine which teachers are actually needed
    needed_teachers = set()
    for alpha in train_gates:
        needed_teachers.update(alpha.keys())
    needed_teachers = sorted(needed_teachers)
    print(f"[{run_name}] Teachers needed: {needed_teachers}")

    # Save gate weights for reproducibility
    gate_log = []
    for i, (row, alpha) in enumerate(zip(train_data, train_gates)):
        gate_log.append({
            "idx": i,
            "domain": row.get("_domain", "?"),
            "skill_vector": row.get("_skill_vector", {}),
            "alpha": alpha,
        })
    with open(run_log_dir / "gate_weights.jsonl", "w") as f:
        for g in gate_log:
            f.write(json.dumps(g) + "\n")

    print(f"[{run_name}] Loading needed teachers...")
    loaded_teachers = {}
    teacher_gpus = {}
    gpu_id = 1
    for t_name in needed_teachers:
        t_path = TEACHER_PATHS.get(t_name)
        if not t_path and t_name == "base":
            t_path = BASE_MODEL
        if t_path:
            device = f"cuda:{gpu_id}"
            teacher_gpus[t_name] = device
            print(f"[{run_name}] Loading {t_name} to {device}")
            loaded_teachers[t_name] = AutoModelForCausalLM.from_pretrained(
                t_path, torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=True, device_map={'': device},
            )
            loaded_teachers[t_name].eval()
            gpu_id += 1

    # ── Load student model ──
    print(f"[{run_name}] Loading student model to auto...")
    student = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True, device_map="auto",
        # pin the student to the two GPUs teachers do NOT use (teachers take
        # cuda:1..6), so generation doesn't contend with teacher scoring and
        # the shard is only 2-way.
        max_memory={0: "78GiB", 7: "78GiB"},
    )
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)

    # Spec answer 9.4: linear warmup over the first 3% of optimizer steps, then
    # CONSTANT. Constant (not cosine) so an intermediate checkpoint is a valid,
    # comparable model - we evaluate all six runs at a common prompt count.
    total_opt_steps = max(1, (len(train_data) * n_epochs) // (batch_size * grad_accum))
    warmup_steps = max(1, int(0.03 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        return min(1.0, (step + 1) / warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    print(f"[{run_name}] LR {lr}: linear warmup over {warmup_steps} of "
          f"{total_opt_steps} optimizer steps, then constant", flush=True)

    # ── OPD training loop ──
        # ── OPD training loop ──
    global_step = 0
    # policy-gradient stabilisers (the fix for the divergence collapse)
    reward_baseline = 0.0
    reward_std = 1.0
    _rb_decay = 0.95
    _bad_streak = 0

    log_history = []
    # ── telemetry consumed by scripts/monitor.py ──
    tele_path = run_log_dir / "telemetry.jsonl"
    tele_lengths: List[int] = []
    tele_trunc: List[int] = []
    tele_lang_ok: List[int] = []
    tele_reward_sum = tele_reward_sq = 0.0
    tele_reward_n = 0
    tele_gradnorm = float("nan")
    tele_nonfinite: Dict[str, int] = {"rewards": 0, "loss": 0, "grad_norm": 0}
    tele_samples: List[Dict[str, Any]] = []
    prompts_done = 0
    run_started = time.time()
    matrix_sha = hashlib.sha256(
        (PROJ / "logs" / "competence_matrix.json").read_bytes()).hexdigest()
    # Printed so a launch can be checked against the intended matrix.
    print(f"[{run_name}] competence_matrix.json sha256={matrix_sha}", flush=True)
    print(f"[{run_name}] telemetry -> {tele_path}", flush=True)
    last_rolling_save = time.time()
    last_ckpt_bucket = 0
    if rolling_hours > 0:
        print(f"[{run_name}] rolling checkpoints: every {rolling_hours}h, "
              f"keeping newest {rolling_keep}", flush=True)

    # ── resume ──
    resume_from = find_resume_state(run_name) if resume else None
    start_epoch, skip_prompts = 0, 0
    if resume_from is not None:
        st = torch.load(resume_from / "resume_state.pt", map_location="cpu")
        # Read the shards directly rather than instantiating a second model:
        # a CPU-dispatched model cannot use FlashAttention-2 ("You are
        # attempting to use Flash Attention 2.0 with a model dispatched on CPU
        # or disk"), and building a 15 GB CPU copy just to read weights is
        # wasteful. load_state_dict with assign=False copies into the already
        # sharded student in place.
        from safetensors.torch import load_file as _load_safetensors
        idx_f = resume_from / "model.safetensors.index.json"
        shards = (sorted(set(json.loads(idx_f.read_text())["weight_map"].values()))
                  if idx_f.exists() else ["model.safetensors"])
        sd = {}
        for shard in shards:
            sd.update(_load_safetensors(str(resume_from / shard)))
        missing, unexpected = student.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"resume weight mismatch: {len(missing)} missing, "
                f"{len(unexpected)} unexpected (first: {missing[:3]}{unexpected[:3]})")
        del sd
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        global_step = st["global_step"]
        prompts_done = st["prompts_done"]
        start_epoch = st["epoch"] - 1
        skip_prompts = st["prompts_done"]
        import random as _random
        _random.setstate(st["rng_python"])
        torch.set_rng_state(st["rng_torch"])
        if st.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        gc.collect(); torch.cuda.empty_cache()
        # Without this the first log step after a resume sees
        # prompts_done//CKPT_EVERY > 0 and immediately rewrites a 45 GB
        # checkpoint that already exists.
        last_ckpt_bucket = prompts_done // _CKPT_EVERY
        print(f"[{run_name}] RESUMED from {resume_from}: epoch {st['epoch']}, "
              f"{prompts_done} prompts done, step {global_step}, "
              f"ckpt bucket {last_ckpt_bucket}", flush=True)

    for epoch in range(start_epoch, n_epochs):
        epoch_loss = 0.0
        n_batches = 0

        # The builder already emitted a seed-42 stratified order, so epoch 1
        # consumes the file order unchanged - identical for all six strategies.
        # Epoch 2 reshuffles with seed 43, again identically for all six.
        indices = list(range(len(train_data)))
        if epoch > 0:
            random.Random(43 + epoch - 1).shuffle(indices)
            print(f"[{run_name}] epoch {epoch+1}: reshuffled with seed "
                  f"{43 + epoch - 1}", flush=True)
        # On a resume, fast-forward past the prompts already consumed.
        if skip_prompts and epoch == start_epoch:
            indices = indices[skip_prompts:]
            print(f"[{run_name}] skipping {skip_prompts} already-seen prompts",
                  flush=True)
            skip_prompts = 0

        for batch_start in range(0, len(indices), batch_size):
            batch_indices = indices[batch_start:batch_start + batch_size]

            batch_loss = torch.tensor(0.0, device="cuda", dtype=torch.float32)
            n_tokens_batch = 0

            if _SMOKE_MAX and prompts_done >= _SMOKE_MAX:
                print(f"[{run_name}] SMOKE_MAX_PROMPTS={_SMOKE_MAX} reached; "
                      f"stopping cleanly", flush=True)
                break
            for idx in batch_indices:
                row = train_data[idx]
                alpha = train_gates[idx]

                if not alpha:
                    continue

                prompt_text = build_chat_prompt(
                    row["prompt"], row.get("_domain", "math"), row.get("_lang")
                )

                # Student generates rollout
                # Student generates rollout
                inputs = tokenizer(prompt_text, return_tensors="pt",
                                   truncation=True, max_length=2048).to("cuda")
                # dynamic rollout budget: prompt + response <= 4096 (T_math ctx),
                # so answers finish instead of being cut at a fixed cap
                prompt_len_in = inputs["input_ids"].shape[1]
                dyn_max = max(16, min(max_gen_tokens, 4096 - prompt_len_in))

                with torch.no_grad():
                    gen_out = student.generate(
                        **inputs, max_new_tokens=dyn_max,
                        do_sample=True, temperature=0.8, top_p=0.95,
                        return_dict_in_generate=True,
                        # Without these the rollout never stops: <|im_end|> is
                        # not the tokenizer's eos_token, so every sample ran to
                        # max_new_tokens and teachers scored truncated rambles.
                        eos_token_id=STOP_TOKEN_IDS,
                        pad_token_id=PAD_TOKEN_ID,
                    )

                gen_ids = gen_out.sequences[0]
                prompt_len = inputs["input_ids"].shape[1]
                gen_tokens = gen_ids[prompt_len:]

                if len(gen_tokens) == 0:
                    continue

                # Get student log-probs for generated tokens
                full_input = gen_ids.unsqueeze(0)
                student_out = student(full_input, labels=full_input)
                logits = student_out.logits[0, prompt_len - 1:-1, :]  # align with gen_tokens
                student_log_probs = F.log_softmax(logits, dim=-1)
                student_token_log_probs = student_log_probs.gather(
                    1, gen_tokens.unsqueeze(1)
                ).squeeze(1)

                # Get teacher log-probs for generated tokens
                teacher_log_probs_weighted = torch.zeros_like(student_token_log_probs)

                for teacher_name, weight in alpha.items():
                    if teacher_name not in loaded_teachers:
                        continue

                    teacher_model = loaded_teachers[teacher_name]
                    t_device = teacher_gpus[teacher_name]

                    with torch.no_grad():
                        t_out = teacher_model(full_input.to(t_device))
                        t_logits = t_out.logits[0, prompt_len - 1:-1, :]
                        t_log_probs = F.log_softmax(t_logits, dim=-1)
                        t_token_log_probs = t_log_probs.gather(
                            1, gen_tokens.to(t_device).unsqueeze(1)
                        ).squeeze(1)

                    teacher_log_probs_weighted += weight * t_token_log_probs.to(student_token_log_probs.device)

                # Compute per-token reward
                # Per-token reward, centered by an EMA baseline and scaled by
                # EMA std → low-variance policy gradient (missing baseline is
                # what made the previous run diverge).
                rewards = teacher_log_probs_weighted.detach() - student_token_log_probs.detach()
                r_mean = float(rewards.mean())
                r_std = float(rewards.std()) if rewards.numel() > 1 else 0.0
                reward_baseline = _rb_decay * reward_baseline + (1 - _rb_decay) * r_mean
                reward_std = _rb_decay * reward_std + (1 - _rb_decay) * max(r_std, 1e-6)
                advantages = ((rewards - reward_baseline) / (reward_std + 1e-6)).clamp(-10.0, 10.0)
                loss = -(advantages * student_token_log_probs).mean()


                batch_loss += loss.to(batch_loss.device)
                n_tokens_batch += len(gen_tokens)

                # ── telemetry ──
                n_new = int(len(gen_tokens))
                tele_lengths.append(n_new)
                tele_trunc.append(int(n_new >= dyn_max))
                rm = float(rewards.mean().item())
                tele_reward_sum += rm
                tele_reward_sq += rm * rm
                tele_reward_n += 1
                if not torch.isfinite(rewards).all():
                    tele_nonfinite["rewards"] += 1
                if not torch.isfinite(loss):
                    tele_nonfinite["loss"] += 1
                prompts_done += 1
                _lang = row.get("_lang")
                if _lang:
                    _txt = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                    _ok = in_requested_language(_txt, _lang)
                    if _ok is not None:
                        tele_lang_ok.append(int(_ok))
                if prompts_done % 500 == 0 or len(tele_samples) < 3:
                    tele_samples.append({
                        "prompts_done": prompts_done,
                        "domain": row.get("_domain"), "lang": _lang,
                        "skill_vector": row.get("_skill_vector"),
                        "alpha": alpha, "n_new_tokens": n_new,
                        "truncated": bool(n_new >= dyn_max),
                        "rollout": tokenizer.decode(
                            gen_tokens, skip_special_tokens=True)[:1000],
                    })

            if n_tokens_batch > 0:
                batch_loss = batch_loss / max(len(batch_indices), 1)

                # Gradient accumulation
                (batch_loss / grad_accum).backward()

                if (n_batches + 1) % grad_accum == 0:
                    _gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    tele_gradnorm = float(_gn)
                    if not math.isfinite(tele_gradnorm):
                        tele_nonfinite["grad_norm"] += 1
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    # watchdog: stop on divergence before it burns hours
                    if (not math.isfinite(tele_gradnorm) or tele_gradnorm > 100.0
                            or float(batch_loss.item()) < -2.0):
                        _bad_streak += 1
                    else:
                        _bad_streak = 0
                    if _bad_streak >= 10:
                        raise RuntimeError(
                            f"{run_name}: WATCHDOG divergence "
                            f"(grad={tele_gradnorm:.1f}, loss={batch_loss.item():.3f}) "
                            f"for 10 steps")

                epoch_loss += batch_loss.item()
                n_batches += 1

                if n_batches % 10 == 0:
                    avg_loss = epoch_loss / n_batches
                    print(f"[{run_name}] epoch {epoch+1}/{n_epochs}, "
                          f"batch {n_batches}, avg_loss={avg_loss:.4f}, "
                          f"step={global_step}")
                    log_history.append({
                        "epoch": epoch + 1,
                        "batch": n_batches,
                        "loss": avg_loss,
                        "step": global_step,
                        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    })

                    _el = time.time() - run_started
                    _mean = (tele_reward_sum / tele_reward_n) if tele_reward_n else 0.0
                    _var = max((tele_reward_sq / tele_reward_n) - _mean ** 2, 0.0) \
                        if tele_reward_n else 0.0
                    with tele_path.open("a", encoding="utf-8") as _tf:
                        _tf.write(json.dumps({
                            "ts": datetime.datetime.now(
                                datetime.timezone.utc).isoformat(),
                            "run": run_name, "epoch": epoch + 1,
                            "batch": n_batches, "global_step": global_step,
                            "prompts_done": prompts_done,
                            "loss": avg_loss, "grad_norm": tele_gradnorm,
                            "reward_mean": _mean, "reward_std": _var ** 0.5,
                            "rollout_len_mean": (sum(tele_lengths) / len(tele_lengths))
                            if tele_lengths else 0.0,
                            "truncated_pct": (100.0 * sum(tele_trunc) / len(tele_trunc))
                            if tele_trunc else 0.0,
                            "in_language_pct": (100.0 * sum(tele_lang_ok)
                                                / len(tele_lang_ok))
                            if tele_lang_ok else None,
                            "max_gen_tokens": max_gen_tokens,
                            "elapsed_s": _el,
                            "s_per_prompt": (_el / prompts_done) if prompts_done else 0.0,
                            "nonfinite": dict(tele_nonfinite),
                            "matrix_sha256": matrix_sha,
                            "samples": tele_samples[-3:],
                        }, ensure_ascii=False) + "\n")
                    tele_lengths, tele_trunc, tele_lang_ok = [], [], []
                    tele_reward_sum = tele_reward_sq = 0.0
                    tele_reward_n = 0

                    # Evaluation checkpoints every 500 prompts, identical
                    # cadence for all six runs so they can be compared at the
                    # largest count ALL of them reached.
                    if prompts_done // _CKPT_EVERY > last_ckpt_bucket:
                        last_ckpt_bucket = prompts_done // _CKPT_EVERY
                        save_rolling_checkpoint(
                            student, tokenizer, run_name, epoch + 1,
                            n_batches, global_step, keep=rolling_keep,
                            label=f"p{prompts_done:07d}")
                        save_resume_state(student, optimizer, scheduler,
                                          run_name, epoch + 1, n_batches,
                                          global_step, prompts_done)

                    if (rolling_hours > 0 and
                            time.time() - last_rolling_save >= rolling_hours * 3600):
                        save_rolling_checkpoint(
                            student, tokenizer, run_name, epoch + 1,
                            n_batches, global_step, keep=rolling_keep,
                        )
                        last_rolling_save = time.time()

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        print(f"[{run_name}] Epoch {epoch+1} complete. Avg loss: {avg_epoch_loss:.4f}")

        # The smoke and resume tests do not need the big end-of-epoch or final
        # saves: a 7B is ~15 GB each, which made a 20-prompt check take minutes
        # and write 30 GB. Skip them whenever a prompt cap is set.
        if _SMOKE_MAX:
            print(f"[{run_name}] SMOKE: skipping epoch/final checkpoints",
                  flush=True)
            break

        # Save checkpoint
        ckpt_dir = BIG / "checkpoints" / "phase2" / run_name / f"epoch_{epoch+1}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        print(f"[{run_name}] Saved checkpoint to {ckpt_dir}")

    # Final save
    final_dir = BIG / "checkpoints" / "phase2" / run_name / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    results["status"] = "COMPLETE"
    results["final_checkpoint"] = str(final_dir)
    results["global_steps"] = global_step
    results["log_history"] = log_history
    results["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    with open(run_log_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Cleanup
    del student, optimizer
    torch.cuda.empty_cache()
    gc.collect()

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="*", default=None,
                    help="Subset of experiments to run (default: all)")
    ap.add_argument("--ways", nargs="*", default=[""],
                    help="DEPRECATED and ignored: the Way flag was removed "
                         "(ruling R4). Label-vs-competence survives only as "
                         "the two hard-routing strategies.")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--delta", type=float, default=3.0,
                    help="Gate tolerance δ in percentage points")
    ap.add_argument("--max-gen-tokens", type=int, default=2048,
                    help="Uniform 2048 cap (pre-specified protocol). "
                         "Prompts are held to <=2048 so prompt + rollout "
                         "<= 4096, T_math's max_position_embeddings.")
    ap.add_argument("--rolling-ckpt-hours", type=float, default=4.0,
                    help="Mid-epoch checkpoint interval in hours (0 disables)")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore any existing resume checkpoint")
    ap.add_argument("--rolling-keep", type=int, default=2,
                    help="How many rolling checkpoints to retain per run")
    args = ap.parse_args()

    print("="*70)
    print("PHASE 2: Competence-Gated On-Policy Distillation")
    print(f"Started: {datetime.datetime.now(datetime.timezone.utc).isoformat()}")
    print("="*70)

    # Load competence matrix
    skill_matrix = load_competence_matrix()
    print(f"Loaded competence matrix: {len(skill_matrix)} teachers × {len(SKILLS)} skills")

    # Load OPD data
    # The COMPOSITE data, not the superseded single-domain OPD set. The old
    # data/opd/ files are the ones whose prompts had only 8 distinct skill
    # supports, which made ours_gated identical to hard routing on 64% of
    # prompts and is why the first run was cancelled.
    # OPD_DATA_DIR lets the smoke and resume tests point at a tiny copy
    # without touching the real build output.
    comp = pathlib.Path(os.environ.get("OPD_DATA_DIR",
                                       str(BIG / "data" / "opd_composite")))
    opd_train_path = comp / "opd_composite_train.jsonl"
    opd_dev_path = comp / "opd_composite_dev.jsonl"
    print(f"training data: {opd_train_path}", flush=True)

    if not opd_train_path.exists() or opd_train_path.stat().st_size == 0:
        print(f"ERROR: composite train data missing/empty: {opd_train_path}\n"
              f"Run scripts/build_opd_composites.py first.")
        sys.exit(1)
    if not opd_dev_path.exists() or opd_dev_path.stat().st_size == 0:
        print(f"ERROR: composite dev data missing/empty: {opd_dev_path}\n"
              f"Dev drives checkpoint selection; refusing to train without it.")
        sys.exit(1)

    train_data = []
    with open(opd_train_path) as f:
        for line in f:
            train_data.append(json.loads(line))

    dev_data = []
    with open(opd_dev_path) as f:
        for line in f:
            dev_data.append(json.loads(line))

    print(f"OPD data: {len(train_data)} train, {len(dev_data)} dev")

    # Determine experiments to run
    exp_names = args.experiments or list(EXPERIMENTS.keys())

    log_dir = PROJ / "logs" / "phase2"
    log_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for exp_name in exp_names:
        if exp_name not in EXPERIMENTS:
            print(f"WARNING: Unknown experiment {exp_name}, skipping")
            continue

        desc, routing_type = EXPERIMENTS[exp_name]

        for way in ("",):          # the Way flag is gone; one run per strategy
            try:
                result = run_single_experiment(
                    exp_name=exp_name,
                    routing_type=routing_type,
                    teacher_assignment=way,
                    skill_matrix=skill_matrix,
                    train_data=train_data,
                    dev_data=dev_data,
                    lr=args.lr,
                    n_epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    delta=args.delta,
                    max_gen_tokens=args.max_gen_tokens,
                    log_dir=log_dir,
                    rolling_hours=args.rolling_ckpt_hours,
                    rolling_keep=args.rolling_keep,
                    resume=not args.no_resume,
                )
                all_results.append(result)
                print(f"\n✅ {exp_name} ({way}): COMPLETE")
            except Exception as e:
                print(f"\n❌ {exp_name} ({way}): FAILED — {e}")
                import traceback
                traceback.print_exc()
                all_results.append({
                    "experiment": exp_name,
                    "status": "FAILED",
                    "error": str(e),
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })

    # Write final summary
    summary_path = log_dir / "phase2_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "total_experiments": len(all_results),
            "completed": sum(1 for r in all_results if r.get("status") == "COMPLETE"),
            "failed": sum(1 for r in all_results if r.get("status") == "FAILED"),
            "results": all_results,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"PHASE 2 COMPLETE")
    print(f"Results: {summary_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

