"""
opd_train_async.py — Self-contained async OPD trainer.

Does NOT import opd_train. Reuses only the constants and the small helpers
(`load_competence_matrix`, `load_domain_matrix`, `compute_gate_weights`,
`build_chat_prompt`, `save_resume_state`, `find_resume_state`,
`save_rolling_checkpoint`) from opd_train, which are safe (they don't mutate
state and don't collide with the running sync baseline).

Loop:
  stage G (thread) : generate batch j+1 on a frozen student replica
  stage S (main)   : score & update batch j on the live student

Lag:
  --lag 0 : queue size 1, replica synced right after each optimiser step.
            Generator can't run ahead → sequential batched.
  --lag 1 : queue size 2, generator runs one batch ahead.
            One-step off-policy; corrected by importance ratio
            ρ = exp(logp_new.detach() - logp_old).clamp(max=is_clip).

Fixes relative to the sync baseline:
  - Stops at turn markers (<|im_start|>, \\nuser\\n, \\nassistant\\n,
    \\nsystem\\n) via HF generate's stop_strings.
  - Post-hoc trims decoded text at the first marker and appends <|im_end|>
    so the student receives gradient on the stop token.
  - Truncated := no EOS AND no marker (i.e., real max-length hit).
  - Student sharded on 2 GPUs; replica on a spare GPU (or last teacher GPU
    if no spare); teachers one GPU each; frozen.

Usage:
    # 2s, no GPU
    python opd_train_async.py --selftest

    # smoke on a free node (~1h)
    SMOKE_MAX_PROMPTS=100 python opd_train_async.py \\
        --exp single_generalist --lag 1 --epochs 1 --student-gpus 0,7

    # full
    python opd_train_async.py --exp single_generalist --lag 1 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Import ONLY the stateless helpers from opd_train (safe for baseline1).
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opd_train import (                                        # noqa: E402
    BIG, BASE_MODEL, TEACHER_PATHS, TEACHERS, EXPERIMENTS,
    SKILLS, DOMAIN_OF_SKILL, SKILL_DOMAIN_COL,
    load_competence_matrix, load_domain_matrix,
    compute_gate_weights, build_chat_prompt,
    save_resume_state, find_resume_state, save_rolling_checkpoint,
)
# Stop-token module used by opd_train (line 63).
from qwen_stop import (                                       # noqa: E402
    PAD_TOKEN_ID, STOP_TOKEN_IDS, verify as verify_stop_tokens,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TURN_MARKERS = ["<|im_start|>", "\nuser\n", "\nassistant\n", "\nsystem\n"]
IM_END_ID = 151645            # Qwen2.5 <|im_end|>
OUTPUT_ROOT = Path(os.environ.get("OPD_OUTPUT_ROOT", str(BIG)))
LOG_ROOT = OUTPUT_ROOT / "logs"
CKPT_ROOT = OUTPUT_ROOT / "checkpoints" / "phase2"


@dataclass
class AsyncCfg:
    exp: str
    lag: int
    epochs: int
    student_gpus: Tuple[int, ...]
    is_clip: float = 2.0
    student_init: Optional[str] = None   # path to SFT warmup checkpoint
    batch: int = 2                       # training batch (gradient path)
    gen_batch: int = 8                   # generation batch (speed only)
    grad_accum: int = 8
    max_gen: int = 1024     # was 768; +256 cut truncation ~half
    max_prompt: int = 2048  # prompt+gen=3072 < T_math ctx 4096
    # Fix D (2026-11-02): single_generalist showed a sustained pre-clip gnorm
    # explosion (10k-200k) with lr=1e-5 / adv_clip=10 / grad_clip=1.0 and the
    # watchdog had to abort twice. Lower lr, tighter advantage clip, tighter
    # grad clip. Watchdog thresholds are unchanged: they measure pre-clip
    # gnorm, so grad_clip does not affect the trigger.
    lr: float = 3e-6
    warmup_frac: float = 0.03
    temperature: float = 0.8
    top_p: float = 0.95
    watchdog_gnorm: float = 100.0        # pre-clip norm above this: step skipped
    watchdog_loss: float = -2.0
    watchdog_streak: int = 10            # 10 consecutive bad -> abort
    ckpt_every_prompts: int = 500        # resume ckpt (newest 2 kept)
    milestone_every_prompts: int = 2000  # weights kept permanently
    rolling_ckpt_hours: float = 4.0
    ema_decay: float = 0.95
    adv_clip: float = 5.0
    grad_clip: float = 0.5
    teachers_per_gpu: int = 2
    student_max_mem: str = "78GiB"


class EMAStats:
    def __init__(self, decay: float):
        self.decay = decay
        self.mean: Optional[float] = None
        self.std: Optional[float] = None

    def update(self, r: torch.Tensor):
        if r.numel() == 0 or not torch.isfinite(r).all():
            return  # never pollute EMA with NaN/Inf
        m = float(r.mean())
        # Population std (unbiased=False): a 1-token rollout gives 0, not
        # NaN. The unbiased std of one element is NaN, and Python's
        # max(nan, 1e-6) returns nan — that is what killed the first run.
        s = float(r.std(unbiased=False)) if r.numel() > 1 else 0.0
        s = max(s, 1e-6)
        if not (math.isfinite(m) and math.isfinite(s)):
            return
        if self.mean is None:
            self.mean, self.std = m, s
        else:
            d = self.decay
            self.mean = d * self.mean + (1 - d) * m
            self.std = d * self.std + (1 - d) * s


# ---------------------------------------------------------------------------
# Teacher GPU assignment (match opd_train's convention)
# ---------------------------------------------------------------------------

def teacher_gpus_for(exp: str, student_gpus: Tuple[int, ...],
                     teachers_per_gpu: int = 2) -> Dict[str, int]:
    """Assign teachers to GPUs, packing multiple teachers per GPU.

    Each 7B teacher in bf16 is ~15 GB, so 2 per 80GB H100 fits comfortably
    (~30 GB used, ~50 GB free for KV cache during scoring).
    """
    needed = _teachers_used_by(exp)
    all_gpus = list(range(torch.cuda.device_count()))
    avail = [g for g in all_gpus if g not in set(student_gpus)]
    gpus_needed = (len(needed) + teachers_per_gpu - 1) // teachers_per_gpu
    if len(avail) < gpus_needed:
        raise RuntimeError(
            f"need {gpus_needed} GPUs for {len(needed)} teachers "
            f"({teachers_per_gpu}/GPU); only {len(avail)} free after "
            f"student shards {student_gpus}")
    return {t: avail[i // teachers_per_gpu]
            for i, t in enumerate(sorted(needed))}


def _teachers_used_by(exp: str) -> List[str]:
    """Which teachers this strategy actually touches."""
    if exp == "single_generalist":
        return ["T_gen"]
    if exp == "uniform":
        return list(TEACHERS)
    # Routing strategies may pick any of the 6 at runtime.
    return list(TEACHERS)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    verify_stop_tokens(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_student(gpus: Tuple[int, ...], init_path: Optional[str] = None,
                  max_mem: str = "78GiB"):
    """Load student from init_path (warmup checkpoint) if given, else base."""
    from transformers import AutoModelForCausalLM
    path = init_path or BASE_MODEL
    print(f"[load] student from {path} (max_mem={max_mem})", flush=True)
    mm = {int(g): max_mem for g in gpus}
    m = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True, device_map="auto",
        max_memory=mm, low_cpu_mem_usage=True)
    m.train()
    return m


def load_teachers(exp: str, student_gpus: Tuple[int, ...],
                   teachers_per_gpu: int = 2):
    from transformers import AutoModelForCausalLM
    assign = teacher_gpus_for(exp, student_gpus, teachers_per_gpu)
    out = {}
    for name, gpu in assign.items():
        print(f"[load] {name} -> cuda:{gpu}", flush=True)
        out[name] = AutoModelForCausalLM.from_pretrained(
            TEACHER_PATHS[name], dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True, device_map={"": f"cuda:{gpu}"},
            low_cpu_mem_usage=True)
        out[name].eval()
        for p in out[name].parameters():
            p.requires_grad_(False)
    return out, assign


# ---------------------------------------------------------------------------
# Data (replicate OPDDataset — one line per JSON row)
# ---------------------------------------------------------------------------

def load_opd_data() -> Tuple[List[dict], List[dict]]:
    data_dir = Path(os.environ.get("OPD_DATA_DIR",
                                   BIG / "data" / "student_train"))
    train_p = data_dir / "opd_composite_train.jsonl"
    dev_p = data_dir / "opd_composite_dev.jsonl"
    train = [json.loads(l) for l in train_p.open()]
    dev = [json.loads(l) for l in dev_p.open()]
    print(f"[data] train={len(train)} dev={len(dev)}", flush=True)
    return train, dev


# ---------------------------------------------------------------------------
# Student replica (behaviour policy)
# ---------------------------------------------------------------------------

class StudentReplica:
    def __init__(self, like_model, tok, gpu: int, dtype,
                 init_path: Optional[str] = None):
        from transformers import AutoModelForCausalLM
        self.gpu = gpu
        self.tok = tok
        self.device = f"cuda:{gpu}"
        self.lock = threading.Lock()
        self.version = 0
        path = init_path or BASE_MODEL
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map={"": self.device},
            low_cpu_mem_usage=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.sync_from(like_model)

    @torch.no_grad()
    def sync_from(self, live_model):
        sd = {k: v.detach().to(self.device, non_blocking=True)
              for k, v in live_model.state_dict().items()}
        # Pre-sync NaN check on a representative tensor — if the live
        # student has gone NaN, we must not propagate it to the replica.
        for name, t in sd.items():
            if not torch.isfinite(t).all():
                raise RuntimeError(
                    f"sync_from: non-finite values in {name} — "
                    f"training has diverged; stop and resume from last "
                    f"good checkpoint")
        with self.lock:
            self.model.load_state_dict(sd, strict=False)
            self.version += 1

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], cfg: AsyncCfg
                       ) -> List[dict]:
        tok = self.tok
        tok.padding_side = "left"
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=cfg.max_prompt)
        input_ids = enc.input_ids.to(self.device)
        attn = enc.attention_mask.to(self.device)
        prompt_lens = attn.sum(dim=1).tolist()

        with self.lock:
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=cfg.max_gen,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                eos_token_id=STOP_TOKEN_IDS,
                pad_token_id=tok.pad_token_id,
                stop_strings=TURN_MARKERS,
                tokenizer=tok,
                return_dict_in_generate=True,
                output_scores=True,
            )

        full_ids = out.sequences
        logits = torch.stack(out.scores, dim=1)                   # [B,T,V]
        log_probs = torch.log_softmax(logits.float(), dim=-1)

        # Fix A: a degenerate/NaN logit (bf16 overflow on OOD inputs) can make
        # torch.multinomial emit an id outside [0, V). The next generate step
        # feeds that id into F.embedding and the device goes into assert state
        # (indexSelectLargeIndex). Clamp any OOB id back to PAD before it is
        # consumed anywhere else.
        V = self.model.config.vocab_size
        oob = (full_ids >= V) | (full_ids < 0)
        if bool(oob.any()):
            print(f"[async] WARN replica produced {int(oob.sum())} OOB "
                  f"token ids (vocab={V}); clamping to pad={PAD_TOKEN_ID}",
                  flush=True)
            full_ids = full_ids.masked_fill(oob, PAD_TOKEN_ID)

        results = []
        prompt_len = input_ids.shape[1]
        for b in range(len(prompts)):
            gen_ids = full_ids[b, prompt_len:]
            # Cut at first STOP token.
            end = len(gen_ids)
            for i, t in enumerate(gen_ids.tolist()):
                if t in STOP_TOKEN_IDS:
                    end = i + 1
                    break
            new_ids = gen_ids[:end]
            lp_old = log_probs[b, :end].gather(
                -1, new_ids.unsqueeze(-1)).squeeze(-1)

            # Marker trim on decoded text.
            text = tok.decode(new_ids, skip_special_tokens=False)
            cut_idx = _first_marker_index(text)
            truncated = True
            if cut_idx is not None:
                cut_text = text[:cut_idx]
                cut_ids = tok(cut_text, add_special_tokens=False).input_ids
                if 0 < len(cut_ids) <= len(new_ids):
                    new_ids = new_ids[:len(cut_ids)]
                    lp_old = lp_old[:len(cut_ids)]
                    new_ids = torch.cat([
                        new_ids,
                        torch.tensor([IM_END_ID], device=new_ids.device)])
                    lp_old = torch.cat([
                        lp_old, torch.zeros(1, device=lp_old.device)])
                    truncated = False
            elif end < cfg.max_gen:
                truncated = False

            results.append({
                "prompt_ids": input_ids[b, -prompt_lens[b]:].cpu(),
                "new_ids": new_ids.cpu(),
                "logp_old": lp_old.cpu(),
                "truncated": truncated,
                "n_prompt": int(prompt_lens[b]),
                "n_new": int(new_ids.shape[0]),
                "replica_version": self.version,
            })
        return results


def _first_marker_index(text: str) -> Optional[int]:
    best = None
    for m in TURN_MARKERS:
        i = text.find(m)
        if i >= 0 and (best is None or i < best):
            best = i
    return best


# ---------------------------------------------------------------------------
# Teacher-forced log-prob on the student / a teacher
# ---------------------------------------------------------------------------

def _token_logprobs(model, prompt_ids: torch.Tensor, new_ids: torch.Tensor,
                    tok) -> torch.Tensor:
    """Return log pi(y_t | prompt, y_<t) for t=1..n_new.

    Mirrors opd_train lines 696–716: concat prompt+new, forward once,
    slice logits [prompt_len-1 : -1], log_softmax, gather on new_ids.
    """
    dev = next(model.parameters()).device
    full = torch.cat([prompt_ids.to(dev), new_ids.to(dev)]).unsqueeze(0)
    attn = torch.ones_like(full)
    # Fix B: hard range check before the forward. If this ever fires, it
    # points squarely at the generator having emitted an OOB id (which
    # Fix A should have already clamped). Cheap sync; cheaper than a crash.
    V = model.config.vocab_size
    assert 0 <= int(full.min()) and int(full.max()) < V, (
        f"token id out of range: [{int(full.min())}, {int(full.max())}] "
        f"vs vocab {V}")
    out = model(input_ids=full, attention_mask=attn, use_cache=False)
    prompt_len = prompt_ids.shape[0]
    logits = out.logits[0, prompt_len - 1:-1, :]                   # [T,V]
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, new_ids.to(dev).unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class LagPipeline:
    def __init__(self, replica: StudentReplica, batches, cfg: AsyncCfg):
        self.replica = replica
        self.batches = list(batches)
        self.cfg = cfg
        self.queue: Queue = Queue(maxsize=cfg.lag + 1)
        self.cond = threading.Condition()
        self.synced_batch = -1
        self.stop_flag = False
        self.exc: Optional[BaseException] = None

    def mark_synced(self, batch_j: int):
        with self.cond:
            self.synced_batch = max(self.synced_batch, batch_j)
            self.cond.notify_all()

    def _producer(self):
        try:
            for j, batch in enumerate(self.batches):
                with self.cond:
                    while (not self.stop_flag and
                           self.synced_batch < j - self.cfg.lag - 1):
                        self.cond.wait(timeout=5.0)
                    if self.stop_flag:
                        return
                t0 = time.time()
                outs = self.replica.generate_batch(
                    [build_chat_prompt(p["prompt"],
                                       p.get("_domain", "math"),
                                       p.get("_lang"))
                     for p in batch], self.cfg)
                t_gen = time.time() - t0
                stale = max(0, j - self.synced_batch - 1)
                self.queue.put({"j": j, "batch": batch, "outs": outs,
                                "t_gen": t_gen, "staleness": stale})
        except BaseException as e:
            self.exc = e
            self.queue.put(None)

    def start(self):
        self.thread = threading.Thread(target=self._producer, daemon=True)
        self.thread.start()

    def stop(self):
        with self.cond:
            self.stop_flag = True
            self.cond.notify_all()


# ---------------------------------------------------------------------------
# Self-test (no GPU)
# ---------------------------------------------------------------------------

def selftest():
    class FakeReplica:
        def __init__(self):
            self.lock = threading.Lock()
            self.version = 0
        def sync_from(self, _):
            with self.lock:
                self.version += 1
        def generate_batch(self, prompts, cfg):
            time.sleep(0.10)
            return [{"ok": True} for _ in prompts]

    batches = [[{"prompt": f"p{i}_{b}"} for b in range(4)]
               for i in range(10)]

    def run(lag):
        cfg = AsyncCfg(exp="x", lag=lag, epochs=1,
                       student_gpus=(0, 0))
        rep = FakeReplica()
        pipe = LagPipeline(rep, batches, cfg)
        pipe.start()
        t0 = time.time()
        ms = 0
        for _ in range(len(batches)):
            item = pipe.queue.get()
            assert item is not None, "producer crashed"
            ms = max(ms, item["staleness"])
            time.sleep(0.08)
            rep.sync_from(None)
            pipe.mark_synced(item["j"])
        return time.time() - t0, ms

    t0, s0 = run(0)
    t1, s1 = run(1)
    print(f"[selftest] lag=0 t={t0:.3f}s max_stale={s0}")
    print(f"[selftest] lag=1 t={t1:.3f}s max_stale={s1} "
          f"speedup={t0/t1:.2f}x")
    assert s0 == 0, f"lag=0 staleness must be 0, got {s0}"
    assert s1 <= 1, f"lag=1 staleness must be <=1, got {s1}"
    assert t1 < t0 * 0.9, "no overlap speedup under lag=1"
    print("[selftest] OK")


# ---------------------------------------------------------------------------
# Train loop
# ---------------------------------------------------------------------------

def train(cfg: AsyncCfg):
    print(f"[async] exp={cfg.exp} lag={cfg.lag} "
          f"student_gpus={cfg.student_gpus}", flush=True)

    matrix = load_competence_matrix()
    dom_matrix = load_domain_matrix()
    tok = load_tokenizer()
    student = load_student(cfg.student_gpus, init_path=cfg.student_init,
                            max_mem=cfg.student_max_mem)
    print("[load] teachers ...", flush=True)
    teachers, teacher_assign = load_teachers(cfg.exp, cfg.student_gpus,
                                              cfg.teachers_per_gpu)

    train_data, _ = load_opd_data()
    smoke = int(os.environ.get("SMOKE_MAX_PROMPTS", "0") or 0)
    if smoke > 0:
        # Dataset is NOT stratified; last 8k has no 'evidence' or 'if'.
        # Deterministic shuffle (seed 42, same across all strategies) so
        # a cap at N prompts gets a balanced mix.
        rng = random.Random(42)
        train_data = list(train_data)
        rng.shuffle(train_data)
        train_data = train_data[:smoke]
        from collections import Counter
        dist = Counter(r.get("_domain", "?") for r in train_data)
        print(f"[async] SMOKE_MAX_PROMPTS={smoke}, domains={dict(dist)}",
              flush=True)

    # Spare GPU for the replica.
    taken = set(cfg.student_gpus) | set(teacher_assign.values())
    all_gpus = list(range(torch.cuda.device_count()))
    spare = next((g for g in all_gpus if g not in taken),
                 max(cfg.student_gpus))
    print(f"[async] replica gpu={spare}", flush=True)
    # The generator thread gets its OWN tokenizer instance: a HF fast
    # tokenizer shared across threads can raise "Already borrowed".
    replica = StudentReplica(student, load_tokenizer(), spare,
                             dtype=torch.bfloat16,
                             init_path=cfg.student_init)

    # Optimiser + LR schedule (warmup then cosine decay to 10% of peak).
    optim = torch.optim.AdamW(student.parameters(), lr=cfg.lr)
    total_steps = max(1, (len(train_data) * cfg.epochs) //
                      (cfg.batch * cfg.grad_accum))
    warmup = max(1, int(total_steps * cfg.warmup_frac))
    def _lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, _lr_lambda)
    print(f"[async] LR schedule: warmup={warmup} steps, then cosine decay "
          f"over {total_steps} total steps (peak={cfg.lr}, min={cfg.lr*0.1:.1e})",
          flush=True)

    # Batches: group of `gen_batch` prompts generated together, then
    # consumed internally in `batch`-sized training sub-batches.
    def mk(data):
        for i in range(0, len(data), cfg.gen_batch):
            yield data[i:i + cfg.gen_batch]
    batches = []
    for _ in range(cfg.epochs):
        batches.extend(mk(train_data))

    # Resume.
    run_name = f"{cfg.exp}_async" + os.environ.get("OPD_RUN_SUFFIX", "")
    telem_path = LOG_ROOT / "phase2" / run_name / "telemetry.jsonl"
    telem_path.parent.mkdir(parents=True, exist_ok=True)
    start_batch = 0
    resume_prompts = 0
    resume_step = 0
    resume = find_resume_state(run_name)
    if resume is not None:
        print(f"[async] resuming from {resume}", flush=True)
        # Load the student weights from the checkpoint dir (saved by
        # opd_train's save_resume_state via save_pretrained).
        from safetensors.torch import load_file as _load_safetensors
        idx_f = resume / "model.safetensors.index.json"
        shards = (sorted(set(json.loads(idx_f.read_text())
                             ["weight_map"].values()))
                  if idx_f.exists() else ["model.safetensors"])
        sd = {}
        for shard in shards:
            sd.update(_load_safetensors(str(resume / shard)))
        missing, unexpected = student.load_state_dict(sd, strict=False)
        if missing:
            print(f"[async] WARN resume missing: {len(missing)}", flush=True)
        del sd
        state = torch.load(resume / "resume_state.pt", map_location="cpu")
        optim.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        # Loading optimizer/scheduler state restores the OLD lr; force the
        # configured one so a resume always trains at cfg.lr.
        for pg in optim.param_groups:
            pg["initial_lr"] = cfg.lr
        sched.base_lrs = [cfg.lr for _ in optim.param_groups]
        for pg, lam in zip(optim.param_groups, sched.lr_lambdas):
            pg["lr"] = cfg.lr * lam(sched.last_epoch)
        resume_prompts = int(state.get("prompts_done", 0))
        resume_step = int(state.get("global_step", 0))
        start_batch = resume_prompts // cfg.gen_batch
        print(f"[async] resumed: prompts={resume_prompts} "
              f"step={resume_step} batch={start_batch}", flush=True)
        # Also sync the replica to the loaded weights.
        replica.sync_from(student)
    batches = batches[start_batch:]

    student_device = next(student.parameters()).device
    ema = EMAStats(decay=cfg.ema_decay)
    bad = deque(maxlen=cfg.watchdog_streak)

    # Rolling skip-rate tracker: if >5 skips in 500 prompts, halve lr once.
    skip_window = deque(maxlen=500)
    lr_halved = False

    pipe = LagPipeline(replica, batches, cfg)
    pipe.start()
    t_start = time.time()
    last_ckpt = t_start
    global_step = resume_step
    prompts_done = resume_prompts
    accum_box = [0]
    last_ckpt_bucket = prompts_done // cfg.ckpt_every_prompts
    last_ms_bucket = prompts_done // cfg.milestone_every_prompts

    try:
        for seen in range(len(batches)):
            tw0 = time.time()
            item = pipe.queue.get()
            t_wait = time.time() - tw0
            if item is None:
                if pipe.exc:
                    raise pipe.exc
                break

            ts0 = time.time()
            n_steps, telem = _score_and_update(
                student, student_device, teachers, teacher_assign,
                matrix, dom_matrix, tok, item["batch"], item["outs"],
                cfg, ema, optim, accum_box, bad)
            t_su = time.time() - ts0

            for _ in range(n_steps):
                sched.step()
            global_step += n_steps
            prompts_done += len(item["outs"])

            # Sync replica only when at least one real optimiser step
            # happened this batch — otherwise the replica == live student.
            if n_steps > 0:
                replica.sync_from(student)
            pipe.mark_synced(item["j"])

            telem.update({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S+00:00",
                                    time.gmtime()),
                "run": run_name, "epoch": 1,
                "batch": start_batch + seen + 1,
                "global_step": global_step,
                "prompts_done": prompts_done,
                "lr": optim.param_groups[0]["lr"],
                "t_gen": item["t_gen"],
                "t_score_update": t_su,
                "t_wait": t_wait,
                "staleness": item["staleness"],
                "elapsed_s": time.time() - t_start,
                "s_per_prompt": (time.time() - t_start) /
                                 max(1, prompts_done),
            })
            with telem_path.open("a") as f:
                f.write(json.dumps(telem) + "\n")

            # Rolling skip-rate check: track gnorm skips over last 500 prompts.
            gnorm_val = telem.get("grad_norm")
            was_skip = (gnorm_val is not None and gnorm_val > cfg.watchdog_gnorm)
            for _ in range(len(item["outs"])):
                skip_window.append(1 if was_skip else 0)
            if len(skip_window) >= 200 and not lr_halved:
                skip_rate = sum(skip_window) / len(skip_window) * 100
                if skip_rate > 1.0:
                    new_lr = optim.param_groups[0]["lr"] * 0.5
                    for pg in optim.param_groups:
                        pg["lr"] = new_lr
                        pg["initial_lr"] = new_lr
                    sched.base_lrs = [new_lr for _ in optim.param_groups]
                    lr_halved = True
                    print(f"[async] AUTO-LR: skip rate {skip_rate:.1f}% > 1% "
                          f"in last {len(skip_window)} prompts — "
                          f"halved lr to {new_lr:.1e}", flush=True)

            # Save resume checkpoint when we cross a 500-prompt boundary.
            cur_bucket = prompts_done // cfg.ckpt_every_prompts
            if cur_bucket > last_ckpt_bucket:
                last_ckpt_bucket = cur_bucket
                try:
                    save_resume_state(student, optim, sched, run_name,
                                      epoch=1,
                                      n_batches=start_batch + seen + 1,
                                      global_step=global_step,
                                      prompts_done=prompts_done)
                except Exception as e:
                    print(f"[async] WARN resume save failed: {e}",
                          flush=True)
            # Milestone (weights only, kept permanently): every 2000 prompts,
            # so all strategies can be evaluated at a common prompt count.
            cur_ms = prompts_done // cfg.milestone_every_prompts
            if cur_ms > last_ms_bucket:
                last_ms_bucket = cur_ms
                try:
                    save_rolling_checkpoint(
                        student, tok, run_name, epoch=1,
                        n_batches=start_batch + seen + 1,
                        global_step=global_step,
                        label=f"p{prompts_done:07d}")
                except Exception as e:
                    print(f"[async] WARN milestone save failed: {e}",
                          flush=True)
            # Rolling (weights only) checkpoint every N hours.
            if (time.time() - last_ckpt) > cfg.rolling_ckpt_hours * 3600:
                try:
                    save_rolling_checkpoint(student, tok, run_name,
                                            epoch=1,
                                            n_batches=start_batch + seen + 1,
                                            global_step=global_step)
                except Exception as e:
                    print(f"[async] WARN rolling save failed: {e}",
                          flush=True)
                last_ckpt = time.time()
    finally:
        pipe.stop()

    # Final model (only reached when the loop finishes normally).
    final_dir = CKPT_ROOT / run_name / "final"
    if smoke > 0:
        print("[async] SMOKE: skipping final save", flush=True)
    else:
        try:
            final_dir.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(final_dir)
            tok.save_pretrained(final_dir)
            print(f"[async] final model -> {final_dir}", flush=True)
        except Exception as e:
            print(f"[async] WARN final save failed: {e}", flush=True)

    print(f"[async] done. prompts={prompts_done} steps={global_step}",
          flush=True)


_step_gnorm_last = [0.0]  # module-level, updated on every optim.step()


def _score_and_update(student, student_device, teachers, teacher_assign,
                      matrix, dom_matrix, tok, batch, outs, cfg,
                      ema: EMAStats, optim, accum_box, bad):
    """accum_box is a 1-element list used as a mutable counter so caller
    sees updates. Returns (n_steps_taken, telemetry)."""
    losses, rewards, ratios = [], [], []
    n_steps = 0
    for ex, out in zip(batch, outs):
        if out["n_new"] == 0:
            continue
        # Map experiment name → routing_type (per EXPERIMENTS in opd_train).
        routing_type = EXPERIMENTS[cfg.exp][1]
        alpha = compute_gate_weights(
            ex.get("_skill_vector", {}),
            matrix,
            routing_type,
            domain=ex.get("_domain", ""),
            domain_matrix=dom_matrix,
        )

        prompt_ids = out["prompt_ids"]
        new_ids = out["new_ids"]
        # Behaviour log-probs can be -inf for a token outside the top-p
        # nucleus (e.g. a pad after a stop). That only means rho hits the
        # clip (2.0), as before - sanitise instead of treating it as bad.
        logp_old = torch.nan_to_num(
            out["logp_old"].to(student_device).float(),
            nan=0.0, posinf=0.0, neginf=-50.0)

        # Teacher mixture log q (detached).
        log_q = None
        bad_teacher = False
        for name, w in alpha.items():
            if w == 0.0 or name not in teachers:
                continue
            with torch.no_grad():
                lp_k = _token_logprobs(teachers[name], prompt_ids,
                                       new_ids, tok)
            lp_k = lp_k.to(student_device)
            # Fix C: catch non-finite teacher logprobs BEFORE touching the
            # student forward. The later finite-check at line ~760 only
            # triggers after the student has already run, which is both
            # wasted work and the window where the device assert fires.
            if not torch.isfinite(lp_k).all():
                print(f"[async] WARN non-finite teacher logp from {name}; "
                      f"skipping prompt", flush=True)
                bad_teacher = True
                break
            log_q = lp_k * w if log_q is None else log_q + lp_k * w
        if bad_teacher or log_q is None:
            continue

        # Student log pi (grads flow).
        logp_new = _token_logprobs(student, prompt_ids, new_ids, tok)

        r = (log_q - logp_new.detach()).detach()

        # Guard: if forward produced NaN/Inf (replica weights going bad),
        # skip without poisoning EMA or gradients.
        if (not torch.isfinite(r).all() or
                not torch.isfinite(logp_new).all()):
            print(f"[async] WARN non-finite forward, skipping prompt",
                  flush=True)
            bad.append(1)
            if sum(bad) >= cfg.watchdog_streak:
                raise RuntimeError(
                    f"watchdog: {cfg.watchdog_streak} bad forwards")
            continue

        ema.update(r)
        if ema.mean is None:      # EMA not initialised yet (rare edge)
            continue
        adv = ((r - ema.mean) / (ema.std + 1e-6)).clamp(
            -cfg.adv_clip, cfg.adv_clip)
        rho = torch.exp(logp_new.detach() - logp_old).clamp(
            max=cfg.is_clip)

        # Effective batch = batch x grad_accum = 16 prompts per optimiser
        # step (same as the sync baseline / spec).
        pps = cfg.batch * cfg.grad_accum
        loss = -(rho * adv * logp_new).mean() / pps

        # Final guard on the computed loss itself.
        if not torch.isfinite(loss):
            print(f"[async] WARN non-finite loss, skipping prompt",
                  flush=True)
            optim.zero_grad(set_to_none=True)
            accum_box[0] = 0
            bad.append(1)
            if sum(bad) >= cfg.watchdog_streak:
                raise RuntimeError(
                    f"watchdog: {cfg.watchdog_streak} bad steps")
            continue

        loss.backward()

        losses.append(float(loss) * pps)
        rewards.append(float(r.mean()))
        ratios.append(float(rho.mean()))

        # Step once 16 prompts (batch x grad_accum) have been backwarded.
        accum_box[0] += 1
        if accum_box[0] >= pps:
            # Pre-clip grad norm — this is the real telemetry number and
            # the quantity the watchdog must check EVERY STEP.
            last_gnorm = float(torch.nn.utils.clip_grad_norm_(
                student.parameters(), max_norm=cfg.grad_clip))
            _step_gnorm_last[0] = last_gnorm

            # Hard safety: if gnorm is non-finite OR exceeds hard limit,
            # skip the step. zero_grad discards the bad gradients.
            if (not math.isfinite(last_gnorm) or
                    last_gnorm > cfg.watchdog_gnorm):
                print(f"[async] WARN gnorm={last_gnorm:.1f} > "
                      f"{cfg.watchdog_gnorm} — skipping step",
                      flush=True)
                optim.zero_grad(set_to_none=True)
                accum_box[0] = 0
                bad.append(1)
                if sum(bad) >= cfg.watchdog_streak:
                    raise RuntimeError(
                        f"watchdog: {cfg.watchdog_streak} bad steps "
                        f"(gnorm={last_gnorm:.2f})")
                continue

            optim.step()
            optim.zero_grad(set_to_none=True)
            accum_box[0] = 0
            n_steps += 1
            bad.append(0)

    # grad_norm telemetry: pre-clip norm of the step taken in this call,
    # or None if no step happened (a step now spans 2 generation batches).
    gnorm = _step_gnorm_last[0] if n_steps > 0 else None
    mean_loss = sum(losses) / len(losses) if losses else 0.0

    # Loss-divergence watchdog (spec: loss < -2 counts as bad).
    if losses and mean_loss < cfg.watchdog_loss:
        bad.append(1)
        if sum(bad) >= cfg.watchdog_streak:
            raise RuntimeError(
                f"watchdog: loss {mean_loss:.3f} < {cfg.watchdog_loss}")

    return n_steps, {
        "loss": mean_loss,
        "grad_norm": gnorm,
        "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "ratio_mean": sum(ratios) / len(ratios) if ratios else 1.0,
        "rollout_len_mean": sum(o["n_new"] for o in outs) / len(outs),
        "truncated_pct": 100.0 * sum(o["truncated"] for o in outs) /
                         len(outs),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="single_generalist",
                    choices=list(EXPERIMENTS.keys()))
    ap.add_argument("--lag", type=int, default=1, choices=[0, 1])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--student-gpus", default="0,6,7",
                    help="GPUs to shard student across (comma-separated). "
                         "More shards = faster forward. For "
                         "single_generalist (1 teacher) use 3+. For "
                         "ours_gated/uniform (6 teachers) use 0,7.")
    ap.add_argument("--is-clip", type=float, default=2.0)
    ap.add_argument("--student-init", default=None,
                    help="Path to SFT warmup checkpoint. "
                         "Defaults to BASE_MODEL if not given.")
    ap.add_argument("--gen-batch", type=int, default=8,
                    help="Prompts per generation call (speed only; does "
                         "not affect learning dynamics). 8 for "
                         "1-teacher strategies, 4 for 6-teacher.")
    ap.add_argument("--max-gen", type=int, default=1024,
                    help="Max new tokens per rollout. Lower if OOM.")
    ap.add_argument("--teachers-per-gpu", type=int, default=None,
                    help="How many teachers to pack per GPU. "
                         "2 for H100 80GB, 6 for H200 141GB.")
    ap.add_argument("--student-max-mem", default=None,
                    help="Max memory per student GPU shard (e.g. '120GiB' "
                         "for H200). Defaults to 78GiB.")
    # Stability knobs, overridable per run instead of hardcoded per
    # experiment. Defaults match AsyncCfg so existing invocations are
    # unaffected; hard/single-teacher routing experiments (hard_routing_*)
    # see larger teacher-switch-induced gradient spikes than
    # single_generalist and may need these tightened further (see
    # progress.md baseline2 post-mortem).
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--adv-clip", type=float, default=None,
                    help="Clamp on normalised advantage; the main lever on "
                         "pre-clip grad norm (lr does NOT affect it).")
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--watchdog-streak", type=int, default=None,
                    help="Consecutive over-threshold steps before abort.")
    # Checkpoint-cadence knobs. Each full checkpoint is ~15 GB; milestones
    # are kept PERMANENTLY, so the default (every 2000 prompts) writes
    # ~60 GB over an 8000-prompt run on top of the rotating resume/rolling
    # copies. On a tight disk, raise --milestone-every-prompts (e.g. to
    # 8000 = only the final milestone) to avoid "No space left on device",
    # which aborted checkpoint saves in the first baseline2 run.
    ap.add_argument("--ckpt-every-prompts", type=int, default=None,
                    help="Resume-checkpoint cadence (newest 2 kept).")
    ap.add_argument("--milestone-every-prompts", type=int, default=None,
                    help="Permanent weights-only checkpoint cadence.")
    ap.add_argument("--rolling-ckpt-hours", type=float, default=None,
                    help="Time-based rolling checkpoint cadence (newest 2).")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    gpus = tuple(int(x) for x in args.student_gpus.split(","))
    overrides = {}
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.adv_clip is not None:
        overrides["adv_clip"] = args.adv_clip
    if args.grad_clip is not None:
        overrides["grad_clip"] = args.grad_clip
    if args.watchdog_streak is not None:
        overrides["watchdog_streak"] = args.watchdog_streak
    if args.ckpt_every_prompts is not None:
        overrides["ckpt_every_prompts"] = args.ckpt_every_prompts
    if args.milestone_every_prompts is not None:
        overrides["milestone_every_prompts"] = args.milestone_every_prompts
    if args.rolling_ckpt_hours is not None:
        overrides["rolling_ckpt_hours"] = args.rolling_ckpt_hours
    if args.teachers_per_gpu is not None:
        overrides["teachers_per_gpu"] = args.teachers_per_gpu
    if args.student_max_mem is not None:
        overrides["student_max_mem"] = args.student_max_mem
    train(AsyncCfg(exp=args.exp, lag=args.lag, epochs=args.epochs,
                   student_gpus=gpus, is_clip=args.is_clip,
                   student_init=args.student_init,
                   gen_batch=args.gen_batch,
                   max_gen=args.max_gen, **overrides))


if __name__ == "__main__":
    main()