"""Check 5 — loss uses teachers.

Pre-declared criterion (scar_phase0/progress.md):
  Perturb ONE teacher's logit at ONE position by epsilon, rebuild T_t, re-backprop.
  PASS iff ||d L1 - d L0||_F / ||d L0||_F  >=  0.001.
  Also run epsilon = 0.01 in addition to 0.1 (per user 2026-12-14). Yellow if
  0.1 passes but 0.01 fails.

Synthetic setup:
  - 'student' = a tiny 2-layer MLP (V in, V out) so that backprop produces a
    meaningful gradient tensor and ||grad||_F has non-trivial dynamic range.
  - V=16, B=1, L=4, R_x = {math, hindi}, C=5.
  - Teacher logits are fixed synthetic tensors.
  - w = {math: 0.6, hindi: 0.4}; both detached.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import torch

PROJ = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments")
sys.path.insert(0, str(PROJ / "scripts"))
from opd_train_scar import build_candidate_set, poe_target, loss_reverse_kl

OUT = PROJ / "scar_phase0" / "reports" / "check5"
OUT.mkdir(parents=True, exist_ok=True)

V = 16
L = 4
C = 5
R_x = ["math", "hindi"]

torch.manual_seed(0)
teacher_logits_base = {
    "math":  torch.randn(V),
    "hindi": torch.randn(V),
}


class TinyStudent(torch.nn.Module):
    def __init__(self, V: int):
        super().__init__()
        self.linear1 = torch.nn.Linear(V, 32)
        self.linear2 = torch.nn.Linear(32, V)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(inp)))


def grad_norm(model: torch.nn.Module) -> float:
    n = 0.0
    for p in model.parameters():
        if p.grad is not None:
            n += (p.grad ** 2).sum().item()
    return float(n ** 0.5)


def grad_vec(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.view(-1) for p in model.parameters() if p.grad is not None])


def forward_and_loss(model: TinyStudent, inp: torch.Tensor,
                     teacher_logits_per_skill: dict,
                     w_kt: dict) -> torch.Tensor:
    """Build C_t, restrict, compute PoE target, return reverse-KL loss."""
    student_logits_full = model(inp)                        # (L, V)
    p_t_list, T_t_list = [], []
    for t in range(L):
        s_logits = student_logits_full[t]                   # (V,)
        c_t = build_candidate_set(s_logits, teacher_logits_per_skill, R_x, C=C)
        # Restrict + renormalise
        p_t = torch.softmax(s_logits[c_t], dim=-1)          # (|C_t|,)
        q_per_skill = {k: torch.softmax(teacher_logits_per_skill[k][c_t], dim=-1)
                       for k in R_x}
        T_t = poe_target(q_per_skill, w_kt, R_x)
        p_t_list.append(p_t)
        T_t_list.append(T_t)
    # pad to common |C_t| for a batch-shaped tensor
    max_C = max(p.shape[0] for p in p_t_list)
    def pad(p):
        if p.shape[0] == max_C:
            return p
        return torch.cat([p, torch.zeros(max_C - p.shape[0])])
    p_batch = torch.stack([pad(p) for p in p_t_list]).unsqueeze(0)  # (1, L, max_C)
    T_batch = torch.stack([pad(T) for T in T_t_list]).unsqueeze(0).detach()
    loss = loss_reverse_kl(p_batch, T_batch)
    return loss


def run_one(epsilon: float) -> dict:
    """Return raw numbers for one epsilon value."""
    torch.manual_seed(0)
    model = TinyStudent(V)
    w_kt = {"math": torch.tensor(0.6), "hindi": torch.tensor(0.4)}
    inp = torch.randn(L, V)

    # L0: unperturbed
    model.zero_grad()
    L0 = forward_and_loss(model, inp, teacher_logits_base, w_kt)
    L0.backward()
    g0 = grad_vec(model).clone()
    gn0 = g0.norm().item()

    # L1: perturb ONE teacher logit at ONE position by epsilon.
    # Use position t=1, teacher='math', vocab index guaranteed to be in C_t
    # (deliberately pick a high-ranked student token so it's in C_t for sure).
    with torch.no_grad():
        inp_logits = model(inp)
    student_top = inp_logits[1].argmax().item()
    perturbed = {
        "math":  teacher_logits_base["math"].clone(),
        "hindi": teacher_logits_base["hindi"].clone(),
    }
    perturbed["math"][student_top] = perturbed["math"][student_top] + float(epsilon)

    model.zero_grad()
    L1 = forward_and_loss(model, inp, perturbed, w_kt)
    L1.backward()
    g1 = grad_vec(model).clone()
    gn1 = g1.norm().item()

    rel_delta = (g1 - g0).norm().item() / max(gn0, 1e-12)

    return {
        "epsilon": epsilon,
        "L0": float(L0.item()),
        "L1": float(L1.item()),
        "grad_norm_L0": gn0,
        "grad_norm_L1": gn1,
        "relative_grad_delta": rel_delta,
        "pass": rel_delta >= 0.001,
    }


def main():
    t0 = time.time()
    results = []
    for eps in (0.1, 0.01):
        r = run_one(eps)
        results.append(r)
        print(f"eps={eps}: rel_grad_delta={r['relative_grad_delta']:.6e}  "
              f"L0={r['L0']:.6f} L1={r['L1']:.6f}  "
              f"|g0|={r['grad_norm_L0']:.6f} |g1|={r['grad_norm_L1']:.6f}  "
              f"pass={r['pass']}", flush=True)

    r_01 = results[0]
    r_001 = results[1]
    status = "GREEN" if (r_01["pass"] and r_001["pass"]) else \
             "YELLOW" if (r_01["pass"] and not r_001["pass"]) else \
             "RED"

    verdict = {
        "pre_declared_threshold": 0.001,
        "results": results,
        "status": status,
        "pass": r_01["pass"] and r_001["pass"],  # strict PASS requires both
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"\n==> Check 5 status: {status}  (strict PASS requires both epsilons)")
    print(f"elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
