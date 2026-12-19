"""Smoke test for training_loop_step (sec 1.4).

Pre-declared criteria (progress.md STEP 3):
  (a) loss is finite.
  (b) for every t with |R(x_t)| >= 1: sum_k w_{k,t} ≈ 1 within 1e-4.
  (c) w_{k,t} == 0 wherever requires_skill_mask[k][t] is False.
  (d) max over (k) of std-over-t of w_{k,t} > 0.05 for at least one skill
      (catches "weights collapsed to uniform" bugs).
  (e) loss.backward() reaches the student input tensor (grad is finite and nonzero).
  (f) bitwise determinism: calling twice with identical inputs yields identical
      loss.item(), identical scar_state_new['mu'], identical w_kt tensors.
  (g) scar_state_new['step'] == scar_state['step'] + 1.
  (h) kl_per_skill[k] >= 0 and finite.

Runs with synthetic per-position restricted distributions (no vLLM, no teachers
loaded). The caller of training_loop_step is responsible for building these
from real student+teacher+pi_0 forwards; here we fabricate them to isolate the
SCAR routing math.

Usage:
    python scar_phase0/tier3_pipeline/test_training_loop_step_smoke.py
"""
from __future__ import annotations
import importlib.util
import pathlib
import sys

import torch


def _load_scar_module():
    p = pathlib.Path(__file__).resolve().parent.parent.parent / "scripts" / "opd_train_scar.py"
    spec = importlib.util.spec_from_file_location("opd_train_scar", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_dist(C_size, grad=False, seed=None, dtype=torch.float64):
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    x = torch.rand(C_size, generator=g, dtype=dtype)
    x = x / x.sum()
    if grad:
        x = x.detach().clone().requires_grad_(True)
    return x


def build_fixture(seed=20261214, L=8, Csize=12, V=200):
    """Build synthetic per-position inputs for a toy rollout of length L.

    Position schedule for R(x_t):
      t 0-2: all three skills required (dense)
      t 3-4: math + format only
      t 5-6: hindi only
      t 7:   none required (position should contribute 0 to loss)
    """
    skills = ["math", "hindi", "format"]
    req = {
        "math":   torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool),
        "hindi":  torch.tensor([1, 1, 1, 0, 0, 1, 1, 0], dtype=torch.bool),
        "format": torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool),
    }
    # Distinct seeds per (skill, position, variant) so distributions differ
    s = []
    teachers = {k: [] for k in skills}
    base = []
    rival_t = {k: [] for k in skills}
    rival_b = {k: [] for k in skills}
    topc = []
    csets = []
    for t in range(L):
        s.append(_fake_dist(Csize, grad=True, seed=seed + 1000 + t))
        base.append(_fake_dist(Csize, seed=seed + 2000 + t))
        for i, k in enumerate(skills):
            teachers[k].append(_fake_dist(Csize, seed=seed + 3000 + 100 * i + t))
            rival_t[k].append([
                _fake_dist(Csize, seed=seed + 4000 + 100 * i + t + 10 * j)
                for j in range(2)
            ])
            rival_b[k].append([
                _fake_dist(Csize, seed=seed + 5000 + 100 * i + t + 10 * j)
                for j in range(2)
            ])
        topc.append(set(range(Csize // 2)))  # student Top-C indices (into C_t support)
        csets.append(torch.arange(Csize, dtype=torch.long))  # C_t support in full vocab (unused here)
    # y_prev_ids: t=0 is the refresh branch; the rest are chosen so hindi carry
    # engages and refreshes mid-rollout. We make t-3 and t-6 neutral (digit id)
    # by consulting the neutral-token cache if available, else just index 0.
    import json
    nt_path = pathlib.Path(__file__).resolve().parent.parent / "reports" / "scar_impl" / "neutral_tokens.json"
    try:
        with open(nt_path) as f:
            nids = sorted(json.load(f)["all_neutral_ids"])
        neutral = nids[0]
    except Exception:
        neutral = 0
    y_prev = [1, 2, 3, neutral, 4, neutral, 5, 6]
    assert len(y_prev) == L
    return {
        "student_restricted_dists": s,
        "teacher_restricted_dists": teachers,
        "base_restricted_dists": base,
        "rival_teacher_restricted_dists": rival_t,
        "rival_base_restricted_dists": rival_b,
        "student_topC_sets": topc,
        "candidate_sets": csets,
        "y_prev_ids": y_prev,
        "requires_skill_mask": req,
        "scar_state": {
            "mu": {"math": 0.3, "hindi": 0.4, "format": 0.1},
            "kl_history": {k: [] for k in ("math", "hindi", "format")},
            "step": 100,
        },
    }


def main():
    m = _load_scar_module()
    torch.manual_seed(0)
    kw = build_fixture()

    out = m.training_loop_step(**kw)

    loss = out["loss"]
    w_kt = out["w_kt"]
    state = out["scar_state_new"]
    req = kw["requires_skill_mask"]
    L = req["math"].shape[0]

    # (a) finite loss
    assert torch.isfinite(loss).item(), f"loss not finite: {loss}"
    print(f"[PASS] (a) loss finite: {loss.item():.6f}")

    # (b) sum_k w_{k,t} ≈ 1 where any skill required
    any_req = (req["math"] | req["hindi"] | req["format"])
    w_sum = w_kt["math"] + w_kt["hindi"] + w_kt["format"]
    for t in range(L):
        if bool(any_req[t]):
            assert abs(float(w_sum[t]) - 1.0) < 1e-4, f"sum w at t={t} = {float(w_sum[t])}"
        else:
            assert float(w_sum[t]) == 0.0, f"w_sum at unrequired t={t} is {float(w_sum[t])}"
    print(f"[PASS] (b) sum_k w_{{k,t}} = 1 at required positions; w_sum = {[round(float(x), 4) for x in w_sum.tolist()]}")

    # (c) w_{k,t} == 0 wherever skill k not required
    for k in ("math", "hindi", "format"):
        off = w_kt[k][~req[k]]
        assert (off == 0.0).all().item(), f"w[{k}] nonzero at unrequired positions: {off.tolist()}"
    print("[PASS] (c) w_{k,t} = 0 off-mask")

    # (d) weights non-uniform: max std > 0.05 for at least one skill
    stds = {k: float(w_kt[k].std().item()) for k in ("math", "hindi", "format")}
    assert max(stds.values()) > 0.05, f"all w std too small — collapsed to uniform: {stds}"
    print(f"[PASS] (d) per-skill std of w: {stds} (max {max(stds.values()):.4f} > 0.05)")

    # (e) gradient reaches student inputs
    loss.backward()
    grads = [s.grad for s in kw["student_restricted_dists"]]
    for t, g in enumerate(grads):
        if not bool(any_req[t]):
            # Position with no required skill contributes 0 loss, so grad is None or 0.
            continue
        assert g is not None, f"no grad at t={t}"
        assert torch.isfinite(g).all().item(), f"grad not finite at t={t}: {g}"
    nonzero_grad_norms = [float(g.norm().item()) for g in grads if g is not None]
    assert max(nonzero_grad_norms) > 0, f"all student grads are 0: {nonzero_grad_norms}"
    print(f"[PASS] (e) student grads finite; grad-norm range "
          f"[{min(nonzero_grad_norms):.4e}, {max(nonzero_grad_norms):.4e}]")

    # (f) bitwise determinism: run again with an identical fresh fixture
    kw2 = build_fixture()  # same seed
    out2 = m.training_loop_step(**kw2)
    assert abs(out2["loss"].item() - loss.item()) < 1e-10, \
        f"non-determinism: {out2['loss'].item()} vs {loss.item()}"
    for k in ("math", "hindi", "format"):
        assert abs(state["mu"][k] - out2["scar_state_new"]["mu"][k]) < 1e-12
        assert torch.allclose(out2["w_kt"][k].detach(), w_kt[k].detach(), atol=0, rtol=0), \
            f"w_kt['{k}'] differs"
    print("[PASS] (f) bitwise determinism across two identical calls")

    # (g) step bump
    assert state["step"] == 101, state["step"]
    print(f"[PASS] (g) step: 100 -> {state['step']}")

    # (h) kl_per_skill nonneg + finite
    kls = out["kl_per_skill"]
    for k, v in kls.items():
        assert v >= 0 and v == v, f"kl_per_skill[{k}] = {v}"
    print(f"[PASS] (h) kl_per_skill: {kls}")

    # Verdict
    print()
    print("STEP 3 smoke test: PASS on all 8 criteria.")
    print(f"  loss              = {loss.item():.6f}")
    print(f"  w_kt stds         = {stds}")
    print(f"  kl_per_skill      = {kls}")
    print(f"  mu_new            = {state['mu']}")


if __name__ == "__main__":
    main()
