"""CPU dry-run of training_loop_step @ batch=1, no_grad, synthetic tensors.

Item 3 of G5's waiting list (user 2026-12-14):
> Dry-run training_loop_step forward pass on CPU at batch=1, no gradients,
> just to catch shape/dtype bugs before the GPU runs. Use tiny synthetic
> tensors, not real models. Smoke-only.

This is distinct from the earlier STEP-3 synthetic smoke in that:
  * runs under venv_scar (torch 2.4.0+cu121, Python 3.11.18) — the env that
    will host CHECK 7/10/11;
  * uses `torch.no_grad()` top-level (no loss.backward() call);
  * uses the tiniest possible fixture (L=4, |C_t|=4, V doesn't matter) so
    the entire step completes in < 0.1s on CPU;
  * explicitly enumerates dtypes/device/shape/contiguity invariants to catch
    anything the venv-level torch might accept differently.

Expected output: one PASS line per invariant. Any failure STOPs the chain.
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


def _fake_dist(C_size, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(C_size, generator=g, dtype=dtype)
    return (x / x.sum()).clone()


def main():
    scar = _load_scar_module()

    # Minimal fixture: L=4 positions, |C_t|=4, 3 skills.
    L = 4
    C = 4
    skills = ["math", "hindi", "format"]
    req = {
        "math":   torch.tensor([1, 1, 1, 0], dtype=torch.bool),
        "hindi":  torch.tensor([1, 1, 0, 0], dtype=torch.bool),
        "format": torch.tensor([1, 0, 1, 0], dtype=torch.bool),
    }
    # Synthetic distributions. Note: the dry run uses no_grad, so even though
    # training_loop_step would normally receive `requires_grad=True` student
    # distributions, under torch.no_grad() the autograd graph is skipped and
    # the function must still produce a numerically valid loss + w_kt.
    students = [_fake_dist(C, 100 + t) for t in range(L)]
    teachers = {k: [_fake_dist(C, 200 + 10*i + t) for t in range(L)]
                for i, k in enumerate(skills)}
    base_r  = [_fake_dist(C, 300 + t) for t in range(L)]
    rival_t = {k: [[_fake_dist(C, 400 + 100*i + 10*t + j) for j in range(2)]
                   for t in range(L)]
               for i, k in enumerate(skills)}
    rival_b = {k: [[_fake_dist(C, 500 + 100*i + 10*t + j) for j in range(2)]
                   for t in range(L)]
               for i, k in enumerate(skills)}
    topc = [set(range(C//2)) for _ in range(L)]
    cset = [torch.arange(C, dtype=torch.long) for _ in range(L)]
    y_prev = [1, 2, 3, 4]  # all non-neutral (test case: hindi-carry shouldn't refresh)

    scar_state = {
        "mu": {"math": 0.2, "hindi": 0.3, "format": 0.1},
        "kl_history": {k: [] for k in skills},
        "step": 42,
    }

    device = torch.device("cpu")
    for t in range(L):
        students[t] = students[t].to(device)
        base_r[t] = base_r[t].to(device)
    for k in skills:
        for t in range(L):
            teachers[k][t] = teachers[k][t].to(device)
            rival_t[k][t] = [r.to(device) for r in rival_t[k][t]]
            rival_b[k][t] = [r.to(device) for r in rival_b[k][t]]

    with torch.no_grad():
        out = scar.training_loop_step(
            student_restricted_dists=students,
            teacher_restricted_dists=teachers,
            base_restricted_dists=base_r,
            rival_teacher_restricted_dists=rival_t,
            rival_base_restricted_dists=rival_b,
            student_topC_sets=topc,
            candidate_sets=cset,
            y_prev_ids=y_prev,
            requires_skill_mask=req,
            scar_state=scar_state,
        )

    # Invariant 1: loss is a scalar tensor, finite, on CPU.
    loss = out["loss"]
    assert loss.dim() == 0, f"loss not scalar: {loss.shape}"
    assert loss.device.type == "cpu", f"loss on {loss.device}, expected cpu"
    assert torch.isfinite(loss).item(), f"loss not finite: {loss}"
    print(f"[PASS] loss scalar/CPU/finite: {loss.item():.6f}")

    # Invariant 2: w_kt tensors have shape (L,), dtype==students' dtype, on CPU.
    for k in skills:
        w = out["w_kt"][k]
        assert w.shape == (L,), f"w[{k}] shape {w.shape}, expected ({L},)"
        assert w.dtype == students[0].dtype, f"w[{k}] dtype {w.dtype} != students[0].dtype {students[0].dtype}"
        assert w.device.type == "cpu"
        assert not w.requires_grad, f"w[{k}] should be detached"
    print(f"[PASS] w_kt tensors: shape (L,), dtype {students[0].dtype}, detached, CPU")

    # Invariant 3: sum_k w_{k,t} = 1 at positions with any required skill.
    any_req = torch.stack([req[k] for k in skills]).any(dim=0)
    w_sum = sum(out["w_kt"][k] for k in skills)
    for t in range(L):
        if bool(any_req[t]):
            assert abs(float(w_sum[t]) - 1.0) < 1e-4, f"t={t}: sum = {float(w_sum[t])}"
        else:
            assert float(w_sum[t]) == 0.0, f"t={t}: expected 0, got {float(w_sum[t])}"
    print(f"[PASS] sum_k w_kt per position: {[round(float(x), 4) for x in w_sum.tolist()]}")

    # Invariant 4: off-mask zeros.
    for k in skills:
        off = out["w_kt"][k][~req[k]]
        assert (off == 0.0).all().item(), f"w[{k}] nonzero off-mask: {off.tolist()}"
    print("[PASS] w_kt off-mask = 0")

    # Invariant 5: step bump and mu finite.
    state = out["scar_state_new"]
    assert state["step"] == 43, f"step bump wrong: {state['step']}"
    for k, v in state["mu"].items():
        assert v == v and v != float("inf"), f"mu[{k}] = {v}"
    print(f"[PASS] step: 42 -> {state['step']}; mu_new = {state['mu']}")

    # Invariant 6: no_grad honored — loss has no grad_fn.
    assert loss.grad_fn is None, f"loss has grad_fn under no_grad: {loss.grad_fn}"
    print("[PASS] no_grad honored (loss.grad_fn is None)")

    # Invariant 7: no NaN or Inf anywhere.
    def _check(x, name):
        if torch.is_tensor(x):
            assert torch.isfinite(x).all().item(), f"{name} has NaN/Inf"
    _check(loss, "loss")
    for k in skills:
        _check(out["w_kt"][k], f"w_kt[{k}]")
        _check(out["A_hat"][k], f"A_hat[{k}]")
        _check(out["A_db"][k], f"A_db[{k}]")
        _check(out["A_raw"][k], f"A_raw[{k}]")
    print("[PASS] no NaN/Inf in loss/w_kt/A_* tensors")

    print()
    print("CPU dry-run: PASS on all 7 invariants.")
    print(f"  loss              = {loss.item():.6f}")
    print(f"  w_kt (per skill)  = {{")
    for k in skills:
        print(f"    {k!r}: {[round(float(x), 4) for x in out['w_kt'][k].tolist()]}")
    print(f"  }}")
    print(f"  kl_per_skill      = {out['kl_per_skill']}")
    print(f"  state.step        = 42 -> {state['step']}")
    print(f"  state.mu          = {state['mu']}")


if __name__ == "__main__":
    main()
