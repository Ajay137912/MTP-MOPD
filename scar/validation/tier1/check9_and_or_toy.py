"""
CHECK 9 — AND (PoE) vs OR (mixture) toy test, with user-specified numbers.

User-provided discriminating distributions (replaces the earlier spec-contradictory
version):

            Teacher_1   Teacher_2   Teacher_3
Token A:      0.35        0.35        0.35       <- balanced; PoE loves it
Token B:      0.60        0.55        0.05       <- two teachers love it; OR loves it
Token C:      0.03        0.05        0.55
Token D:      0.02        0.05        0.05
Sums:         1.00        1.00        1.00

Expected outcome (per user):
   PoE:  T_A ∝ 0.35**3 = 0.042875  ;  T_B ∝ 0.60*0.55*0.05 = 0.0165    -> A wins
   OR:   M_A = (0.35+0.35+0.35)/3 = 0.35 ; M_B = (0.60+0.55+0.05)/3 ≈ 0.40 -> B wins

Pass: argmax(T_PoE) == A AND argmax(T_mix) == B.
Dumps full 4-vocab distributions to reports/check9/.
Does NOT print its own PASS/FAIL — human recomputes from the dump.
"""
from __future__ import annotations
import json, pathlib
import numpy as np

OUT = pathlib.Path("/mnt/md0/ajay/MTP1_experiment/mtp-experiments/scar_phase0/reports/check9")
OUT.mkdir(parents=True, exist_ok=True)

TOKENS = ["A", "B", "C", "D"]
# Row-per-token, columns per teacher
Q = np.array([
    [0.35, 0.35, 0.35],  # A
    [0.60, 0.55, 0.05],  # B
    [0.03, 0.05, 0.55],  # C
    [0.02, 0.05, 0.05],  # D
], dtype=np.float64)

# Sanity: each teacher's column must sum to 1.
col_sums = Q.sum(axis=0)
assert np.allclose(col_sums, 1.0, atol=1e-12), f"columns not simplex: {col_sums}"

K = Q.shape[1]        # 3 teachers
V = Q.shape[0]        # 4 tokens
W = np.full(K, 1.0 / K)  # uniform weights 1/3

# --- AND / PoE target: T(v) ∝ Π_k q_k(v)^{w_k}, uniform weights ---
# log T(v) = Σ_k w_k * log q_k(v); exponentiate and normalise.
logQ = np.log(Q)                                  # [V, K]
log_T_unnorm = logQ @ W                           # [V]
T_PoE_unnorm = np.exp(log_T_unnorm)
T_PoE = T_PoE_unnorm / T_PoE_unnorm.sum()

# --- OR / arithmetic mixture target: M(v) = Σ_k w_k * q_k(v) ---
T_mix = Q @ W                                     # already normalised since each col sums to 1 and w's sum to 1

# --- Raw dump ---
out = {
    "teacher_distributions_Q[v,k]": Q.tolist(),
    "column_sums_check":              col_sums.tolist(),
    "weights_uniform":                W.tolist(),
    "PoE_unnormalised_products":      T_PoE_unnorm.tolist(),
    "PoE_normalised":                 T_PoE.tolist(),
    "mixture":                        T_mix.tolist(),
    "tokens":                         TOKENS,
    "PoE_argmax":                     TOKENS[int(np.argmax(T_PoE))],
    "mixture_argmax":                 TOKENS[int(np.argmax(T_mix))],
}
(OUT / "toy_result.json").write_text(json.dumps(out, indent=2))

# --- Raw print (no PASS verdict printed) ---
print("=== Teacher distributions (rows=tokens, cols=teachers) ===")
for v, tok in enumerate(TOKENS):
    print(f"  {tok}: " + "  ".join(f"T{k+1}={Q[v,k]:.4f}" for k in range(K)))
print(f"  column sums (each must be 1.0): {col_sums}")

print("\n=== PoE (AND) target, uniform weights 1/3 ===")
print(f"  unnormalised products: {T_PoE_unnorm}")
print(f"  normalised distribution:")
for v, tok in enumerate(TOKENS):
    print(f"    T_PoE({tok}) = {T_PoE[v]:.6f}")
print(f"  argmax = {TOKENS[int(np.argmax(T_PoE))]}")

print("\n=== Mixture (OR) target, uniform weights 1/3 ===")
for v, tok in enumerate(TOKENS):
    print(f"    T_mix({tok}) = {T_mix[v]:.6f}")
print(f"  argmax = {TOKENS[int(np.argmax(T_mix))]}")

print(f"\nFiles written to {OUT}")
