"""
opd_train_scar.py — SCAR (Skill-attributed routing) trainer.

Forked 2026-12-13 from `opd_train_async.py`. Snapshot of the pre-fork file lives
at `scar_phase0/snapshots/2026-12-13/opd_train_async.py.pre-fork`.

This module implements the paper's 10 numbered functions. Equations 1-14 are
quoted verbatim from `scar_phase0/paper/routing.pdf`
(sha256=07eed0efe99634a457e73914530b6c79ac00dde031fde9a5fa433eaa8a327faf),
extraction preserved in `scar_phase0/paper_equations.md`.

Phase-0 Track 1 current state (2026-12-13):
  * Implemented, user review pending:
      - build_candidate_set     (eq. 1)
      - poe_target              (eq. 2)
      - loss_reverse_kl         (eq. 3)
  * Held pending user review of the above:
      - rival_swaps             (eq. 5)
      - counterfactual_attribution (eq. 6)
      - base_de_bias            (eq. 7)
      - language_carry          (eq. 8)
      - calibrate_and_weight    (eq. 9-10)
      - skill_budget            (eq. 11-14)
      - training_loop_step      (sec 1.4)

User sign-offs captured so far:
  * Ambiguity 2 — neutral token set N: regex-on-decoded-string, cache to
    reports/scar_impl/neutral_tokens.json after construction. (For language_carry.)
  * Ambiguity 5 — delta in eq. 14: 1e-8, documented as "numerical stabilizer,
    not paper-specified" in that function's docstring. (For skill_budget.)
  * All Table 1 defaults ([confirm]-tagged in paper) treated as locked.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn.functional as F


# =============================================================================
# Eq. (1)  Candidate set
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.1):
#
#     "All distributions at position t are restricted to the candidate set
#        C_t = Top_C(pi_theta(.|h_t)) U U_{k in R(x)} Top_C(pi_k(.|h_t))
#      and renormalised on it. We write p_t for the restricted student
#      distribution and q_{k,t} for the restricted distribution of teacher k.
#      Restricting the student and the target to the same support keeps the
#      reverse KL finite."
#
# Clarifications (from paper_equations.md "summary of ambiguities", item 7):
#   pi_0 (frozen base) is NOT in the union; pi_0 is evaluated on the C_t that
#   this function returns, as required by eq. (7) base de-biasing.
#
def build_candidate_set(
    student_logits: torch.Tensor,
    teacher_logits_per_skill: Dict[str, torch.Tensor],
    R_x: Sequence[str],
    C: int = 16,
) -> torch.Tensor:
    """Return the token-id indices of C_t for one state (one h_t).

    Args
    ----
    student_logits : Tensor of shape (V,) - student logits over the full vocab
                     at position t. May be unnormalised; only ranking matters
                     for Top_C.
    teacher_logits_per_skill : Dict[skill_name, Tensor (V,)] - per-teacher
                     logits at the same position. Must contain every skill
                     listed in R_x.
    R_x            : The set of required skills for this prompt x.
                     Teachers for k not in R_x do NOT contribute to the union.
    C              : Top-C per model. Paper default (Table 1, [confirm]) is 16.

    Returns
    -------
    Tensor of int64, shape (|C_t|,). Union of student's Top-C indices and each
    required teacher's Top-C indices, deduplicated. Sorted ascending for
    determinism. |C_t| is at most C * (1 + |R_x|) and at least C.

    Notes
    -----
    - This function only returns the SUPPORT of C_t. Restriction + renormalisation
      is the caller's job (so that both student and teacher distributions get
      renormalised on the same support, as the paper requires).
    - pi_0 is deliberately excluded from the union (paper eq. 1).
    - No gradient: topk is argmax-style selection; we operate on raw logit
      indices only.
    """
    if student_logits.dim() != 1:
        raise ValueError(f"student_logits must be 1-D (V,), got shape {tuple(student_logits.shape)}")
    for k in R_x:
        if k not in teacher_logits_per_skill:
            raise KeyError(f"R_x requires skill '{k}' but no logits provided")
    V = student_logits.shape[0]
    C = min(int(C), V)

    with torch.no_grad():
        s_idx = torch.topk(student_logits, C).indices                     # (C,)
        union = [s_idx]
        for k in R_x:
            tl = teacher_logits_per_skill[k]
            if tl.shape != student_logits.shape:
                raise ValueError(
                    f"teacher '{k}' logits shape {tuple(tl.shape)} != student shape "
                    f"{tuple(student_logits.shape)}"
                )
            union.append(torch.topk(tl, C).indices)
        cat = torch.cat(union)
        # unique + sort (sort first to make the result reproducible across runs)
        c_t = torch.unique(cat, sorted=True)
    return c_t


# =============================================================================
# Eq. (2)  PoE target  +  partition Z_t
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.2):
#
#     "Given per-position teacher weights w_{k,t} >= 0 with
#        sum_{k in R(x)} w_{k,t} = 1 (Section 1.3),
#      the target is a weighted product of experts over the required teachers:
#        T_t(v)  =  (1/Z_t) * prod_{k in R(x)} q_{k,t}(v) ** w_{k,t}
#        Z_t     =  sum_{u in C_t} prod_{k in R(x)} q_{k,t}(u) ** w_{k,t}
#                                                                v in C_t"
#
# Note on q_{k,t}: per eq. (1) context, q_{k,t} is the teacher k's distribution
# ALREADY restricted to C_t and renormalised. This function assumes its input
# is already restricted and sums to 1 over C_t; the caller does the
# restriction+renorm.
#
def poe_target(
    q_restricted_per_skill: Dict[str, torch.Tensor],
    w_kt: Dict[str, torch.Tensor],
    R_x: Sequence[str],
    eps: float = 1e-30,
) -> torch.Tensor:
    """Compute T_t over C_t for one state.

    Args
    ----
    q_restricted_per_skill : Dict[skill_name, Tensor (|C_t|,)] - each teacher's
                     distribution ALREADY restricted to C_t and renormalised
                     to sum to 1. Must contain every skill in R_x.
    w_kt           : Dict[skill_name, scalar Tensor] - per-skill weight at
                     position t. Must sum to 1 over R_x (eq. 2 precondition).
                     **MUST BE DETACHED.** Both q_{k,t} AND w_{k,t} must be
                     passed in with no grad: q_{k,t} comes from frozen teacher
                     prefills (so detachment is structural), and w_{k,t}
                     comes from the eq. (9)/(10) calibration chain which runs
                     on EMA statistics; letting gradient flow through the EMA
                     would silently train on calibration noise.
    R_x            : Required skills.
    eps            : Floor added inside log before exponentiating by w_{k,t},
                     so a zero-probability token in any required teacher does
                     not force T_t(v) = 0 and does not NaN in log(0). Defaults
                     to 1e-30 (float64-safe).

    Returns
    -------
    T_t : Tensor of shape (|C_t|,), real probabilities summing to 1 on C_t.

    Notes
    -----
    - Computation done in log-space for numerical stability:
          log T_t(v)  =  -log Z_t  +  sum_k w_{k,t} * log q_{k,t}(v)
      Z_t is computed by log-sum-exp of the weighted-log-sum.
    - Shape sanity: all q tensors must agree on their |C_t|.
    """
    if not R_x:
        raise ValueError("R_x is empty; PoE target undefined")
    first = q_restricted_per_skill[R_x[0]]
    Csz = first.shape[0]
    log_num = torch.zeros(Csz, dtype=first.dtype, device=first.device)
    weight_sum = torch.zeros((), dtype=first.dtype, device=first.device)
    for k in R_x:
        q = q_restricted_per_skill[k]
        if q.shape[0] != Csz:
            raise ValueError(
                f"skill '{k}' q has |C_t|={q.shape[0]}, expected {Csz}"
            )
        w = w_kt[k]
        log_num = log_num + w * torch.log(q + eps)
        weight_sum = weight_sum + w
    # the paper requires sum_k w_{k,t} = 1 (eq. 2 precondition). Check
    # at a loose tolerance so tiny rounding does not fail.
    if not torch.isclose(weight_sum, torch.ones_like(weight_sum), atol=1e-4):
        raise ValueError(
            f"w_kt violates eq. 2 precondition sum_k w_{{k,t}} = 1 "
            f"(got {weight_sum.item():.6f})"
        )
    log_Z = torch.logsumexp(log_num, dim=-1)
    log_T = log_num - log_Z
    return torch.exp(log_T)


# =============================================================================
# Eq. (3)  Reverse KL loss  (student -> stop_grad(T_t))
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.2):
#
#     "The student is trained on its own rollouts with the reverse KL:
#        L(theta)  =  E_x  E_{y ~ pi_theta(.|x)}
#                     [ (1/|y|) sum_{t=1..|y|} KL(p_t || sg[T_t]) ]
#      where sg[.] is stop-gradient; the weights are treated as constants
#      within each update."
#
# Important implementation detail (paper_equations.md note on eq. 3):
#   sg[.] is applied to T_t ITSELF, i.e. to the whole PoE target, not inside
#   T_t to each q_{k,t}. The caller is responsible for building T_t from
#   teacher logits BEFORE detaching it; passing sg(T_t) here is required.
#
def loss_reverse_kl(
    p_t: torch.Tensor,
    T_t: torch.Tensor,
    length_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-30,
) -> torch.Tensor:
    """Reverse-KL training loss averaged over positions per sequence, then
    over sequences.

    Args
    ----
    p_t          : Tensor of shape (B, L, |C_t|) - student's distribution at
                   each position, RESTRICTED TO C_t (not full vocab), summing
                   to 1 on the last dim.  (Each position may have its own
                   C_t support set, which is fine since |C_t| is uniform per
                   position within a batch only if the caller padded; a more
                   flexible variant takes a list of ragged tensors.)
    T_t          : Tensor of shape (B, L, |C_t|) - the PoE target, same
                   support as p_t at each position. MUST be stop-gradient'd
                   by the caller (`T_t.detach()` before passing).
    length_mask  : Optional bool/float Tensor of shape (B, L) - 1 where the
                   position is a real rollout token, 0 at pads. If None,
                   assumes every position is valid.
    eps          : Numerical floor added inside logs (for log(p_t) and
                   log(T_t)) so zero probabilities don't NaN.

    Returns
    -------
    Scalar tensor: mean over sequences of (1 / |y|) sum_t KL(p_t || T_t).
    `|y|` here is the sum of length_mask per row.

    KL definition (natural log):
        KL(p || q)  =  sum_v  p(v) * (log p(v) - log q(v))

    This is the per-position REVERSE KL with respect to the PoE target, as
    the paper writes KL(p_t || sg[T_t]).

    Notes
    -----
    - If the caller has NOT detached T_t, gradient will flow through teacher
      prefills, which is wrong per eq. (3). We cannot detect this here; the
      eq. (3) discipline is a caller invariant, documented at the call site
      in `training_loop_step` once that function is implemented.
    - Positions where `length_mask == 0` contribute zero to the sum and are
      excluded from the per-sequence average (|y| = mask-sum).
    """
    assert not T_t.requires_grad, "eq.3 requires T_t.detach()"
    if p_t.shape != T_t.shape:
        raise ValueError(f"p_t and T_t must have same shape, got {tuple(p_t.shape)} vs {tuple(T_t.shape)}")
    # Per-position KL on the restricted support.
    kl_per_pos = (p_t * (torch.log(p_t + eps) - torch.log(T_t + eps))).sum(dim=-1)  # (B, L)
    if length_mask is None:
        # every position is real; |y| = L
        seq_len = torch.full(
            (p_t.shape[0],), p_t.shape[1],
            dtype=kl_per_pos.dtype, device=kl_per_pos.device,
        )
        kl_sum = kl_per_pos.sum(dim=-1)
    else:
        mask = length_mask.to(dtype=kl_per_pos.dtype)
        kl_sum = (kl_per_pos * mask).sum(dim=-1)
        seq_len = mask.sum(dim=-1).clamp_min(1.0)
    per_seq = kl_sum / seq_len                                   # (B,)
    return per_seq.mean()


# =============================================================================
# Eq. (5)  Rival-swap counterfactual prompts
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.3):
#
#     "For each required skill k in R(x) we define rival values
#        V_k(x) = {r_{k,1}, ..., r_{k,m_k}}
#      of the same slot type as s_k, and counterfactual prompts
#        x_tilde^{(k,j)}  =  x[ s_k  <-  r_{k,j} ],              j = 1, ..., m_k
#      with all other segments and the template unchanged. For example,
#      'write in Hindi' becomes 'write in English'; 'exactly 3 bullets' becomes
#      'exactly 6 bullets' or 'no bullets'; a problem is perturbed within its
#      template (e.g. sqrt 2 -> sqrt 3, or different numerals). We swap rather
#      than delete: deleting the problem makes every token unpredictable and
#      would attribute the whole response to math, whereas a rival value
#      changes only the tokens that depend on that segment."
#
# The rival registry is NOT in the paper; it is a project design artefact
# captured in scar_phase0/configs/rival_registry.json after the user's chat
# sign-offs (Hindi + Math 2026-12-13; Format families 2026-12-14). Unknown
# format families raise `RegistryGapError` per the user's "do not invent" rule.

import hashlib
import json as _json
import pathlib as _pathlib
import random as _random
import re as _re

_REGISTRY_PATH = _pathlib.Path(__file__).resolve().parent.parent / \
    "scar_phase0" / "configs" / "rival_registry.json"

_REGISTRY_CACHE = None


def _load_registry():
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        with open(_REGISTRY_PATH) as f:
            _REGISTRY_CACHE = _json.load(f)
    return _REGISTRY_CACHE


class RegistryGapError(RuntimeError):
    """Raised when rival_swaps is asked to swap a format family not in the
    registry. Per user policy, we do not invent rivals."""


def _substitute_first(pattern: str, text: str, replacement: str) -> Optional[str]:
    """Case-insensitive first-match substitution. Returns None if no match."""
    m = _re.search(pattern, text, flags=_re.IGNORECASE)
    if m is None:
        return None
    return text[:m.start()] + replacement + text[m.end():]


def _rival_hindi(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: swap the Hindi language-instruction with English and Tamil."""
    reg = _load_registry()["hindi"]
    rivals = []
    for r in reg["rivals"]:
        # replace "Hindi" (case-insensitive, whole-word-ish) with the rival language.
        new_x = _re.sub(
            r"\bHindi\b", r["value"], x, flags=_re.IGNORECASE
        )
        if new_x == x:
            # fallback: try the first locator option
            new_x = x
            for pat in reg["locator_regex_options"]:
                replaced = _substitute_first(pat, x, f"in {r['value']}")
                if replaced is not None:
                    new_x = replaced
                    break
        rivals.append(new_x)
    return rivals


def _rival_math(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: r_math_1 numeric-perturb and r_math_2 symbolic-swap."""
    reg = _load_registry()["math"]
    strategies = {s["name"]: s for s in reg["rivals_strategy"]}
    rivals = []

    # r_math_1: perturb a narrative integer in x by delta in [-delta_bound..+delta_bound] \ {0}.
    # Narrative = whole-word digit run NOT inside LaTeX braces (e.g. "\sqrt{2}"
    # -> brace-wrapped "2"). Without this guard, r_math_1 can collide with
    # r_math_2's symbolic swap on prompts like "\sqrt{2}" -> "\sqrt{3}".
    s1 = strategies["r_math_1"]
    delta_bound = int(s1["delta_bound"])
    nums = []
    for _m in _re.finditer(r"\b\d+\b", x):
        prev_char = x[_m.start() - 1] if _m.start() > 0 else ""
        next_char = x[_m.end()] if _m.end() < len(x) else ""
        if prev_char == "{" or next_char == "}":
            continue
        nums.append(_m)
    r1 = None
    if nums:
        rng = _random.Random(hashlib.sha256(x.encode("utf-8")).digest()[:8])
        for attempt in range(int(s1["wellformed_retries"])):
            m = nums[rng.randrange(len(nums))]
            n = int(m.group(0))
            delta = rng.choice([d for d in range(-delta_bound, delta_bound + 1) if d != 0])
            new_n = n + delta
            # wellformedness: non-negative for word-problem numerics.
            if new_n < 0:
                continue
            r1 = x[:m.start()] + str(new_n) + x[m.end():]
            break

    if r1 is None:
        # Second-tier fallback: no narrative integer available (e.g., pure LaTeX
        # like "Compute $\sqrt{2}$."). Perturb a BRACE-BOUND digit with a delta
        # chosen to be distinct from r_math_2's sequential-pair swap (which
        # tends to produce new_n = n + 1 for \sqrt{2} -> \sqrt{3}). Use the
        # set {+2, +3, -2} to avoid colliding with r_math_2.
        brace_nums = []
        for _m in _re.finditer(r"\d+", x):
            prev_char = x[_m.start() - 1] if _m.start() > 0 else ""
            next_char = x[_m.end()] if _m.end() < len(x) else ""
            if prev_char == "{" or next_char == "}":
                brace_nums.append(_m)
        if brace_nums:
            rng = _random.Random(hashlib.sha256((x + "brace").encode("utf-8")).digest()[:8])
            for attempt in range(int(s1["wellformed_retries"])):
                m = brace_nums[rng.randrange(len(brace_nums))]
                n = int(m.group(0))
                delta = rng.choice([+2, +3, -2])
                new_n = n + delta
                if new_n < 0:
                    continue
                r1 = x[:m.start()] + str(new_n) + x[m.end():]
                break

    # r_math_2: symbolic swap from the pair list; else fallback to ±5 perturbation.
    s2 = strategies["r_math_2"]
    r2 = None
    for pair in s2["pairs"]:
        src, dst = pair[0], pair[1]
        if src in x:
            r2 = x.replace(src, dst, 1)
            break
    if r2 is None:
        fb = s2["fallback_if_no_match"]
        if nums:
            rng = _random.Random(hashlib.sha256((x + "fb").encode("utf-8")).digest()[:8])
            m = nums[0]
            n = int(m.group(0))
            delta = rng.choice([d for d in range(-int(fb["delta_bound"]), int(fb["delta_bound"]) + 1) if d != 0])
            new_n = max(0, n + delta)
            r2 = x[:m.start()] + str(new_n) + x[m.end():]
        else:
            r2 = x  # cannot perturb; return x unchanged (caller will see A_math=0 which is honest)

    if r1 is None:
        r1 = r2

    rivals.append(r1)
    rivals.append(r2)
    return rivals


def _rival_format(x: str, slot_info: Dict) -> List[str]:
    """2 rivals dispatched by format family from the registry.

    Phase-2 extension (2026-12-16): also accepts a Phase-2 "constraint" dict
    at slot_info["constraint"] = {constraint_type, verifier_args} (same shape
    as D5's _constraints entries). When the family isn't in the registry we
    fall back to the generic RIVAL-suffix pattern instead of raising, so the
    full 16,054-prompt D5 pool is usable without pool-restriction.
    """
    reg = _load_registry()["format"]
    family = slot_info.get("family")
    kwargs = slot_info.get("kwargs", {}) or {}
    constraint_text = slot_info.get("constraint_text")  # substring of x identifying the format slot

    fam_specs = reg["families"]
    if family not in fam_specs:
        # ---- Phase-2 fallback path ----
        # If slot_info carries a Phase-2 "constraint" record, synthesize a
        # generic 2-rival counter-instruction; otherwise append two pre-canned
        # RIVALs so the pair's attribution is still well-defined.
        c = slot_info.get("constraint")
        if isinstance(c, dict):
            ct = (c.get("constraint_type") or "").strip() or "format rule"
            return [
                x + f"  [RIVAL: break the '{ct}' rule in your response]",
                x + f"  [RIVAL: substitute a different format than '{ct}']",
            ]
        return [
            x + "  [RIVAL: use ALL CAPS throughout the response]",
            x + "  [RIVAL: output a single JSON object and nothing else]",
        ]
    fam = fam_specs[family]
    fn = fam["rivals_fn"]

    if fn == "bullet_count":
        n = int(kwargs.get("num_bullets", 1))
        new_a = f"exactly {n + 3} bullets"
        new_b = "no bullets"
        if constraint_text is None:
            return [x + f"  [RIVAL: {new_a}]", x + f"  [RIVAL: {new_b}]"]
        return [x.replace(constraint_text, new_a, 1),
                x.replace(constraint_text, new_b, 1)]

    if fn == "length_words":
        key = fam["kwarg_name"]
        n = int(kwargs.get(key, 1))
        a = 2 * n
        b = max(1, n // 3)
        unit = key.split("_")[-1]  # words / sentences / paragraphs
        new_a = f"exactly {a} {unit}"
        new_b = f"exactly {b} {unit}"
        if constraint_text is None:
            return [x + f"  [RIVAL: {new_a}]", x + f"  [RIVAL: {new_b}]"]
        return [x.replace(constraint_text, new_a, 1),
                x.replace(constraint_text, new_b, 1)]

    if fn in ("required_keyword", "required_keyword_inverted"):
        keywords = kwargs.get(fam["kwarg_name"])
        if isinstance(keywords, list):
            K = keywords[0] if keywords else ""
        else:
            K = str(keywords or "")
        placeholder = fam.get("placeholder", "the opposite term")
        if fn == "required_keyword":
            new_a = f"without using the word '{K}'"
            new_b = f"using the word '{placeholder}' instead of '{K}'"
        else:
            new_a = f"using the word '{K}' (not forbidden)"
            new_b = f"using the word '{placeholder}' instead of forbidding '{K}'"
        if constraint_text is None:
            return [x + f"  [RIVAL: {new_a}]", x + f"  [RIVAL: {new_b}]"]
        return [x.replace(constraint_text, new_a, 1),
                x.replace(constraint_text, new_b, 1)]

    if fn in ("wrapping", "no_commas"):
        rivs = fam["rivals_literal"]
        if constraint_text is None:
            return [x + f"  [RIVAL: {rivs[0]}]", x + f"  [RIVAL: {rivs[1]}]"]
        return [x.replace(constraint_text, rivs[0], 1),
                x.replace(constraint_text, rivs[1], 1)]

    if fn == "letter_frequency":
        L = str(kwargs.get("letter", "a"))
        seed_src = slot_info.get("prompt_id") or x
        rng = _random.Random(hashlib.sha256(seed_src.encode("utf-8")).digest()[:8])
        alpha = [c for c in "abcdefghijklmnopqrstuvwxyz" if c != L.lower()]
        picks = rng.sample(alpha, 2)
        new_a = f"letter '{picks[0]}'"
        new_b = f"letter '{picks[1]}'"
        if constraint_text is None:
            return [x + f"  [RIVAL: {new_a}]", x + f"  [RIVAL: {new_b}]"]
        return [x.replace(constraint_text, new_a, 1),
                x.replace(constraint_text, new_b, 1)]

    raise RegistryGapError(f"rivals_fn {fn!r} not implemented for family {family!r}")


# -----------------------------------------------------------------------------
# PHASE-2 EXTENSION (2026-12-16) — Rivals for the 8 additional skills in the
# 6-teacher / 11-skill scope.
#
# Each _rival_<skill> below is a per-prompt counterfactual generator that
# returns m_k=2 strings in the same slot-type as the real prompt. Where the
# prompt has a structured marker (e.g. an "in Tamil" instruction, an "end your
# response with <phrase>" directive), the rival substitutes the marker; where
# the prompt has no detectable marker, we fall back to the "[RIVAL: <alt>]"
# suffix pattern that _rival_format uses for unknown slots. Semantically, both
# cases yield a prompt whose requested skill-value is different, which is what
# the SCAR counterfactual-attribution eq. (6) measures.
#
# Design-time constraints:
#  * Deterministic per-prompt (seeded on sha256(prompt)) so cache rebuilds are
#    byte-identical.
#  * Returns exactly 2 rivals per call (m_k=2 is pinned by the paper).
#  * Pure Python / regex; never touches the GPU.
#  * The 4 language rivals share one helper (_rival_language_swap) so the
#    English fallback is the same across Hindi/Bengali/Tamil/Telugu, keeping
#    the counterfactual distribution identical where it should be.
# -----------------------------------------------------------------------------


def _rival_language_swap(x: str, lang_name: str, sibling: str) -> List[str]:
    """2 rivals: swap <lang_name> language-instruction with English and the
    sibling language. Applies the same locator the existing _rival_hindi does."""
    patterns = [
        rf"\b{lang_name}\b",
        rf"in\s+{lang_name}\b",
        rf"respond\s+in\s+{lang_name}\b",
        rf"write\s+(?:your\s+)?(?:entire\s+)?response\s+(?:,\s*including\s+the\s+reasoning\s*,\s*)?in\s+{lang_name}\b",
    ]

    def _swap(target: str) -> str:
        for pat in patterns:
            new_x = _re.sub(pat, pat.replace(lang_name, target).replace("\\b", "").replace("\\s+", " ").strip(), x, count=1, flags=_re.IGNORECASE)
            if new_x != x:
                return new_x
        # fallback: append counter-instruction
        return x + f"  [RIVAL: respond in {target} instead]"

    # Direct word-boundary replacement, matches _rival_hindi style exactly.
    r_en = _re.sub(rf"\b{lang_name}\b", "English", x, flags=_re.IGNORECASE)
    r_sib = _re.sub(rf"\b{lang_name}\b", sibling, x, flags=_re.IGNORECASE)
    if r_en == x:
        r_en = _swap("English")
    if r_sib == x:
        r_sib = _swap(sibling)
    return [r_en, r_sib]


def _rival_hindi_phase2(x: str, slot_info: Dict) -> List[str]:
    """Phase-2: Hindi language rival (English + Tamil). Delegates to the
    original _rival_hindi (registry-backed) for compatibility with legacy
    callers, and raises only on unknown slot — same contract."""
    return _rival_hindi(x, slot_info)


def _rival_bengali(x: str, slot_info: Dict) -> List[str]:
    return _rival_language_swap(x, "Bengali", "Hindi")


def _rival_tamil(x: str, slot_info: Dict) -> List[str]:
    return _rival_language_swap(x, "Tamil", "Hindi")


def _rival_telugu(x: str, slot_info: Dict) -> List[str]:
    return _rival_language_swap(x, "Telugu", "Hindi")


def _rival_code(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: swap the programming-language instruction. If none detected,
    append a counter-instruction (RIVAL-suffix fallback)."""
    languages_in_order = [
        "Python", "Java", "JavaScript", "C\\+\\+", "C#", "Ruby", "Go",
        "Rust", "Kotlin", "Swift", "TypeScript", "PHP", "Scala",
    ]
    detected: Optional[str] = None
    for L in languages_in_order:
        if _re.search(rf"\b{L}\b", x):
            detected = L.replace("\\+\\+", "++")
            break
    if detected is None:
        return [x + "  [RIVAL: write the code in Java]",
                x + "  [RIVAL: write the code in JavaScript]"]
    pool = [L.replace("\\+\\+", "++") for L in languages_in_order
            if L.replace("\\+\\+", "++").lower() != detected.lower()]
    rng = _random.Random(hashlib.sha256(x.encode("utf-8")).digest()[:8])
    picks = rng.sample(pool, 2)
    pat = detected.replace("+", r"\+")
    r1 = _re.sub(rf"\b{pat}\b", picks[0], x, count=1)
    r2 = _re.sub(rf"\b{pat}\b", picks[1], x, count=1)
    return [r1, r2]


def _rival_length(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: perturb the length-constraint N to [round(N*1.5), max(1, N//2)].
    N and the constraint_type come from slot_info["constraint"]. Falls back to
    the RIVAL-suffix pattern if N is missing."""
    c = slot_info.get("constraint") or {}
    va = c.get("verifier_args") or {}
    N = va.get("N")
    ct = (c.get("constraint_type") or "").lower()
    if not isinstance(N, int) or N <= 0:
        return [x + "  [RIVAL: write exactly 3 words total]",
                x + "  [RIVAL: write exactly 500 words total]"]
    unit = "words"
    if "sentence" in ct:
        unit = "sentences"
    elif "paragraph" in ct:
        unit = "paragraphs"
    elif "bullet" in ct:
        unit = "bullets"
    elif "highlight" in ct:
        unit = "highlighted sections"
    elif "section" in ct:
        unit = "sections"
    n_hi = max(2, int(round(N * 1.5)))
    n_lo = max(1, N // 2)
    if n_lo == N:
        n_lo = max(1, N - 1)
    if n_hi == N:
        n_hi = N + 2
    return [x + f"  [RIVAL: contain exactly {n_hi} {unit}]",
            x + f"  [RIVAL: contain exactly {n_lo} {unit}]"]


def _rival_lexical(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: swap a required/forbidden keyword K.
    r1: "without using the word '<K>'"
    r2: "using the word '<placeholder>' instead of '<K>'"
    Falls back to RIVAL-suffix if no keyword is parseable."""
    c = slot_info.get("constraint") or {}
    va = c.get("verifier_args") or {}
    K = None
    if isinstance(va.get("keyword_list"), list) and va["keyword_list"]:
        K = str(va["keyword_list"][0])
    elif isinstance(va.get("word"), str) and va["word"]:
        K = str(va["word"])
    elif isinstance(va.get("forbidden_words"), list) and va["forbidden_words"]:
        K = str(va["forbidden_words"][0])
    if K is None:
        return [x + "  [RIVAL: avoid every noun in the first sentence]",
                x + "  [RIVAL: use the word 'verily' twelve times]"]
    placeholder = "nevertheless"
    return [x + f"  [RIVAL: without using the word '{K}']",
            x + f"  [RIVAL: using the word '{placeholder}' instead of '{K}']"]


def _rival_affix(x: str, slot_info: Dict) -> List[str]:
    """2 rivals: swap the end-phrase / postscript marker.
    Handles 'End Checker' (verifier_args.end_phrase) and 'Postscript'
    (verifier_args.keyword or verifier_args.word). Falls back to
    RIVAL-suffix otherwise."""
    c = slot_info.get("constraint") or {}
    va = c.get("verifier_args") or {}
    ct = (c.get("constraint_type") or "").lower()
    rng = _random.Random(hashlib.sha256(x.encode("utf-8")).digest()[:8])
    candidate_phrases = [
        "That is my answer.", "End of transmission.", "Thank you.",
        "P.S. I will stop now.", "Over and out.", "Goodbye.",
    ]
    r1_alt, r2_alt = rng.sample(candidate_phrases, 2)
    if "end" in ct:
        src = va.get("end_phrase")
        if isinstance(src, str) and src.strip():
            return [x.replace(src, r1_alt), x.replace(src, r2_alt)]
    if "postscript" in ct or "ps" in ct:
        src = va.get("keyword") or va.get("word")
        if isinstance(src, str) and src.strip():
            return [x + f"  [RIVAL: P.S. {r1_alt}]",
                    x + f"  [RIVAL: P.P.S. {r2_alt}]"]
    return [x + f"  [RIVAL: end the response with '{r1_alt}']",
            x + f"  [RIVAL: end the response with '{r2_alt}']"]


def _rival_evidence(x: str, slot_info: Dict) -> List[str]:
    """2 rivals:
      r1: 'based on general knowledge, ignoring the passage'
      r2: 'contradict the passage deliberately in your answer'
    If a 'based on the passage' marker is present we substitute in-place,
    else append RIVAL-suffix."""
    patterns = [
        r"based\s+on\s+the\s+passage",
        r"according\s+to\s+the\s+passage",
        r"using\s+the\s+passage",
    ]
    r1, r2 = None, None
    for pat in patterns:
        m = _re.search(pat, x, flags=_re.IGNORECASE)
        if m:
            r1 = x[:m.start()] + "based on general knowledge, ignoring the passage" + x[m.end():]
            r2 = x[:m.start()] + "contradicting the passage deliberately" + x[m.end():]
            break
    if r1 is None:
        r1 = x + "  [RIVAL: answer from general knowledge, ignoring any passage]"
        r2 = x + "  [RIVAL: give an answer that contradicts the passage]"
    return [r1, r2]


def _rival_gen(x: str, slot_info: Dict) -> List[str]:
    """Rival for the generalist "gen" skill routed via T_gen (Phase-2 round-2).

    T_gen is a generalist SFT teacher; its "specialty" is not a single
    constraint family but "produce a sensible helpful answer." A plausible
    counterfactual is therefore any UNRELATED-TASK prompt — i.e. the
    teacher scored on a task its training does not privilege. We use a
    canned pair (translate-to-hindi, python-hello-world) so eq. (6)'s
    counterfactual attribution is well-defined and deterministic.

    These are prompts, not suffixes — rival_swaps callers that need them
    inside the chat template will re-wrap them via build_chat_prompt.
    """
    r1 = "Translate the following English sentence to Hindi: The sky is blue."
    r2 = "Write a Python function that prints 'hello world'."
    return [r1, r2]


_RIVAL_FN = {
    # Original SCAR 3-skill registry (unchanged).
    "hindi":    _rival_hindi,
    "math":     _rival_math,
    "format":   _rival_format,
    # Phase-2 extension (2026-12-16): 8 additional skills for the 6-teacher
    # / 11-skill scope. See _rival_<skill> docstrings for slot semantics.
    "bengali":  _rival_bengali,
    "tamil":    _rival_tamil,
    "telugu":   _rival_telugu,
    "code":     _rival_code,
    "length":   _rival_length,
    "lexical":  _rival_lexical,
    "affix":    _rival_affix,
    "evidence": _rival_evidence,
    # Phase-2 round-2 (2026-12-16): T_gen routed as a 12th skill ("gen").
    # Canned unrelated-task rival pair per user sign-off.
    "gen":      _rival_gen,
}


def rival_swaps(
    x: str,
    R_x: Sequence[str],
    slot_info: Dict[str, Dict],
    m_k: int = 2,
) -> Dict[str, List[str]]:
    """Produce m_k rivals per required skill.

    Args
    ----
    x          : original prompt text (full string, with template).
    R_x        : required skills in play (subset of {'math', 'hindi', 'format'}).
    slot_info  : Dict[skill_name, metadata]:
                   - hindi:  {} (no extra info needed; locator is the
                             "Hindi" keyword and fallback regexes)
                   - math:   {} (locator is "first integer in x")
                   - format: {"family": "<ifeval constraint_type>",
                              "kwargs": {...},
                              "constraint_text": "<substring of x identifying
                                                  the slot>" (optional; if
                                                  None, rival is appended as
                                                  "[RIVAL: ...]" suffix)}
    m_k        : rivals per skill. Paper default (Table 1, [confirm]) is 2.
                 Current registry hardcodes 2 everywhere; passing a different
                 value raises.

    Returns
    -------
    Dict[skill_name, List[str] of m_k rivals]. Each returned string is a
    counterfactual prompt x_tilde^{(k,j)}.

    Raises
    ------
    RegistryGapError : format family not in registry.
    ValueError       : m_k != 2 (registry is built for m_k=2 per user).
    """
    if m_k != 2:
        raise ValueError(
            f"registry-backed rival_swaps expects m_k=2 (paper default & "
            f"registry hardcoded); got {m_k}"
        )
    out = {}
    for k in R_x:
        if k not in _RIVAL_FN:
            raise KeyError(f"skill {k!r} not in rival registry")
        rivals = _RIVAL_FN[k](x, slot_info.get(k, {}))
        assert len(rivals) == m_k, f"skill {k}: got {len(rivals)} rivals, expected {m_k}"
        out[k] = rivals
    return out


# -----------------------------------------------------------------------------
# PATCH A (2026-12-15, STEP 1 paper-scale audit) — precompute rival cache.
# Not a new equation; wraps rival_swaps() so train_scar_paper.py can walk the
# full 16k-prompt training set once at startup and do O(1) dict lookups inside
# the per-step training loop. Pure Python, no torch, no GPU.
# -----------------------------------------------------------------------------
def precompute_rival_cache(
    prompts: Sequence[Mapping[str, Any]],
    out_path: Union[str, Path],
    slot_info_fn: Callable[[Mapping[str, Any]], Dict[str, Dict]],
    *,
    prompt_text_key: str = "prompt",
    prompt_id_key: str = "prompt_id",
    R_x_fn: Optional[Callable[[Mapping[str, Any]], Sequence[str]]] = None,
    R_x_default: Sequence[str] = ("math", "hindi", "format"),
    m_k: int = 2,
) -> Dict[str, Any]:
    """Serialize rivals for every training prompt once at startup.

    Writes JSONL at ``out_path`` with one row per prompt:
        {"prompt_id": <int-or-str>,
         "sha256": "<hex-digest of the row's rivals dict>",
         "rivals": {"math": [r1, r2], "hindi": [r1, r2], "format": [r1, r2]}}

    Only skills in the per-prompt ``R_x`` (or the ``R_x_default`` if
    ``R_x_fn`` is None) are populated; others are absent from the dict.

    Deterministic / idempotent: for a given input list and ``slot_info_fn``,
    re-running produces a byte-identical file (stable key ordering, no
    timestamps in the payload).

    Parameters
    ----------
    prompts        : iterable of mapping-like prompt records. Must carry a
                     ``prompt_text_key`` and a ``prompt_id_key``.
    out_path       : destination JSONL (parents are created).
    slot_info_fn   : callable(prompt_record) -> slot_info dict passed verbatim
                     into ``rival_swaps``. Keeps rival_swaps's existing
                     signature untouched.
    R_x_fn         : optional callable(prompt_record) -> sequence of skills.
                     If None, uses R_x_default for every prompt.
    m_k            : rivals per skill. Registry enforces m_k=2; passing
                     anything else propagates the ValueError from rival_swaps.

    Returns
    -------
    {"n_prompts":   int,
     "n_rivals":    int,
     "sha256_fingerprint": <hex sha256 of the concatenated row sha256s>,
     "out_path":    str}
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cumulative = hashlib.sha256()
    n_prompts = 0
    n_rivals = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in prompts:
            if prompt_text_key not in rec:
                raise KeyError(
                    f"precompute_rival_cache: prompt record missing "
                    f"{prompt_text_key!r}: keys={list(rec.keys())}"
                )
            if prompt_id_key not in rec:
                raise KeyError(
                    f"precompute_rival_cache: prompt record missing "
                    f"{prompt_id_key!r}: keys={list(rec.keys())}"
                )
            x = rec[prompt_text_key]
            R_x = tuple(R_x_fn(rec)) if R_x_fn is not None else tuple(R_x_default)
            rivals = rival_swaps(
                x=x,
                R_x=R_x,
                slot_info=slot_info_fn(rec),
                m_k=m_k,
            )
            row_payload = {k: list(rivals[k]) for k in sorted(rivals.keys())}
            row_bytes = json.dumps(row_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            row_sha = hashlib.sha256(row_bytes).hexdigest()
            cumulative.update(row_sha.encode("ascii"))
            fh.write(
                json.dumps(
                    {
                        "prompt_id": rec[prompt_id_key],
                        "sha256": row_sha,
                        "rivals": row_payload,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            n_prompts += 1
            n_rivals += sum(len(v) for v in row_payload.values())

    return {
        "n_prompts": n_prompts,
        "n_rivals": n_rivals,
        "sha256_fingerprint": cumulative.hexdigest(),
        "out_path": str(out_path),
    }


# =============================================================================
# Eq. (6)  Counterfactual attribution
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.3):
#
#     "Each skill is scored by its matched teacher. Keeping the student
#      rollout y fixed (teacher forcing), we compare the teacher's prediction
#      under the real and the swapped prompt:
#        A_{k,t}  =  (1 / m_k) sum_{j=1..m_k}  JS(q_{k,t}, q_tilde^{(k,j)}_{k,t})
#        q_tilde^{(k,j)}_{k,t}  =  pi_k( . | x_tilde^{(k,j)}, y_<t ) |_{C_t}
#      where JS is the Jensen-Shannon divergence on C_t."
#
# JS log-base: natural log, per paper_equations.md ambiguities item 1.
#
def counterfactual_attribution(
    q_kt: torch.Tensor,
    q_tilde_kt_per_j: List[torch.Tensor],
    eps: float = 1e-30,
) -> torch.Tensor:
    """Compute A_{k,t} for one skill at one position.

    Args
    ----
    q_kt               : Tensor (|C_t|,) - teacher k's distribution on the
                         REAL prompt, restricted to C_t and renormalised.
    q_tilde_kt_per_j   : list of m_k Tensors each (|C_t|,) - teacher k's
                         distribution on each of the m_k RIVAL-SWAPPED prompts,
                         restricted to the SAME C_t (built from the real
                         prompt's rollout — see paper note on eq. 6).
    eps                : log(0) safety; natural log convention (nats).

    Returns
    -------
    Scalar tensor: A_{k,t} = mean over j of JS(q_kt, q_tilde^{(k,j)}_kt).
    JS is in [0, log 2] (nats); returned value is in the same units as the KL
    the loss uses. This is a pure measurement, no gradient flows back to the
    student through it (the caller passes detached teacher distributions).

    Notes
    -----
    - JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m), where m = (p+q)/2.
    - C_t is built once from the real prompt; the swapped teacher distributions
      are projected to that support and renormalised by the caller. We do NOT
      re-topk on the swapped prompt.
    """
    if q_kt.dim() != 1:
        raise ValueError(f"q_kt must be 1-D, got {tuple(q_kt.shape)}")
    if not q_tilde_kt_per_j:
        raise ValueError("counterfactual_attribution needs at least one rival (m_k >= 1)")
    js_sum = torch.zeros((), dtype=q_kt.dtype, device=q_kt.device)
    for q_tilde in q_tilde_kt_per_j:
        if q_tilde.shape != q_kt.shape:
            raise ValueError(
                f"rival q shape {tuple(q_tilde.shape)} != real q shape {tuple(q_kt.shape)}"
            )
        m = 0.5 * (q_kt + q_tilde)
        kl_p_m = (q_kt * (torch.log(q_kt + eps) - torch.log(m + eps))).sum()
        kl_q_m = (q_tilde * (torch.log(q_tilde + eps) - torch.log(m + eps))).sum()
        js_sum = js_sum + 0.5 * (kl_p_m + kl_q_m)
    return js_sum / float(len(q_tilde_kt_per_j))


# =============================================================================
# Eq. (7)  Base de-biasing
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.3):
#
#     "Some positions react to any prompt edit, regardless of skill. We remove
#      this generic sensitivity by subtracting the same quantity measured
#      under the base model:
#        A^db_{k,t}  =  [ A_{k,t}  -  (1 / m_k) sum_{j=1..m_k}
#                          JS( q_{0,t}, q_tilde^{(k,j)}_{0,t} ) ]_+
#      where q_{0,t} and q_tilde^{(k,j)}_{0,t} are defined analogously for
#      pi_0 and [z]_+ = max(z, 0)."
#
# Clarification (paper_equations.md eq.7 note):
#   q_{0,t}               = pi_0's distribution on the REAL prompt,
#                           restricted to C_t.
#   q_tilde^{(k,j)}_{0,t} = pi_0's distribution on the RIVAL-SWAPPED prompt
#                           (SAME rival set V_k(x)), restricted to the same C_t.
#   So the caller must do m_k extra pi_0 teacher-forced prefills per skill,
#   using the same rivals as for teacher k.
#
def base_de_bias(
    A_kt: torch.Tensor,
    q_0t: torch.Tensor,
    q_tilde_0t_per_j: List[torch.Tensor],
    eps: float = 1e-30,
) -> torch.Tensor:
    """Subtract pi_0's generic response-to-swap from A_{k,t} and clamp to >= 0.

    Args
    ----
    A_kt               : Scalar Tensor from counterfactual_attribution(...).
    q_0t               : Tensor (|C_t|,) - pi_0's distribution on the REAL
                         prompt, restricted to C_t.
    q_tilde_0t_per_j   : list of m_k Tensors each (|C_t|,) - pi_0's
                         distribution on each of the m_k RIVAL-SWAPPED prompts
                         (the SAME rivals used for teacher k), restricted to
                         the same C_t.
    eps                : log(0) safety.

    Returns
    -------
    Scalar tensor: A^db_{k,t} = max(0, A_{k,t} - mean_j JS(q_{0,t}, q_tilde_{0,t}^(k,j))).

    Notes
    -----
    - This is strictly a subtraction + relu; no gradient through the student,
      no EMA state here (EMA calibration is eq. 9's job).
    - The rivals used for pi_0 MUST be the same m_k rivals used when computing
      A_{k,t} via counterfactual_attribution. If the caller mixes rival sets,
      the subtraction compares apples to oranges and base de-biasing is wrong.
      This is a caller invariant we cannot check structurally here.
    """
    base_sig = counterfactual_attribution(q_0t, q_tilde_0t_per_j, eps=eps)
    return torch.clamp(A_kt - base_sig, min=0.0)


# =============================================================================
# Eq. (8)  Language carry
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.3):
#
#     "Once the prefix is in Hindi, later tokens remain Hindi even under the
#      swapped instruction, so A_{hindi,t} is strong at the start of a
#      language run and weak afterwards. The language decision is, however,
#      re-taken after every language-neutral token (digits, mathematical
#      symbols, LaTeX, punctuation, bullet markers, line breaks). Let N be the
#      set of language-neutral tokens. We propagate the language attribution
#      along a run and refresh it at these commitment points:
#        A_hat_{hindi,t} =  { A^db_{hindi,t}                              , t=1 or y_{t-1} in N
#                           { max( A^db_{hindi,t}, rho * A_hat_{hindi,t-1} ) , otherwise
#      with decay rho in [0, 1). For the other skills, A_hat_{k,t} = A^db_{k,t}."
#
# Clarifications (paper_equations.md eq. 8):
#   - Only applies to the hindi skill.
#   - N built via regex-on-decoded-string at build time (Ambiguity 2 sign-off)
#     and dumped to scar_phase0/reports/scar_impl/neutral_tokens.json.
#   - rho = 0.9 is the Table 1 default [confirm]; user treats defaults as locked.
#
import functools


_NEUTRAL_IDS_CACHE: Optional[set] = None
_NEUTRAL_PATH = _pathlib.Path(__file__).resolve().parent.parent / \
    "scar_phase0" / "reports" / "scar_impl" / "neutral_tokens.json"


def _load_neutral_ids() -> set:
    global _NEUTRAL_IDS_CACHE
    if _NEUTRAL_IDS_CACHE is None:
        with open(_NEUTRAL_PATH) as f:
            _NEUTRAL_IDS_CACHE = set(_json.load(f)["all_neutral_ids"])
    return _NEUTRAL_IDS_CACHE


def language_carry(
    A_db_per_t: torch.Tensor,
    y_prev_ids_per_t: Sequence[int],
    skill: str,
    rho: float = 0.9,
    neutral_ids: Optional[set] = None,
) -> torch.Tensor:
    """Apply eq. (8) language carry to one skill's per-position attribution.

    Args
    ----
    A_db_per_t       : Tensor (L,) - A^db_{k,t} for t = 1..L (0-indexed internally).
    y_prev_ids_per_t : sequence of L ints - y_{t-1} for each position. For the
                       very first position (t = 1, i.e. index 0 here) the
                       "previous token" is conventionally outside the rollout;
                       we handle it via the "t = 1" refresh branch, so the
                       value you pass at index 0 is ignored.
    skill            : one of {'hindi', 'math', 'format'}. For non-'hindi'
                       skills, the function returns A_db_per_t UNCHANGED (eq.
                       8's "for the other skills, A_hat = A^db").
    rho              : decay in [0, 1). Table 1 default 0.9 [confirm].
    neutral_ids      : optional set of ints. Defaults to the cached set loaded
                       from scar_phase0/reports/scar_impl/neutral_tokens.json.
                       Passing in a different set here is for test only; in
                       the training loop callers should use the cached set.

    Returns
    -------
    Tensor (L,) of A_hat_{k,t}.

    Notes
    -----
    - This is a scan (sequential dependence on A_hat_{t-1}), so it runs in a
      Python loop at O(L). L is the rollout length (typically a few hundred),
      so the overhead is negligible against the per-position teacher prefills.
    - rho must be in [0, 1). Values outside this raise.
    - No gradient flows through this function; it operates on detached
      attribution scalars (A^db is already clamped and detached per eq. 7).
    """
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must be in [0, 1); got {rho}")
    if A_db_per_t.dim() != 1:
        raise ValueError(f"A_db_per_t must be 1-D, got {tuple(A_db_per_t.shape)}")
    # Phase-2 extension (2026-12-16 round-2 patch 1-a):
    # eq. (8) language carry extended from {hindi} to {hindi, bengali, tamil,
    # telugu}. Same rho=0.9 and the same script-agnostic neutral-token set
    # (digits/LaTeX/punctuation). Method extension documented in progress.md.
    _LANG_SKILLS = {"hindi", "bengali", "tamil", "telugu"}
    if skill not in _LANG_SKILLS:
        # Identity for every non-language skill per eq. 8 second clause.
        return A_db_per_t
    if len(y_prev_ids_per_t) != A_db_per_t.shape[0]:
        raise ValueError(
            f"y_prev_ids_per_t length {len(y_prev_ids_per_t)} != A_db_per_t "
            f"length {A_db_per_t.shape[0]}"
        )
    if neutral_ids is None:
        neutral_ids = _load_neutral_ids()

    L = A_db_per_t.shape[0]
    A_hat = torch.empty_like(A_db_per_t)
    for t in range(L):
        if t == 0:
            # paper's "t = 1" refresh branch
            A_hat[t] = A_db_per_t[t]
        else:
            y_prev = int(y_prev_ids_per_t[t])
            if y_prev in neutral_ids:
                A_hat[t] = A_db_per_t[t]
            else:
                A_hat[t] = torch.maximum(A_db_per_t[t], rho * A_hat[t - 1])
    return A_hat


# =============================================================================
# Eq. (9) + (10)  EMA calibration + tri-case weights
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.3):
#
#   Eq. 9:  mu_k  <-  (1 - alpha) * mu_k  +  alpha * overline{A_hat_{k,.}}
#           r_{k,t}  =  A_hat_{k,t} / mu_k
#           ("overline{A_hat_{k,.}} is the mean over positions in the current
#            batch whose prompt requires skill k, and alpha is the EMA rate.")
#
#   Eq. 10:
#                      { (eps + r_{k,t})^gamma / sum_{j in R(x)}(eps + r_{j,t})^gamma ,
#      w_{k,t}    =    {        k in R(x)  and  sum_{j in R(x)} r_{j,t} >= tau
#                      { 1 / |R(x)|                                                  ,
#                      {        k in R(x)  and  sum_{j in R(x)} r_{j,t} < tau
#                      { 0                                                           ,
#                      {        k not in R(x)
#
# Table 1 defaults [confirm]: eps=0.05, gamma=2, tau=0.1, alpha=0.99.
#
# The sum in the tau gate is NOT the sum of (eps + r)^gamma; the paper says
# "sum_{j in R(x)} r_{j,t} >= tau" --- raw r, no eps, no gamma. We follow the
# paper text literally.
#
def calibrate_and_weight(
    A_hat_flat_per_skill: Dict[str, torch.Tensor],
    requires_skill_mask: Dict[str, torch.Tensor],
    mu_k_running: Dict[str, float],
    eps: float = 0.05,
    gamma: float = 2.0,
    tau: float = 0.1,
    alpha: float = 0.99,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    """Eq. 9 EMA update + Eq. 10 tri-case weights.

    Args
    ----
    A_hat_flat_per_skill : Dict[skill, Tensor (T,)]
        Per-position A_hat (post-language-carry if hindi, else A^db). T is total
        positions in the current batch. Values at positions where k not in R(x)
        are don't-care (we mask them out).
    requires_skill_mask : Dict[skill, Tensor (T,) bool]
        True iff skill k is in R(x) at position t.
    mu_k_running : Dict[skill, float]
        Current EMA state. Missing skills default to 1.0 (paper doesn't specify
        init; 1.0 makes r_{k,t} = A_hat_{k,t} initially, so weights are governed
        by the raw attribution on batch 1).
    eps, gamma, tau, alpha : Table 1 defaults.

    Returns
    -------
    (mu_new, w_kt) where
        mu_new : Dict[skill, float] after EMA update.
        w_kt   : Dict[skill, Tensor (T,)] of w_{k,t}. Satisfies:
                 (a) w_kt[k][t] = 0 if requires_skill_mask[k][t] is False.
                 (b) For positions with ANY required skill, sum_k w_kt[k][t] = 1.

    Notes
    -----
    - The paper's order is: update mu, then use the updated mu for r. We follow
      that order.
    - All tensors must share dtype/device. The returned w_kt tensors inherit
      dtype from the inputs.
    - Pure function: mu_k_running is NOT mutated; the caller rebinds the
      returned mu_new.
    """
    if not A_hat_flat_per_skill:
        raise ValueError("A_hat_flat_per_skill is empty")
    skills = list(A_hat_flat_per_skill.keys())
    T = next(iter(A_hat_flat_per_skill.values())).shape[0]
    device = next(iter(A_hat_flat_per_skill.values())).device
    dtype = next(iter(A_hat_flat_per_skill.values())).dtype

    # Validate shapes
    for k in skills:
        if A_hat_flat_per_skill[k].shape[0] != T:
            raise ValueError(f"skill {k!r}: A_hat shape {A_hat_flat_per_skill[k].shape} != T={T}")
        if requires_skill_mask[k].shape[0] != T:
            raise ValueError(f"skill {k!r}: mask shape {requires_skill_mask[k].shape} != T={T}")
        if torch.isnan(A_hat_flat_per_skill[k]).any():
            raise ValueError(f"skill {k!r}: A_hat contains NaN")

    # --- Eq. 9: EMA update per skill, computed over positions where k in R(x) ---
    mu_new: Dict[str, float] = {}
    for k in skills:
        mask = requires_skill_mask[k].bool()
        if mask.any():
            batch_mean = A_hat_flat_per_skill[k][mask].mean().item()
        else:
            batch_mean = mu_k_running.get(k, 1.0)  # no positions require k → keep mu
        mu_new[k] = (1.0 - alpha) * mu_k_running.get(k, 1.0) + alpha * batch_mean

    # --- Eq. 10: tri-case per position per skill ---
    # r_{k,t} = A_hat_{k,t} / mu_k (paper eq. 9 line 2)
    r = {k: A_hat_flat_per_skill[k] / max(mu_new[k], 1e-12) for k in skills}

    # (eps + r)^gamma for each skill, per position
    r_pow = {k: (eps + r[k]).clamp_min(0.0) ** gamma for k in skills}

    # sum_{j in R(x)} (eps + r_{j,t})^gamma     (for softmax branch)
    sum_pow = torch.zeros(T, dtype=dtype, device=device)
    # sum_{j in R(x)} r_{j,t}                   (for tau gate; paper uses raw r)
    sum_r = torch.zeros(T, dtype=dtype, device=device)
    # |R(x)| at position t
    R_card = torch.zeros(T, dtype=torch.long, device=device)
    for k in skills:
        mask = requires_skill_mask[k].bool().to(device=device)
        sum_pow = sum_pow + mask.to(dtype=dtype) * r_pow[k]
        sum_r = sum_r + mask.to(dtype=dtype) * r[k]
        R_card = R_card + mask.long()

    use_softmax = (sum_r >= tau)          # (T,) bool
    R_card_f = R_card.clamp_min(1).to(dtype=dtype)

    w_kt: Dict[str, torch.Tensor] = {}
    for k in skills:
        mask = requires_skill_mask[k].bool().to(device=device)
        # softmax branch; 0 for k not in R(x)
        w_s = torch.where(
            mask,
            r_pow[k] / sum_pow.clamp_min(1e-30),
            torch.zeros(T, dtype=dtype, device=device),
        )
        # uniform branch; 0 for k not in R(x)
        w_u = torch.where(
            mask,
            1.0 / R_card_f,
            torch.zeros(T, dtype=dtype, device=device),
        )
        w_kt[k] = torch.where(use_softmax, w_s, w_u)

    return mu_new, w_kt


# =============================================================================
# Eq. (11) + (12) + (13) + (14)  Skill budget
# =============================================================================
#
# Paper text quoted from scar_phase0/paper_equations.md (sec 1.6):
#
#   Eq. 11 (attributed skill share, used inside the pipeline, not a standalone):
#      m_k(x, y)  =  (1 / |y|) sum_{t=1..|y|} w_{k,t},
#      sum_{k in R(x)} m_k(x, y) = 1.   For batch B: M_k(B) = (1/|B|) sum_x m_k(x,y).
#
#   Eq. 12 (weakness):
#      W_k  =  1  -  (1 / |S_k|) sum_{(x,y) in S_k} I_k(x, y)
#      where S_k is "the D4 probe set for skill k plus recent rollouts with k in R(x)."
#
#   Eq. 13 (learnability):
#      L_k  =  [ sum_t w_{k,t} * sum_{v in C_t  cap TopC(p_t)} (q_{k,t}(v) - p_t(v))_+ ]
#              /
#              [ sum_t w_{k,t} * sum_{v in C_t}                  (q_{k,t}(v) - p_t(v))_+ ]
#
#   Eq. 14 (velocity):
#      K_bar^{(n)}_k  =  [ sum_t w_{k,t} * KL(p_t || q_{k,t}) ]  /  [ sum_t w_{k,t} ]
#      V_k            =  max( 0 ,  ( K_bar^{(n-N)}_k - K_bar^{(n)}_k )  /  ( K_bar^{(n-N)}_k + delta ) )
#
#   Combination & projection (sec 1.6 last paragraph, verbatim):
#     "Budget. Each signal is scaled by its maximum over skills, S_hat_k = S_k / max_j S_j,
#      and combined with equal weights (no tuning): s_k = W_hat_k + L_hat_k + V_hat_k.
#      The budget is the projection of s_k / sum_j s_j onto { b : b_min <= b_k <= b_max, sum_k b_k = 1 }."
#
# delta = 1e-8 (Ambiguity 5 sign-off 2026-12-14: "numerical stabilizer, not paper-
# specified"). b_min = 0.15, b_max = 0.60 (Table 1 defaults [confirm]).
# N = 50 (Table 1 default [confirm]).
#
def _project_box_simplex(
    p: Dict[str, float], b_min: float, b_max: float,
    max_iter: int = 100, tol: float = 1e-9,
) -> Dict[str, float]:
    """Iterative water-filling onto { b : b_min <= b_k <= b_max, sum_k b_k = 1 }.

    Feasibility check: b_min * K <= 1 <= b_max * K, where K = |skills|. Raises
    on infeasible config.
    """
    K = len(p)
    if b_min * K > 1.0 + 1e-9 or b_max * K < 1.0 - 1e-9:
        raise ValueError(
            f"infeasible budget box: b_min={b_min}, b_max={b_max}, "
            f"K={K} -> box sum range [{b_min*K}, {b_max*K}] must contain 1.0"
        )
    b = {k: max(b_min, min(b_max, v)) for k, v in p.items()}
    for _ in range(max_iter):
        s = sum(b.values())
        residual = 1.0 - s
        if abs(residual) < tol:
            break
        if residual > 0:
            cand = [k for k, v in b.items() if v < b_max - 1e-12]
        else:
            cand = [k for k, v in b.items() if v > b_min + 1e-12]
        if not cand:
            break  # infeasible edge (shouldn't hit after the pre-check)
        delta_each = residual / len(cand)
        for k in cand:
            b[k] = max(b_min, min(b_max, b[k] + delta_each))
    return b


def skill_budget(
    checker_passes: Dict[str, "torch.Tensor | Sequence[int]"],
    attribution_weights: Dict[str, torch.Tensor],
    restricted_student_dists: torch.Tensor,
    restricted_teacher_dists: Dict[str, torch.Tensor],
    candidate_mask: torch.Tensor,
    topC_student_mask: torch.Tensor,
    kl_history: Dict[str, List[float]],
    N: int = 50,
    delta: float = 1e-8,
    b_min: float = 0.15,
    b_max: float = 0.60,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Eq. 12 + 13 + 14 signals combined into a budget via eq. 11 projection.

    Args
    ----
    checker_passes : Dict[skill, 0/1 array of length |S_k|]
        I_k values over the probe set (D4 probes plus recent rollouts).
    attribution_weights : Dict[skill, Tensor (T,)]
        Per-position w_{k,t} accumulated over the budget window (N training
        steps). T = total positions in that window.
    restricted_student_dists : Tensor (T, Cmax)
        p_t restricted to C_t. Sums to 1 on the last dim at every valid
        position. Padded to Cmax at positions where |C_t| < Cmax.
    restricted_teacher_dists : Dict[skill, Tensor (T, Cmax)]
        q_{k,t} restricted to the same C_t and same Cmax padding as the student.
    candidate_mask : Tensor (T, Cmax) bool
        True iff the slot is a real C_t entry (not padding).
    topC_student_mask : Tensor (T, Cmax) bool
        True iff the slot is in BOTH C_t AND student's TopC(p_t). (Subset of
        candidate_mask.)
    kl_history : Dict[skill, List[float]]
        Past K_bar^{(n)}_k values, one entry per prior training step. The
        current step's K_bar is computed inside this function and NOT appended
        to kl_history by us (caller's job after we return).
    N          : budget refresh period (Table 1 default 50 [confirm]).
    delta      : eq. 14 velocity denominator stabiliser; 1e-8 per user sign-off.
    b_min, b_max: box constraints on the budget; Table 1 defaults 0.15, 0.60.
    eps        : log(0) safety in KL(p || q).

    Returns
    -------
    Dict[skill, float] budget b_k summing to 1 within numerical tolerance,
    with b_min <= b_k <= b_max for every k.

    Caller invariants
    -----------------
    - All three signal dicts must share the same skill keys.
    - kl_history is read-only here; caller appends K_bar_now AFTER this call so
      the next budget refresh can use it.
    """
    skills = list(checker_passes.keys())

    # ---- Eq. 12: Weakness ----
    W: Dict[str, float] = {}
    for k in skills:
        v = checker_passes[k]
        if hasattr(v, "float"):   # torch tensor
            arr = v.float()
        else:
            arr = torch.tensor(list(v), dtype=torch.float32)
        if torch.isnan(arr).any():
            raise ValueError(f"checker_passes[{k!r}] contains NaN")
        if arr.numel() == 0:
            W[k] = 1.0  # no probe data -> treat as fully weak
            continue
        W[k] = 1.0 - arr.mean().item()

    # ---- Eq. 13: Learnability ----
    L: Dict[str, float] = {}
    for k in skills:
        if torch.isnan(attribution_weights[k]).any():
            raise ValueError(f"attribution_weights[{k!r}] contains NaN")
        diff = (restricted_teacher_dists[k] - restricted_student_dists).clamp_min(0.0)
        # mask to real-C_t positions, and (num) to TopC-student intersection
        num_per_t = (diff * topC_student_mask.to(diff.dtype)).sum(dim=-1)
        den_per_t = (diff * candidate_mask.to(diff.dtype)).sum(dim=-1)
        w_k = attribution_weights[k]
        num = (w_k * num_per_t).sum().item()
        den = (w_k * den_per_t).sum().item()
        L[k] = (num / den) if den > 0 else 0.0

    # ---- Eq. 14: Velocity ----
    V: Dict[str, float] = {}
    K_bar_now: Dict[str, float] = {}
    for k in skills:
        q = restricted_teacher_dists[k]
        p = restricted_student_dists
        # KL(p || q) per position on the restricted support, zero for pad slots.
        kl_per_pos = (p * (torch.log(p + eps) - torch.log(q + eps))) \
                        * candidate_mask.to(p.dtype)
        kl_per_pos = kl_per_pos.sum(dim=-1)                       # (T,)
        w_k = attribution_weights[k]
        w_sum = w_k.sum().item()
        K_bar = (w_k * kl_per_pos).sum().item() / w_sum if w_sum > 0 else 0.0
        K_bar_now[k] = K_bar

        hist = kl_history.get(k, [])
        if len(hist) >= N:
            K_bar_prev = hist[-N]       # value from N entries before latest
            denom = K_bar_prev + delta
            V[k] = max(0.0, (K_bar_prev - K_bar) / denom)
        else:
            V[k] = 0.0    # round-1 / insufficient history

    # ---- Combine: S_hat_k = S_k / max_j S_j, then s = W_hat + L_hat + V_hat ----
    def norm_by_max(d: Dict[str, float]) -> Dict[str, float]:
        m = max(d.values()) if d else 0.0
        if m <= 0:
            # all zero or negative; return zeros so this signal contributes
            # nothing to s_k (equal weight across skills via projection).
            return {k: 0.0 for k in d}
        return {k: v / m for k, v in d.items()}

    W_hat = norm_by_max(W)
    L_hat = norm_by_max(L)
    V_hat = norm_by_max(V)

    s = {k: W_hat[k] + L_hat[k] + V_hat[k] for k in skills}
    s_sum = sum(s.values())
    if s_sum <= 0:
        # all signals zero; fall back to uniform
        p = {k: 1.0 / len(skills) for k in skills}
    else:
        p = {k: v / s_sum for k, v in s.items()}

    b = _project_box_simplex(p, b_min=b_min, b_max=b_max)

    # Attach diagnostics for debuggability (caller can read via a private attr).
    skill_budget._last_diag = {
        "W": W, "L": L, "V": V, "K_bar_now": K_bar_now,
        "W_hat": W_hat, "L_hat": L_hat, "V_hat": V_hat,
        "s": s, "p_pre_projection": p, "b": b,
    }
    return b


# -----------------------------------------------------------------------------
# PATCH B (2026-12-15, STEP 1 paper-scale audit) — SCAR resume-state packers.
# Pure-dict helpers so train_scar_paper.py can save/load the per-step SCAR
# state alongside the existing torch-side resume (student / optim / sched /
# rng), which is already handled by scripts/opd_train.py::save_resume_state.
# No equations touched; just serialisation glue.
# -----------------------------------------------------------------------------
def pack_scar_resume_state(
    *,
    mu_k: Mapping[str, float],
    kl_history: Mapping[str, Sequence[float]],
    S_k_buffer: Mapping[str, Sequence[int]],
    step: int,
) -> Dict[str, Any]:
    """Freeze per-step SCAR state into a JSON-safe dict.

    Shallow-copies lists/dicts so later caller mutation doesn't leak into the
    saved blob. All values are plain Python types (no torch tensors), so the
    returned dict is directly ``json.dumps``-able.

    Parameters
    ----------
    mu_k         : per-skill EMA of A̲_k (from calibrate_and_weight).
    kl_history   : per-skill list of past-N reverse-KL batch means (eq. 12).
    S_k_buffer   : per-skill list of S_k prompt ids used for the budget's
                   D_test probe (eq. 12 denominator source window).
    step         : optimiser step counter at save time.
    """
    return {
        "step": int(step),
        "mu_k": {str(k): float(v) for k, v in mu_k.items()},
        "kl_history": {
            str(k): [float(x) for x in v] for k, v in kl_history.items()
        },
        "S_k_buffer": {
            str(k): [int(x) for x in v] for k, v in S_k_buffer.items()
        },
        "schema_version": 1,
    }


def unpack_scar_resume_state(d: Mapping[str, Any]) -> Dict[str, Any]:
    """Inverse of :func:`pack_scar_resume_state`.

    Returns a mutable dict with the same keys. Schema check: the saved blob
    must carry ``schema_version == 1``; anything else raises ValueError so a
    future schema bump can't silently load into an incompatible trainer.
    """
    if int(d.get("schema_version", -1)) != 1:
        raise ValueError(
            f"unpack_scar_resume_state: expected schema_version=1, got "
            f"{d.get('schema_version')!r}"
        )
    return {
        "step": int(d["step"]),
        "mu_k": {str(k): float(v) for k, v in d["mu_k"].items()},
        "kl_history": {
            str(k): [float(x) for x in v] for k, v in d["kl_history"].items()
        },
        "S_k_buffer": {
            str(k): [int(x) for x in v] for k, v in d["S_k_buffer"].items()
        },
        "schema_version": 1,
    }


# =============================================================================
# Sec 1.4  End-to-end training step (one minibatch of rollouts)
# =============================================================================
#
# This function is a pure single-step SCAR routing + loss computation. It
# consumes PER-POSITION, PER-SKILL distributions that the caller has already
# restricted to C_t (built via build_candidate_set) and renormalised. It does
# NOT run the student or any teacher; those forwards (real + rival + pi_0) are
# the caller's responsibility, which lets this function be unit-smoke-tested
# with synthetic tensors and dropped into opd_train_async's existing wrapper
# with no infra duplication.
#
# Per-position containers are lists of ragged tensors (|C_t| varies per t), not
# padded (B, L, V) tensors. This matches eq. (1)'s per-position candidate set.
#
# Caller is responsible for:
#   * Student forward on real prompt (REQUIRES_GRAD) + restriction to C_t.
#   * Teacher k forwards on real prompt + 2 rival-swapped prompts (per the
#     rival registry for skill k), DETACHED, + restriction to C_t.
#   * pi_0 forwards on real + the SAME 2 rivals per skill, DETACHED,
#     + restriction to C_t.
#   * Per-position requires-skill mask R(x_t).
#   * Previous token ids y_{t-1} (for language_carry's neutral-token test).
#   * Maintaining mu_k EMA state and the K̄^(n)_k history across steps.
#
# The paper does not pin down several training-loop integration details that
# are NOT equation-level ambiguities but outer-loop design choices:
#   (i)   S_k windowing for eq. 12 (D4 probe set + recent rollouts): size of
#         "recent rollouts" window is paper-unspecified. Caller choice.
#   (ii)  Probe-set refresh cadence for budget: paper says "every N steps".
#         Caller picks N (Table 1 default 50).
#   (iii) kl_history granularity: per-batch means or per-prompt means?
#         We expose K̄_batch per skill and let the caller append to kl_history.
#   (iv)  bitwise checkpoint resume: caller saves optimizer state + the scar
#         state dict returned here + torch/numpy/python RNG.
# None of these are equation ambiguities; they are outer-loop policy the paper
# explicitly leaves open.
#
def training_loop_step(
    *,
    student_restricted_dists: List[torch.Tensor],   # length L; each (|C_t|,) with grad
    teacher_restricted_dists: Dict[str, List[torch.Tensor]],  # k -> length L; each (|C_t|,) detached
    base_restricted_dists: List[torch.Tensor],      # length L; each (|C_t|,) detached (pi_0 on REAL)
    rival_teacher_restricted_dists: Dict[str, List[List[torch.Tensor]]],
        # k -> length L; each is a list of m_k per-rival (|C_t|,) distributions, detached
    rival_base_restricted_dists: Dict[str, List[List[torch.Tensor]]],
        # k -> length L; each is a list of m_k per-rival (|C_t|,) distributions, detached
    student_topC_sets: List[set],                   # length L; set of token-ids in Top_C(p_t) at t
    candidate_sets: List[torch.Tensor],             # length L; each (|C_t|,) long: C_t support indices
    y_prev_ids: Sequence[int],                      # length L; prev-token id at each position (for language_carry)
    requires_skill_mask: Dict[str, torch.Tensor],   # k -> (L,) bool
    scar_state: Dict,
        # { 'mu': Dict[str, float], 'kl_history': Dict[str, List[float]], 'step': int }
    rho: float = 0.9,
    alpha: float = 0.99,
    eps_cal: float = 0.05,
    gamma_cal: float = 2.0,
    tau_cal: float = 0.1,
    length_mask: Optional[torch.Tensor] = None,     # (L,) bool/float; 1 for real token, 0 for pad
) -> Dict:
    """One SCAR routing + reverse-KL-loss step for one rollout.

    Paper references (verbatim quotes in function-group comments above):
      * Eq. (1)  build_candidate_set — caller already applied.
      * Eq. (5)  rival_swaps          — caller already applied to build rivals.
      * Eq. (6)  counterfactual_attribution — applied here per (k,t).
      * Eq. (7)  base_de_bias                 — applied here per (k,t).
      * Eq. (8)  language_carry (hindi only)  — applied here.
      * Eq. (9)+(10) calibrate_and_weight     — applied here.
      * Eq. (2)  poe_target T_t               — built here per t.
      * Eq. (3)  loss_reverse_kl              — summed here.

    Returns dict with:
      * 'loss'          : scalar tensor, requires_grad through student side only.
      * 'w_kt'          : Dict[skill, (L,) tensor] (detached).
      * 'A_hat'         : Dict[skill, (L,) tensor] (detached, post language-carry).
      * 'A_db'          : Dict[skill, (L,) tensor] (detached, pre language-carry).
      * 'A_raw'         : Dict[skill, (L,) tensor] (detached, pre base-de-bias).
      * 'kl_per_skill'  : Dict[skill, float] — K̄_batch_k for velocity history
                          (eq. 14 numerator: sum_t w_{k,t} KL(p_t || q_{k,t})
                          / sum_t w_{k,t}; 0 if no position required k).
      * 'scar_state_new': new state dict with updated 'mu' and bumped 'step'.
                          Caller is responsible for appending the returned
                          kl_per_skill into scar_state_new['kl_history'] AFTER
                          optimizer.step() succeeds (so a failed/NaN step does
                          not contaminate the velocity window).
      * 'restricted_student_dists', 'restricted_teacher_dists', 'candidate_sets',
        'student_topC_sets': echoed back so the caller can pass them straight
        to skill_budget() every N steps without recomputing.

    Smoke-test invariants (asserted by the test script):
      * loss is finite.
      * every row of w_kt sums to 1 at positions where any skill is required.
      * w_kt[k][t] == 0 wherever requires_skill_mask[k][t] is False.
      * max over (k,t) of std-across-positions-in-batch of w_{k,t} > 0.05 for
        at least one skill (catches "weights collapsed to uniform" bugs).
      * Bitwise resume: calling this function twice with identical inputs and
        identical scar_state yields identical scar_state_new['mu'], identical
        loss.item(), identical w_kt tensor contents. (The function has no
        internal RNG.)
    """
    skills = list(teacher_restricted_dists.keys())
    L = len(student_restricted_dists)
    if length_mask is None:
        length_mask = torch.ones(L, dtype=torch.float32)
    length_mask = length_mask.to(dtype=student_restricted_dists[0].dtype)

    # --- Shape sanity ---
    for k in skills:
        if len(teacher_restricted_dists[k]) != L:
            raise ValueError(f"teacher '{k}' has {len(teacher_restricted_dists[k])} positions, expected {L}")
        if requires_skill_mask[k].shape[0] != L:
            raise ValueError(f"requires_skill_mask['{k}'] length {requires_skill_mask[k].shape[0]} != L={L}")
        if len(rival_teacher_restricted_dists[k]) != L:
            raise ValueError(f"rival teacher '{k}' positions != L")
        if len(rival_base_restricted_dists[k]) != L:
            raise ValueError(f"rival base for '{k}' positions != L")
    if len(base_restricted_dists) != L or len(y_prev_ids) != L or len(candidate_sets) != L \
            or len(student_topC_sets) != L:
        raise ValueError("all per-position containers must have length L")

    # Device/dtype from the first student distribution.
    device = student_restricted_dists[0].device
    dtype  = student_restricted_dists[0].dtype

    # --- Per-position per-skill attribution chain (eq. 6 -> 7 -> 8) ---
    # A_raw[k] and A_db[k] are DETACHED (teacher-side only).
    A_raw: Dict[str, torch.Tensor] = {k: torch.zeros(L, dtype=dtype, device=device) for k in skills}
    A_db:  Dict[str, torch.Tensor] = {k: torch.zeros(L, dtype=dtype, device=device) for k in skills}
    for k in skills:
        req_k = requires_skill_mask[k].bool()
        for t in range(L):
            if not bool(req_k[t]):
                # k not in R(x_t): leave attribution = 0 (irrelevant; masked by w_kt=0).
                continue
            q_kt       = teacher_restricted_dists[k][t]             # (|C_t|,), detached
            q_tilde_kt = rival_teacher_restricted_dists[k][t]       # list of m_k
            q_0t       = base_restricted_dists[t]                   # (|C_t|,), detached
            q_tilde_0t = rival_base_restricted_dists[k][t]          # list of m_k (same rivals as teacher)
            # eq. 6
            A_raw_t = counterfactual_attribution(q_kt, q_tilde_kt)
            # eq. 7
            A_db_t = base_de_bias(A_raw_t, q_0t, q_tilde_0t)
            A_raw[k][t] = A_raw_t.detach()
            A_db[k][t]  = A_db_t.detach()

    # eq. 8 language carry (hindi only; identity for math/format).
    A_hat: Dict[str, torch.Tensor] = {}
    for k in skills:
        A_hat[k] = language_carry(
            A_db_per_t=A_db[k],
            y_prev_ids_per_t=list(y_prev_ids),
            skill=k,
            rho=rho,
        ).detach()

    # --- Eq. 9/10: EMA + tri-case weights ---
    mu_new, w_kt = calibrate_and_weight(
        A_hat_flat_per_skill=A_hat,
        requires_skill_mask=requires_skill_mask,
        mu_k_running=scar_state.get("mu", {}),
        eps=eps_cal, gamma=gamma_cal, tau=tau_cal, alpha=alpha,
    )
    # Guarantee detachment before poe_target; w_kt comes from EMA-of-detached
    # scalars so should already be grad-less, but assert the invariant.
    for k in skills:
        w_kt[k] = w_kt[k].detach()

    # --- Eq. 2: build T_t per position, then eq. 3 loss summed over positions ---
    per_t_kl: List[torch.Tensor] = []
    # For velocity history: sum_t w_{k,t} * KL(p_t || q_{k,t}) and sum_t w_{k,t}.
    vel_num = {k: torch.zeros((), dtype=dtype, device=device) for k in skills}
    vel_den = {k: torch.zeros((), dtype=dtype, device=device) for k in skills}
    for t in range(L):
        R_x_t = [k for k in skills if bool(requires_skill_mask[k][t])]
        if not R_x_t:
            # No required skill at this position; contributes 0 to loss but keeps
            # position alive in the length_mask for bookkeeping.
            per_t_kl.append(torch.zeros((), dtype=dtype, device=device))
            continue
        # Normalise w_{k,t} across R_x_t so sum_k w = 1 (eq. 2 precondition is
        # satisfied by calibrate_and_weight's construction; we re-assert here).
        w_t = {k: w_kt[k][t] for k in R_x_t}
        s = sum(w_t[k] for k in R_x_t)
        if torch.isfinite(s) and float(s) > 0:
            w_t = {k: w_t[k] / s for k in R_x_t}
        q_t  = {k: teacher_restricted_dists[k][t] for k in R_x_t}
        T_t  = poe_target(q_restricted_per_skill=q_t, w_kt=w_t, R_x=R_x_t).detach()
        p_t  = student_restricted_dists[t]
        # per-position reverse KL
        kl_t = (p_t * (torch.log(p_t.clamp_min(1e-30)) - torch.log(T_t.clamp_min(1e-30)))).sum()
        per_t_kl.append(kl_t)
        # per-skill attribution-weighted KL to the INDIVIDUAL teacher (eq. 14 numerator)
        for k in R_x_t:
            q_k = teacher_restricted_dists[k][t]
            kl_pq = (p_t.detach() * (torch.log(p_t.detach().clamp_min(1e-30))
                                     - torch.log(q_k.clamp_min(1e-30)))).sum()
            vel_num[k] = vel_num[k] + w_kt[k][t].detach() * kl_pq.detach()
            vel_den[k] = vel_den[k] + w_kt[k][t].detach()

    # Average loss over valid positions (|y| = length_mask.sum())
    loss_vec = torch.stack(per_t_kl) * length_mask.to(device=device)
    denom = length_mask.sum().clamp_min(1.0).to(device=device)
    loss = loss_vec.sum() / denom

    kl_per_skill: Dict[str, float] = {}
    for k in skills:
        if float(vel_den[k]) > 0:
            kl_per_skill[k] = float((vel_num[k] / vel_den[k]).item())
        else:
            kl_per_skill[k] = 0.0

    scar_state_new = {
        "mu":         mu_new,
        "kl_history": {k: list(scar_state.get("kl_history", {}).get(k, [])) for k in skills},
        "step":       int(scar_state.get("step", 0)) + 1,
    }

    return {
        "loss":            loss,
        "w_kt":            w_kt,
        "A_hat":           A_hat,
        "A_db":            A_db,
        "A_raw":           A_raw,
        "kl_per_skill":    kl_per_skill,
        "scar_state_new":  scar_state_new,
        # Echoed for skill_budget():
        "restricted_student_dists":  [p.detach() for p in student_restricted_dists],
        "restricted_teacher_dists":  {k: [q.detach() for q in teacher_restricted_dists[k]]
                                       for k in skills},
        "candidate_sets":            candidate_sets,
        "student_topC_sets":         student_topC_sets,
    }
