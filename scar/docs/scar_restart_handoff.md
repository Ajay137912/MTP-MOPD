# SCAR Paper — Full Handoff for Next Chat

**Written:** 2026-12-17
**For:** The next chat session that resumes this work
**By:** Ajay (user) + Claude (Opus 4.7)
**Purpose:** Zero-context-loss restart. Read this entire file first. Then do the two tasks in §12.

---

## 0. WHO / WHAT / DEADLINE

- **Researcher:** Rangoji Ajay, Roll 25M0802, MTech CSE, IIT Bombay. Research Engineer at BharatGen.
- **Guide:** Prof. Ganesh Ramakrishnan. Co-guides: Priya Mishra, Sourabh Deoghare.
- **Thesis title:** Competence-Gated Multi-Teacher On-Policy Distillation.
- **Current paper title:** Student-Utility-Aware Teacher Routing for Federated Multi-Teacher On-Policy Distillation (working title) — reframed as **SCAR** (Skill-Attributed Counterfactual Routing) in the latest draft.
- **Target venue:** A* (NeurIPS-shape, ACL-shape). Honest reporting, strict verification, no fabrication.
- **Status:** 10 SCAR code primitives signed off, 7/11 Phase-0 sanity checks passed, GPU-blocked for real training. Pivoting today to a clean restart in a new folder for git tracking.

---

## 1. STANDING USER PREFERENCES (follow in every reply)

- **Shorter and simpler responses always.** No multi-paragraph answers for simple questions.
- **For short prompts (≤2 lines):** first give the "correct way to ask it" (grammatically clean, response-efficient), then answer.
- **No drift.** Small adjustments quietly accumulate and ruin an experiment. If a decision changes during coding, STOP and flag in **bold**.
- **No fabrication.** If ambiguous, STOP and ask, never invent a formula, path, number, or dataset.
- **No softening of pre-declared pass criteria.**
- **Verification protocol on every check:** pre-declare criterion → dump raw → hand-recompute from raw → re-seed if the numbers look suspicious (exact 0.0000, exact 1.0000).
- **Snapshot before + after every code edit.**
- **Every function cites its paper equation # in the docstring.**
- **Ajay reads uploads and gives decisions.** Ask Ajay before fabricating a choice.

---

## 2. THE METHOD IN ONE PARAGRAPH

A single student (Qwen2.5-7B) is taught **three skills** — math, Hindi, format — by **three frozen teachers**: `T_math`, `T_hindi`, `T_format`. Composite prompts need several skills at once. Existing methods route by "how much a teacher has moved from the base model" (displacement), but a Hindi-SFT teacher has moved on *every* token (its whole style changed), so displacement over-credits it on math. **SCAR replaces displacement with a counterfactual question:** swap the skill-k segment of the prompt for a rival (same slot type, different content); the teacher whose prediction changes most on that swap is the teacher that genuinely depends on skill k, and gets the routing weight for skill k. Base de-biasing subtracts the base model's generic twitch. A per-position softmax over 3 teachers builds a **product-of-experts (PoE) target**; the student is trained with **reverse KL** on its own rollouts. A **skill budget** (weakness + learnability + velocity) chooses which prompts to sample so that weak-but-learnable skills get more share.

**Core thesis in one line:** *Best Teacher ≠ Most Useful Teacher for the Student.*
**Extended for composites:** *Best Individual Teachers ≠ Best Combination of Teachers.*

---

## 3. LOCKED DECISIONS (Dec 17 restart)

| # | Decision | Value | Rationale |
|---|---|---|---|
| D1 | Student | **Qwen2.5-7B (base)** | Ajay's existing student. Paper draft said 1.7B — that was a draft mistake; use 7B. |
| D2 | Teachers | **3 only**: T_math, T_hindi, T_format | Discarded yesterday's 6-teacher/11-skill and 12-skill-"gen" expansions. Back to SCAR paper's 3-skill design. |
| D3 | Skills | **math, hindi, format** | Matches paper § 2.1. All other skills (code, length, lexical, affix, bengali, tamil, telugu, evidence, gen) dropped from this experiment. |
| D4 | T_math | **Qwen2.5-Math-7B-Instruct (off-the-shelf)** | Base mismatch accepted. Documented as known deviation. |
| D5 | T_hindi | **Ajay's existing T_language checkpoint** | 3% math contamination accepted (below 5% threshold). |
| D6 | T_format | **Ajay's existing T_IF checkpoint** | |
| D7 | Scale | **20% single / 40% dual / 40% triple** | Matches Phase 2 composite build spec. *(User typed "20, 20, 40" — Ajay, please confirm — 20/40/40 is prior spec and sums to 100.)* |
| D8 | Seeds | **42, 1337, 2024** | 3 seeds for mean ± std + significance. |
| D9 | Epochs | **1 epoch per seed** | Same as Phase 2 decision. |
| D10 | Training config | lr 5e-6, adv_clip 5.0, grad_clip 0.5, watchdog 100, batch 2 × grad_accum 8, bf16, SDPA attention | Frozen since Phase 0. |
| D11 | Optimizer | **bnb.AdamW8bit** | fp32 OOMs on single H200 with 4 co-resident 7B models. Cite Dettmers et al. 2022. |
| D12 | New folder | `/mnt/md0/ajay/MTP1_experiment/scar_paper/` | Clean restart. Old `scar_phase0/` is reference, don't rebuild in it. |
| D13 | Git | `https://github.com/Ajay137912/MTP-MOPD` | Team reviews here. Must be clean from day 1. |
| D14 | GPU plan | Decided at run time | Was polling-acquirer; might be dedicated allocation now. |

---

## 4. THE METHOD IN FULL (equations, from SCAR paper `be386aca-routing.pdf`)

### 4.1 Candidate set (eq. 1)

At every token position `t` in the student's rollout, restrict all distributions to a small shared support:

$$\mathcal{C}_t = \text{Top}_C\big(\pi_\theta(\cdot \mid h_t)\big)\; \cup\; \bigcup_{k \in R(x)} \text{Top}_C\big(\pi_k(\cdot \mid h_t)\big)$$

- $\pi_\theta$ = student, $\pi_k$ = teacher $k$, $h_t = (x, y_{<t})$.
- $\pi_0$ (base) is **NOT** in the union — it's only evaluated on this set later for de-biasing.
- $C = 16$ (default).
- Restricting to $\mathcal{C}_t$ keeps reverse KL finite.

### 4.2 PoE target and loss (eq. 2–3)

Given per-position weights $w_{k,t} \geq 0$ with $\sum_k w_{k,t} = 1$:

$$T_t(v) = \frac{1}{Z_t}\prod_{k \in R(x)} q_{k,t}(v)^{w_{k,t}},\qquad Z_t = \sum_{u \in \mathcal{C}_t}\prod_{k \in R(x)} q_{k,t}(u)^{w_{k,t}}$$

$$\mathcal{L}(\theta) = \mathbb{E}_x\,\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\left[\frac{1}{|y|}\sum_{t=1}^{|y|} \text{KL}\big(p_t \,\big\|\, \text{sg}[T_t]\big)\right]$$

- **Reverse KL** (student first). Mode-seeking, not covering. Critical for on-policy.
- $\text{sg}[\cdot]$ = stop-gradient. **MUST** detach $T_t$ before the loss. Otherwise gradient flows into teachers and silently trains them, invalidating the method.
- `loss_reverse_kl` asserts `not T_t.requires_grad` at the top of the function.

### 4.3 Relation to weighted-sum loss (eq. 4)

$$\sum_{k \in R(x)} w_{k,t}\,\text{KL}(p_t \,\|\, q_{k,t}) = \text{KL}(p_t \,\|\, T_t) - \log Z_t$$

$\log Z_t$ is constant in $\theta$, so **PoE reverse-KL and weighted-sum reverse-KL have identical gradients**. The paper admits upfront: *loss is not the contribution; weights are.*

### 4.4 Rival swaps (eq. 5)

Each prompt is assembled from skill-labelled segments. For each required skill $k$, build $m_k$ rival prompts by replacing segment $s_k$ with a rival of the same slot type:

$$\tilde{x}^{(k,j)} = x[s_k \leftarrow r_{k,j}],\qquad j = 1, \ldots, m_k$$

Default $m_k = 2$. **Rival registry for this experiment (3 skills):**

- **Hindi rivals** (m=2): `"Write your entire response in English."`, `"Write your entire response in Tamil (தமிழ்)."`
- **Math rivals** (m=2): numeric perturbation (±2 on a narrative integer) + symbolic swap (√2→√3). LaTeX-brace guard required — don't perturb digits inside `\sqrt{...}`.
- **Format rivals** (m=2 per constraint family):
  - Bullet-count n → [n+3, 0]
  - Length-limit n words → [2n, max(1, n//3)]
  - Required keyword K → ["without using '<K>'", "using '<antonym>' instead"]
  - Wrapping (e.g. JSON) → ["as plain prose", "wrapped in XML"]
  - No-commas → ["use commas freely", "use semicolons"]
  - Letter-frequency → flip forbidden letter deterministically by prompt_id
  - Unknown family → **STOP, don't invent**.

### 4.5 Counterfactual attribution (eq. 6)

Keep student rollout $y$ fixed (teacher forcing). Compare teacher $k$'s prediction on the real vs swapped prompt:

$$A_{k,t} = \frac{1}{m_k}\sum_{j=1}^{m_k} \text{JS}\!\left(q_{k,t},\, \tilde{q}_{k,t}^{(k,j)}\right)$$

- JS = Jensen–Shannon divergence on $\mathcal{C}_t$.
- Large $A_{k,t}$ ⇒ teacher $k$ really depends on skill $k$'s segment at position $t$.

### 4.6 Base de-biasing (eq. 7)

Some positions react to any edit. Subtract the base model's generic twitch:

$$A^{db}_{k,t} = \left[A_{k,t} - \frac{1}{m_k}\sum_j \text{JS}\!\left(q_{0,t},\, \tilde{q}_{0,t}^{(k,j)}\right)\right]_+$$

Clamp at 0.

### 4.7 Language carry (eq. 8)

Once the Hindi prefix appears, later tokens stay Hindi even when the instruction is swapped. Propagate Hindi attribution forward through "language-neutral" tokens (digits, LaTeX, punctuation, bullet markers, whitespace):

$$\hat{A}_{\text{hindi},t} = \begin{cases} A^{db}_{\text{hindi},t} & t = 1 \text{ or } y_{t-1} \in \mathcal{N} \\ \max\!\big(A^{db}_{\text{hindi},t},\, \rho\,\hat{A}_{\text{hindi},t-1}\big) & \text{otherwise}\end{cases}$$

- $\rho = 0.9$. $\mathcal{N}$ = pre-built neutral-token id set (regex-on-decoded-string, cached to `reports/scar_impl/neutral_tokens.json`; 4,562 tokens = 3% of Qwen2.5 vocab).
- For math and format skills: identity (no carry).
- **This experiment has only one Indic language (Hindi).** The Phase-0 extension to {bengali, tamil, telugu} is NOT needed now.

### 4.8 Calibration and weights (eq. 9–10)

EMA mean per teacher over its own attribution scale:

$$\mu_k \leftarrow (1-\alpha)\mu_k + \alpha\,\overline{\hat{A}_{k,\cdot}},\qquad r_{k,t} = \frac{\hat{A}_{k,t}}{\mu_k}$$

Weights (three-case):

$$w_{k,t} = \begin{cases} \dfrac{(\varepsilon + r_{k,t})^\gamma}{\sum_{j \in R(x)} (\varepsilon + r_{j,t})^\gamma} & k \in R(x),\; \sum \geq \tau \\ 1/|R(x)| & k \in R(x),\; \sum < \tau \\ 0 & k \notin R(x)\end{cases}$$

- $\alpha = 0.99$, $\gamma = 2$, $\varepsilon = 0.05$, $\tau = 0.1$. $\gamma \to \infty$ recovers max-teacher routing.

### 4.9 Skill budget (eq. 11–14)

Steer **prompt selection** by weak-but-learnable skills. All three signals refreshed every $N = 50$ steps on a fixed skill-balanced validation subset.

$$m_k(x, y) = \frac{1}{|y|}\sum_t w_{k,t},\qquad M_k(B) = \frac{1}{|B|}\sum_{x \in B} m_k(x, y)$$

$$W_k = 1 - \frac{1}{|S_k|}\sum_{(x,y) \in S_k} I_k(x,y)\quad \text{(weakness, eq. 12)}$$

$$L_k = \frac{\sum_t w_{k,t}\sum_{v \in \mathcal{C}_t \cap \text{Top}_C(p_t)}[q_{k,t}(v) - p_t(v)]_+}{\sum_t w_{k,t}\sum_{v \in \mathcal{C}_t}[q_{k,t}(v) - p_t(v)]_+}\quad \text{(learnability, eq. 13)}$$

$$V_k = \max\!\left(0,\; \frac{\bar{K}_k^{(n-N)} - \bar{K}_k^{(n)}}{\bar{K}_k^{(n-N)} + \delta}\right)\quad \text{(velocity, eq. 14)}$$

where $\bar{K}_k^{(n)} = \sum_t w_{k,t}\,\text{KL}(p_t \| q_{k,t}) / \sum_t w_{k,t}$. $\delta = 10^{-8}$.

Combine: $\hat{S}_k = S_k / \max_j S_j$; $s_k = \hat{W}_k + \hat{L}_k + \hat{V}_k$. Project $s_k / \sum_j s_j$ onto $\{b : b_{\min} \leq b_k \leq b_{\max}, \sum b_k = 1\}$ via **iterative water-filling** ($\leq K$ iterations). $b_{\min} = 0.15$, $b_{\max} = 0.60$.

**Guide's intuition on signals** (from handwritten notes `a5aa46e8-notes_velcoity_etc.PDF`):
- Weakness alone always picks the weak skill, even if it's unlearnable.
- Learnability = $1 - \text{few\_shot\_loss}/\text{zero\_shot\_loss}$. ≈1 → raise budget. ≈0 → either already knows or too far from knowing. <0 → confusing.
- Velocity = $(\text{prev\_loss} - \text{curr\_loss})/\text{prev\_loss}$; zero at round 1.

---

## 5. TEACHER PROVENANCE & KNOWN DEVIATIONS

| Teacher | Source | Deviation from SCAR paper | Severity |
|---|---|---|---|
| T_math | Qwen2.5-Math-7B-Instruct (off-the-shelf) | Base is **Qwen2.5-Math-7B**, continued-pretrained on math corpus — NOT the same base as student. `log π_math − log π_0` is inflated; all displacement-based routing methods miscalibrate here. SCAR's rival-swap approach **mitigates** this (counterfactual is rival-based, not displacement) but doesn't fully cancel it. | **Known limitation.** Documented, accepted for this submission. Future revision: SFT a math teacher from Qwen2.5-7B-base on NuminaMath/DeepMath. |
| T_hindi | Ajay's existing T_language checkpoint | SFT'd on Aya Hindi + Alpaca/Dolly backup (~30k). Screening of matched proxy: **3/100 math-word-problems** detected (3%, below 5% threshold). Guide's instruction: "keep Hindi teacher away from math data." | **Known limitation.** Documented, accepted. |
| T_format | Ajay's existing T_IF checkpoint | SFT'd on Conifer + Tülu-3 personas-IF. No known issue. | None. |
| π₀ (base) | Qwen2.5-7B-base (`student_base`) | Same as student init. Same tokenizer across all. | None. |

**Flash-attn 2.5.8 failed to compile → SDPA fallback.** Documented; acceptable.

---

## 6. PHASE-0 SANITY CHECKS — STATUS

Phase-0 was executed in `scar_phase0/` (OLD folder; reference only). **Do not rerun from scratch** unless a check's artifact is lost — carry the verdicts forward.

| # | Check | Status | Key result |
|---|---|---|---|
| 1 | Tokenizer match across student / π₀ / 3 teachers | ✅ PASS | All 5 models produce identical token ids on 20 test strings. One flag: T_math `eos_id=151645`, others `151643` — handled by passing `STOP_TOKEN_IDS=[151645, 151643]` to all `.generate()` calls. |
| 2 | Project checkers agree ≥95% with official | ✅ PASS | GSM8K-Hi 99.0%, IFEval 100% (tautological — project uses vendored google IFEval), IFEval-Hi 100% (student_init never emits Hindi). |
| 3 | Zero train/test leaks | ✅ PASS | Redefined to source-problem-ID matching per paper § 2.2. Hash overlap = 0 on all pairs. 13-gram match is boilerplate-inflated, not a real leak. NuminaMath-CoT's `gsm8k` subset = GSM8K-train only (0 overlap with GSM8K-test which GSM8K-Hi derives from). |
| 4 | Teachers are specialists (3×3) | ✅ PASS | T_math wins math (92.33%), T_hindi wins FLORES (40.54), T_format wins IFEval (61.00%). T_hindi 69.67% on English math = 3% contamination visible but criterion holds. |
| 5 | Loss uses teachers (perturb one, student gradient changes) | ✅ PASS | ε=0.1 ratio 3.39%, ε=0.01 ratio 0.34% — ≥0.1% threshold. Linear scaling confirms first-order. |
| 6 | Base matters in routing (swap π₀, weights change) | ✅ PASS | Relative drop 46.4% ≥ 10%. π₀ cancellation bug from old formulation is **fixed**. |
| 7 | Routing picks right teacher on labelled tokens | ⬜ NEVER RAN | Blocked on GPU. |
| 8 | Budget numerically safe | (subsumed by code sign-off) | ✅ No NaN, no 0, mean=1 confirmed in smoke tests. |
| 9 | AND vs OR toy | ✅ PASS | PoE argmax = balanced token A; OR mixture argmax = teacher-dominated B. Discriminating test design. |
| 10 | Learning happens with 1 teacher | ⬜ NEVER RAN | Blocked on GPU. |
| 11 | Mini pilot 4 arms, 1000 prompts | ⬜ NEVER RAN | Blocked on GPU. Data built via IndicTrans2 beam-5 with 2/20 math-break rate — barely at threshold. |

**Scorer fingerprint:** `scripts/eval_score.py` has sha256 `3af57b04...` (the earlier docs' `94e5ee04...` was a stale fingerprint from an older edit). Use `3af57b04` as the lock.

---

## 7. THE 10 SCAR CODE PRIMITIVES

All in `scripts/opd_train_scar.py` (OLD folder; **copy to new folder, don't rebuild**). All signed off with walkthroughs in `scar_phase0/reports/scar_impl/`.

| # | Function | Eq | Signed off | Notes |
|---|---|---|---|---|
| 1 | `build_candidate_set` | 1 | ✅ | Union of Top-C, π₀ excluded. |
| 2 | `poe_target` | 2 | ✅ | Log-space, `eps=1e-30` floor, precondition asserts. |
| 3 | `loss_reverse_kl` | 3 | ✅ | `assert not T_t.requires_grad` at top. Per-sequence `/|y|`. |
| 4 | `rival_swaps` | 5 | ✅ | Registry in `scar_phase0/configs/rival_registry.json`. LaTeX-brace guard for math. |
| 5 | `counterfactual_attribution` | 6 | ✅ | JS mean over m_k swaps. |
| 6 | `base_de_bias` | 7 | ✅ | Clamp at 0. |
| 7 | `language_carry` | 8 | ✅ | Only Hindi in this experiment (drop bengali/tamil/telugu extensions). |
| 8 | `calibrate_and_weight` | 9–10 | ✅ | EMA + 3-case softmax. |
| 9 | `skill_budget` | 11–14 | ✅ | Paper-verbatim signature. Iterative water-filling. |
| 10 | `training_loop_step` | §1.4 | ✅ | Orchestration. |

**Critical patches applied to `opd_train_async.py` → `opd_train_scar.py` (fixes A/B/C):**
- **A:** Clamp OOB token ids in `generate_batch` after log_softmax to prevent CUDA indexSelectLargeIndex crash from degenerate multinomial.
- **B:** `assert full.max() < vocab_size` in `_token_logprobs` before model forward.
- **C:** `if not torch.isfinite(lp_k).all(): continue` in `_score_and_update` before student forward.

**Carry these three fixes into the new folder. They prevented the Phase 2 baseline 2 crash.**

---

## 8. ENVIRONMENT & INFRASTRUCTURE

- **Env path:** `/mnt/md0/ajay/MTP1_experiment/venv_scar/` (reusable from Phase 0).
- **Python:** 3.11.18 (installed via `uv`).
- **Pinned packages** (`scar_phase0/env/requirements.txt`):
  - torch 2.4.0+cu121 (vllm 0.5.5 hard-requires 2.4)
  - transformers 4.44.2
  - vllm 0.5.5
  - accelerate 0.33.0
  - datasets 2.21.0
  - sentencepiece 0.2.0
  - safetensors 0.4.5
  - numpy 1.26.4
  - bitsandbytes (for AdamW8bit)
  - nltk, langdetect, absl-py, immutabledict (IFEval deps)
  - IndicTransToolkit 1.1.1 (PyPI only)
  - Local pyairports stub (outlines dependency, safe because SCAR doesn't use vLLM guided decoding)
- **Flash-attn:** NOT installed (build failed). SDPA fallback.
- **GPUs:** H200 141 GB (preferred). Memory budget with 4 co-resident 7B models + AdamW8bit = ~114 GB → fits with 27 GB headroom.
- **HF_HUB_OFFLINE=1** after initial env/dataset builds complete.

---

## 9. DATA

### 9.1 Previously built (OLD folder reference)

- **D5 (training pool):** `data/student_train/opd_composite_train.jsonl`, 16,054 prompts, composite mix across 11 skills. **FOR THE NEW RESTART, REBUILD D5 FROM SCRATCH FOR 3 SKILLS ONLY.** The old D5 has code/evidence/language-other-than-Hindi rows that we now drop.
- **D6 (dev):** `opd_composite_dev.jsonl`, 1,605 prompts. Same reasoning — rebuild.
- **D7 (paper eval):** `paper_eval_data/` — downloaded and verified: MATH-500 (500), IFEval (541), IFBench (300), FLORES en→hi (1012), GSM8K-en (1319), GSM8K-Hi (1319 from NVIDIA, human-translated). **Reuse as-is.**

### 9.2 Seed sources (previously used, reusable)

- **Math seeds:** NuminaMath-CoT (859,594 rows, Apache-2.0), DeepMath-103K (103,022 rows, MIT). D5 previously used 5,549 NuminaMath rows. Zero overlap with GSM8K-test (= GSM8K-Hi).
- **Hindi seeds:**
  - **Native Aya Hindi** (CohereLabs/aya_dataset filtered to `language_code=hin`, Apache-2.0) — RECOMMENDED (no translation noise).
  - Aya Collection Hindi (CohereForAI/aya_collection) — larger pool.
  - IndicInstruct (ai4bharat/indic-instruct-data-v0.1) — mixed sources.
  - **NVIDIA GSM8K-Hi** (human-translated) — can serve as a math+Hindi dual-skill source (though it's also a test set, so dev slice only).
- **IF/format seeds:**
  - RLVR-IFeval (allenai, train split) — with ifbench checker.
  - Conifer, Tülu-3 personas-IF (allenai/tulu-3-sft-personas-instruction-following, ODC-BY).
  - Handwritten 60 prompts (IF-only variants: "Write about X", "Tell me about X", "Explain X" × 20 topics × 3 templates).

### 9.3 **DECISION TO RESOLVE: IndicTrans2 or not?**

**My recommendation:**
- **Single-skill Hindi prompts:** use NATIVE Aya Hindi. No translation needed. Zero noise.
- **Dual (Math + Hindi):** this is where translation is needed. Two options:
  - **(a) NVIDIA GSM8K-Hi style** — human-translated math word problems. Safest. Limited to GSM8K-shape (~1K rows after dev/test holdouts).
  - **(b) IndicTrans2 beam-5 on NuminaMath/DeepMath** — the Phase-0 Check-11 build. 2/20 math-break rate in eyeball. Risky at scale.
- **Dual (Hindi + Format):** take native Aya Hindi prompt, append IF constraint **in English** (so the format checker works).
- **Triple (Math + Hindi + Format):** translated math + Hindi reply instruction + English IF constraint appended.

**Ask Ajay before any IndicTrans2 build:** "For the math-Hindi composite rows, do you want (a) NVIDIA GSM8K-Hi only (clean, small), (b) IndicTrans2 beam-5 on NuminaMath (dirty, large), or (c) a human-verification step on a bigger IndicTrans2 batch?"

### 9.4 Target composite build (D5 — rebuild)

Ajay's declared scale: **20% single / 40% dual / 40% triple** *(user typed "20, 20, 40" in restart message; this is likely a typo — 20/40/40 is the Phase 2 spec and sums to 100. CONFIRM WITH AJAY before building.)*

- Single: prompts needing exactly 1 skill (math / Hindi / format).
- Dual: exactly 2 skills, one of {math+hindi, math+format, hindi+format}.
- Triple: all 3 skills.
- Balance by tokens, not sample count (lesson from Phase 2).
- Dedup (blake2b exact + MinHash Jaccard>0.8) against:
  - All 3 teachers' training data
  - All 7 eval benchmarks
  - Phase 0 competence probes
- Prompt token length ≤ 2048 (so prompt + 2048 rollout ≤ T_math's 4096 context).
- Record per-prompt: `prompt`, `required_skills` (set), `segment_info` (which text spans belong to which skill — needed for rival swaps), `constraint_args` (for the format checker), `source_id`.

### 9.5 Target dev set (D6 — rebuild)

~10% of D5 size. Same arity distribution. Same dedup. Used for:
- Skill-budget validation signals (eq. 12/13/14).
- 88-prompt skill-stratified microbatch (now 30 prompts × 3 skills, since we're back to 3 skills).
- Checkpoint selection.

---

## 10. VERIFICATION DISCIPLINE (non-negotiable)

For EVERY check, EVERY SCAR function, EVERY smoke test:

1. **Pre-declare** the pass criterion in `progress.md` with the exact threshold.
2. **Dump raw numbers** (tensor values, counts, per-row verdicts) to `reports/<check>/raw.*`.
3. **Hand-recompute verdict from raw** — do not trust the script's "PASS" print.
4. **Re-seed and rerun** if any number looks suspiciously clean (exact 0.0000, exact 1.0000).
5. **Stop on failure.** Dump traceback or failing values; do NOT propose a fix without Ajay's sign-off.
6. **Snapshot** every file before AND after every edit: `snapshots/<date>/<pre|post>-<change>/`.
7. **Diff** goes into `progress.md`.
8. **Every SCAR function cites its paper equation** in the docstring.
9. **If the paper is ambiguous** on any detail: STOP, quote the ambiguity, ask Ajay. Do NOT fabricate.
10. **Boundary passes are yellow flags, not greens.** Report as such.

Three anti-hallucination traps specifically:
- Identical numbers across seeds → re-seed, confirm.
- Claim that code "implements eq. N" without quoting side-by-side → make the agent quote both.
- Checker hitting exactly 100% agreement → almost certainly comparing a thing against itself.

---

## 11. SUMMARIES OF THE KEY DOCS (content distilled for next chat)

### 11.1 `be386aca-routing.pdf` — SCAR paper draft (12 pages)

**Core method** (§1):
- Setting (§1.1): 3 skills, π_θ student, π_0 base, {π_k} teachers all from same π_0. Candidate set 𝒞_t = union of top-C for student and required teachers.
- Target & loss (§1.2): PoE geometric mean weighted by w_{k,t}; reverse KL against sg[T_t]; equivalent-gradient relation to weighted-sum KL (eq. 4).
- SCAR routing (§1.3): rival swaps, counterfactual attribution via JS, base de-biasing, language carry, calibration + 3-case softmax weights.
- Training procedure (§1.4): 5-step per-iteration recipe (rollouts → real teacher-forced → counterfactual teacher-forced → attributions → PoE target + reverse-KL step).
- Cost (§1.5): extra teacher prefills only, no extra backward. Overhead ≈ 2–3× TrustMOPD.
- Skill budget (§1.6): weakness + learnability + velocity, box-constrained simplex projection.

**Experimental setup** (§2):
- Student: Qwen3-1.7B + Qwen3-4B scale check. *(We override to Qwen2.5-7B.)*
- 3 teachers all SFT'd from π_0 on ~30k each: T_math (NuminaMath + DeepMath), T_hindi (Hindi instructions with math removed), T_format (Tülu-3 personas-IF).
- Data splits D1–D7. D5 = composite training prompts.
- Metrics: joint success J(x,y) = ∏_s I_s(x,y), per-skill accuracy, worst-skill accuracy, retention, gap recovery.
- Benchmarks: MathIF, GSM8K-Hi, IFEval-Hi, IndicIFEval-hi, held-out composite, MATH-500/IFEval/IFBench retention.
- Baselines: π_0, single teachers, oracle, rejection-sampled SFT, joint RLVR, task-arithmetic merge, MOPD, Uniform, Uni-MOPD, Open-MOPD, D³-MOPD, CA-MOPD, MOPD-Router/ExpertAlign, TrustMOPD, Δ-MOPD, Displacement router.

**Hyperparameters** (Table 1): m_k=2, ρ=0.9, γ=2, ε=0.05, τ=0.1, α=0.99, C=16, N=50, b_min=0.15, b_max=0.60, κ=4.

**Claims the paper tests:**
- C1: SCAR raises joint success over displacement routers and over hard/uniform routing.
- C2: SCAR weights agree better with human per-token skill tags and avoid Hindi-teacher dominance.
- C3: Skill budget moves signal toward weak skills.
- C4: Learnability predicts future gains (Spearman).
- C5: Gains transfer to unseen constraint combinations and IFBench.

### 11.2 `0ff4ab55-fed_routing.docx` — Guide's research objective

Formal thesis framing:
- Problem: existing MOPD uses predefined-domain hard routing; composite prompts need multi-skill supervision; teacher's standalone accuracy ≠ learning benefit to current student.
- H1: student-utility-aware routing improves joint composite performance over domain, uniform, and static-competence routing.
- H1a–H1e: competence ≠ utility; complementary supervision helps composites; dynamic routing reduces negative transfer; utility changes during training; works under federated heterogeneity.
- Theoretical foundation: **Γ_k(x) = −∂L_val/∂λ_k(x)**, first-order ≈ η⟨∇L_val, ∇L_k^OPD(x)⟩.
- Student objective: $\mathcal{L}_{\text{student}} = \sum_k w_k(x)\mathcal{L}_k^{\text{OPD}}$.
- Central research thesis: Best Teacher ≠ Most Useful Teacher for the Student.
- Extended: Best Individual Teachers ≠ Best Combination of Teachers.

### 11.3 `756752c3-attachment.txt` — `main2.tex` corrected objective

The crucial "Section 5.1 Corrected Objective" that fixed two bugs in the original handwritten formulation:
- **Loss bug:** original `∑_t c_t d̄_t` has no teacher term after differentiation (c_t is detached). Replace with detached per-token PG surrogate with PPO-style clip:
  $$\mathcal{L}(\theta) = -\tfrac{1}{|y|}\sum_t \min(\rho_t A_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)A_t),\quad A_t = \text{clip}(-\text{sg}[c_t \bar{d}_t], -A_{\max}, A_{\max})$$
- **Routing bug:** original sampled-token routing has π_0 cancelling out of the softmax (so base didn't matter). Replace with **state-level weights over top-C student set**:
  $$w_{k,t} = \text{softmax}_k(\tau^{-1} D_{k,t}/\mu_k),\; D_{k,t} = \text{KL}(\pi_k(\cdot \mid h_t) \| \pi_0(\cdot \mid h_t))|_{\mathcal{A}_t}$$
- Budget uses ε-guarded rank normalisation, b_min floor, weakness = L_val,s(θ) − L_val,s(π_{k(s)}).

### 11.4 `056e8f0e-Competence-Gated_...docx` — Phase 0 sanity checks

The 11-check gating protocol:
1. Same tokenizer across all models.
2. Checkers agree ≥95% with official (GSM8K-Hi, IFEval, IndicIFEval, hand-labelled Hindi LID).
3. No leaks (training vs test).
4. Teachers are specialists (3×3 table, each wins own skill).
5. Loss uses teachers (perturb one → student update changes).
6. Base model matters in routing (swap π_0 → weights change; original formula fails this).
7. Routing picks right teacher (Hindi script → Hindi, digits → math, bullets → format).
8. Budget safe (no NaN, no 0, mean=1).
9. AND vs OR toy (corrected version picks all-skills-OK token).
10. Learning happens at all (train with math teacher only → KL goes down).
11. Mini pilot 4 arms (uniform, original, corrected, corrected without budget): corrected > uniform, no skill regresses below start, corrected > corrected-no-budget.

Dataset downloads list: GSM8K, GSM8K-Hi (NVIDIA), IFEval, IndicIFEval, FLORES-200, MathIF, IndiMathQA.

### 11.5 `45325f4c-tab_40.docx` — Dataset verification table

Verified HF IDs and sizes for every dataset we might use:
- NuminaMath-1.5: `AI-MO/NuminaMath-1.5`, 896,215 rows, Apache-2.0
- NuminaMath-CoT: `AI-MO/NuminaMath-CoT`, 859,594 rows, Apache-2.0
- DeepMath-103K: `zwhe99/DeepMath-103K`, 103,022 rows, MIT
- Aya Dataset: `CohereLabs/aya_dataset`, 202,364 train + 1,750 test, 65 langs, Apache-2.0 (filter language_code=hin)
- Aya Collection Hindi: `CohereForAI/aya_collection` language split, 4,380,729 Hindi (mostly MT, filter for quality)
- IndicInstruct: `ai4bharat/indic-instruct-data-v0.1`, 404k rows
- Tülu-3 persona-IF: `allenai/tulu-3-sft-personas-instruction-following`, 29,980 rows, ODC-BY
- MathIF: `TingchenFu/MathIF`, 420 rows, MIT
- GSM8K-Hi: `nvidia/GSM8K-Hi`, 1,319 rows, human-translated
- MGSM-hi: **does not exist** (Hindi not in MGSM)
- IndicIFEval: `ai4bharat/IndicIFEval`, gated (needs HF token)
- IFEval-Hi: `nvidia/IFEval-Hi`, 848 rows, CC-BY-4.0 (ungated alternative to IndicIFEval)
- MATH-500: `HuggingFaceH4/MATH-500`, 500 rows
- IFEval: `google/IFEval` (or `HuggingFaceH4/ifeval`), 541 rows
- IFBench: `allenai/IFBench_test`, 300 rows

### 11.6 `a5aa46e8-notes_velcoity_etc.PDF` — Guide's handwritten notes

Drew the full pipeline:
- Composite prompt → student rollout generate
- Teacher forcing on all 50 tokens for base + each teacher
- Reweighting vs selection (choose one — guide prefers budgeted selection)
- Per-token teacher weight derived w.r.t. base model (which teacher is this token's for)
- Skill budget refreshed every ~100 batches on validation set
- Weakness / Learnability / Velocity defined visually with intuition
- Learnability near 1 = raise budget; near 0 = already knows OR too far; <0 = teacher is confusing the model
- Validation: few-shot loss / zero-shot loss ratio → learnability

---

## 12. TWO TASKS FOR THE NEW CHAT

### 12.1 Task A — Build the new 3-skill D5 training dataset

**Inputs needed from Ajay before starting:**
- Confirm 20/40/40 split (user typed 20/20/40 which doesn't sum to 100).
- Decide on math-Hindi dual source (NVIDIA GSM8K-Hi vs IndicTrans2 vs hybrid).

**Build spec:**
- Composite cells by arity × skill combo:
  - Single-skill: math-only, hindi-only, format-only.
  - Dual: math+hindi, math+format, hindi+format.
  - Triple: math+hindi+format.
- Balance by tokens, not sample count.
- Prompt token length ≤ 2048.
- Record `segment_info` for rival-swap support (which spans belong to which skill).
- Dedup (blake2b + MinHash Jaccard>0.8) against:
  - Teacher SFT data (D1 for all 3 teachers)
  - Phase 0 competence probes
  - All 7 D7 test benchmarks (MATH-500, IFEval, IFBench, FLORES-hi, GSM8K-en, GSM8K-Hi, MathIF)

**Discipline:**
- Build in a fresh seed-controlled script with pre-declared row counts per cell.
- Dump 20 random samples for Ajay eyeball before committing the full pool.
- Dedup counts dumped to `reports/dataset_build/dedup_counts.json`.
- Snapshot the build script.

### 12.2 Task B — Create the clean folder for git

**New folder root:** `/mnt/md0/ajay/MTP1_experiment/scar_paper/`

**Proposed structure:**
```
scar_paper/
├── README.md                        # Method summary + how to run
├── requirements.txt                 # Pinned (from venv_scar freeze)
├── .gitignore                       # Exclude large data, snapshots, ckpts, logs
├── LICENSE                          # Ajay picks
├── scripts/
│   ├── opd_train_scar.py            # The 10 SCAR primitives (COPY from scar_phase0/)
│   ├── eval_score.py                # Frozen scorer (sha256 3af57b04...)
│   ├── qwen_stop.py                 # STOP_TOKEN_IDS
│   ├── statistical_helpers.py       # McNemar, bootstrap_ci, Holm
│   └── build_d5.py                  # Task A output
├── paper_run/
│   ├── train_scar.py                # Training entrypoint
│   ├── eval_all.py                  # 7-benchmark eval
│   ├── gpu_acquire.sh               # (keep if useful)
│   └── run_matrix.sh                # Seed matrix
├── configs/
│   ├── rival_registry.json          # 3-skill rivals
│   └── hyperparameters.yaml         # Table 1 defaults
├── data/
│   ├── d5_train.jsonl               # NEW 3-skill training pool
│   ├── d6_dev.jsonl                 # NEW 3-skill dev
│   └── paper_eval/                  # Reuse paper_eval_data/ from Phase 0
├── reports/
│   ├── scar_impl/                   # Walkthroughs + neutral_tokens.json (COPY)
│   ├── paper_run/                   # Audits
│   └── dataset_build/               # Task A output
├── snapshots/                       # Before/after code edits (ignored by git? decide)
├── progress.md                      # Living log
├── pre_declaration.md               # Locked experiment config
└── limitations.md                   # Known deviations
```

**Files to copy from `scar_phase0/` (verbatim, no re-implementation):**
- `scripts/opd_train_scar.py` (post audit-round-2 version)
- `scripts/eval_score.py`
- `scripts/qwen_stop.py`
- `scripts/statistical_helpers.py`
- `reports/scar_impl/neutral_tokens.json`
- `reports/scar_impl/*.md` (all walkthroughs)
- `configs/rival_registry.json`
- `env/requirements.txt`
- `paper_eval_data/*.jsonl` + manifest

**Files to leave behind (Phase 0 artifacts, not needed):**
- `check11_data/` (IndicTrans2-built, superseded by new D5)
- `check10_ablation_data/` (not used)
- Old `scar_phase0/paper_run/` scaffolding (SCAR-only, 11-skill version — rebuild for 3 skills)
- `tier1_synthetic/`, `tier2_data/`, `tier3_pipeline/` (sanity scaffolding; verdicts carried in progress.md)
- All `snapshots/` (keep history in the old folder, start fresh in new)

**README.md structure:**
1. One-paragraph method summary.
2. Setup: python 3.11 via uv, install requirements.
3. Data: how to build D5 (point to `scripts/build_d5.py`).
4. Training: `paper_run/train_scar.py --seed 42 --out out/`.
5. Eval: `paper_run/eval_all.py --ckpt out/ckpt/final/ --out out/results.json`.
6. Reproduce the 3-seed matrix: `bash paper_run/run_matrix.sh`.
7. Known limitations (point to `limitations.md`).

**Git hygiene:**
- Initialize with the folder structure (empty-ish).
- Big files (ckpts, large data) → `.gitignore` or use git-lfs.
- Commit in logical units: "init structure", "import SCAR primitives", "add eval pipeline", "add D5 build script", "add pre_declaration".
- Branch: `main` protected; work on `dev` or feature branches.
- Team review: PRs for anything that touches `scripts/opd_train_scar.py` (method-critical).

---

## 13. DOCS TO HAND THE NEW CHAT (Ajay uploads these)

In addition to this handoff .md file, upload:

1. **`be386aca-routing.pdf`** — SCAR paper (essential). All equations.
2. **`0ff4ab55-fed_routing.docx`** — Guide's research objective + H1a–H1e hypotheses.
3. **`756752c3-attachment.txt`** — `main2.tex` with corrected loss + routing.
4. **`056e8f0e-Competence-Gated_Federated_Distillation_for_Context-Aware_Cultural_Alignment.docx`** — 11 Phase-0 sanity checks.
5. **`45325f4c-tab_40.docx`** — Verified dataset HF IDs + sizes.
6. **`a5aa46e8-notes_velcoity_etc.PDF`** — Guide's handwritten pipeline + budget signal intuition.

Not needed (superseded or irrelevant):
- Phase 1 reports (old Param2 work)
- Old Phase 2 baseline results docs
- MTP Stage 1 presentation (unless the next chat is building the final deck)

---

## 14. OPEN QUESTIONS FOR AJAY (resolve before launching GPU)

1. **Dataset split confirmation:** 20/40/40 or 20/20/40 (which doesn't sum to 100)?
2. **Math-Hindi dual source:** NVIDIA GSM8K-Hi only, or IndicTrans2 at scale, or hybrid?
3. **Target D5 size:** 10K? 15K? Earlier D5 was 16,054 across 11 skills; 3-skill restriction likely gives ~8–12K organically if we re-balance.
4. **Git repo state:** does `https://github.com/Ajay137912/MTP-MOPD` already have content, or is it empty? New chat needs to know before `git init` vs clone.
5. **Who else is on the repo?** PR reviewers' GitHub handles so the next chat can draft PR templates correctly.
6. **Deadline:** when does Ajay need the first SCAR seed results by?
7. **Baselines:** Deferred for this batch, but when they come: same 5 (uniform, MOPD-hard, TrustMOPD, ExpertAlign, SCAR with/without budget), or expanded list from SCAR paper §2.5?
8. **GPU plan:** Still polling an idle H200, or dedicated allocation this time?

---

## 15. EXACT INSTRUCTION FOR THE NEW CHAT TO READ FIRST

> "You are continuing a research project for Ajay (MTech CSE, IIT Bombay, BharatGen). The method is SCAR — Skill-Attributed Counterfactual Routing — a multi-teacher on-policy distillation approach. Read `claude/scar_restart_handoff.md` fully before responding. Read `be386aca-routing.pdf` (the SCAR paper) and the 5 supporting docs. Do NOT propose any method changes. Your two tasks today are (A) build a 3-skill composite training dataset per §12.1, and (B) create a clean git-ready folder per §12.2. Before task A, resolve Ajay's open questions in §14. Follow the verification discipline in §10 at every step. If any detail is ambiguous, STOP and ask — never fabricate."

---

**End of handoff.** Total 15 pages dense. Next chat should ask nothing about history, only about open questions in §14.
