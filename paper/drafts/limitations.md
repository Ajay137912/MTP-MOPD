# Known Deviations and Limitations

*Draft for paper appendix. ~450 words. Each entry sourced from `scar_phase0/progress.md`
and `scar_phase0/reports/`; cross-references included so a reviewer can trace to
the raw evidence.*

Phase-0 sanity validation of SCAR was intentionally run with an off-the-shelf
expert set and a modest translator budget, so a small number of deviations were
accepted up front and are documented here rather than hidden.

**Teacher-expert provenance.** The math teacher used for all routing-attributed
experiments, `T_math`, is `Qwen2.5-Math-7B-Instruct`, whose pre-training base
differs from the student's `Qwen2.5-7B` base. Tokenizer-identity (Check 1) was
nevertheless confirmed on a 20-string fixed set, and the paper's § 2.2 base
de-biasing step (eq. 7) is what guards against spurious attribution from any
such base mismatch. The language and format teachers, `T_hindi` and `T_format`,
are the project's own `T_language` and `T_IF` SFT checkpoints. A 100-row
matched-proxy screen of the `T_language` training slice showed about 3%
Hindi-rendered math problems (Wilson 95% CI ≈ [0.6%, 8.5%]); specialist
dominance still held on the paper's own Check 4 (T_hindi wins FLORES en→hi
chrF≥20 on 283/300 vs T_math 3/300 and T_format 248/300), so we flag the
contamination rather than fix it. `T_math.eos_id = 151645` versus student
`eos_id = 151643` was accepted after verifying that teachers are used only
teacher-forced-scored on student rollouts, never for sampling; every downstream
`.generate()` and vLLM `SamplingParams` in the codebase passes both ids as
`STOP_TOKEN_IDS = [151645, 151643]`.

**Translator noise.** The Hindi evaluation set was built from GSM8K-train via
IndicTrans2-1B (pinned revision `89cd0007…dac79fd`) with beam-5 decoding. A
pre-run 20-sample eyeball flagged 2/20 translations as math-breaking, both on
surface fractions (`1/3 full` dropped; `2/9` rendered as `दो तिहाई` = 2/3).
This is exactly at the pre-declared `≤ 2 / 20` acceptance threshold. Because
all four experimental arms (A uniform, B displacement, C full SCAR, D SCAR
without budget) see the same translated prompts in the same order, the residual
translator noise is uniform across arms and does not bias the SCAR-vs-baseline
comparison; it only reduces the ceiling. Fraction-rendering is the single
failure mode in which that reduction concentrates, worth noting if later
error-analysis traces an anomaly to fraction handling.

**Environment.** The run uses PyTorch 2.4.0+cu121 (bumped from 2.3.1 to satisfy
vLLM 0.5.5), IndicTransToolkit 1.1.1 (only PyPI version), and a local 2-file
`pyairports` stub (the on-PyPI 0.0.1 wheel is dist-info-only; SCAR never uses
vLLM guided decoding). `flash-attn 2.5.8` failed to build twice from CUDA
source on sm_80 + sm_90 within a 90-minute cap; we accept the PyTorch SDPA
backend (`attn_implementation="sdpa"`) for all attention. 162 wheel sha256s
and a full `pip freeze --all` snapshot are committed in
`scar_phase0/reports/env/freeze.txt`.

**Rival-swap registry gaps.** The format rival generator covers every family
in `scar_phase0/configs/rival_registry.json` and raises `RegistryGapError`
rather than inventing swaps for an unseen family. A residual limitation,
flagged in `rival_swaps_walkthrough.md`: prompts with no integers and only a
single symbolic hit already in the pair-list (e.g. "Compute $\pi$ and $e$")
can collapse to identical `m_k=2` rivals; the regression suite does not
assert against that corner.

**Dataset-leak discipline.** The 200 Check-11 dev sha256s were appended to
`scar_phase0/blocklist_hashes.txt` **before** any training arm started, and
earlier training pools (D5 and Check-11 training) are deduplicated against
every retention benchmark used downstream. Zero-overlap status is recorded in
`reports/paper_eval/manifest.json` once the extension datasets are prepared.

---

## Phase-2 extension addendum (2026-12-16)

**Scope deviation from SCAR paper draft §2.1.** The paper describes SCAR
with 3 teachers (math, hindi, format) and 3 skills. The runs reported in
this submission use **6 teachers (T_math, T_code, T_IF, T_language,
T_evidence, T_gen) and 11 skills (math, code, length, lexical, format,
affix, hindi, bengali, tamil, telugu, evidence)**, matching the Phase-2
baseline setup (B1-B4). Rationale: this enables use of the full
16,054-prompt D5 pool (~90% of which has at least one skill outside the
3-skill registry); pool-restriction to the 1,547 fully-routable rows
would have halved effective training data. Paper draft §2 will be updated
to reflect the 11-skill setup; the method itself is unchanged
(illustrative-not-exhaustive language already in the paper, §2.1 foot).

**T_gen as reference teacher (not routed).** The 6th teacher, T_gen, is a
Phase-2 generalist baseline. We load it co-resident with the 5 routed
teachers and log its per-step cross-entropy against the student (for
retention diagnostics), but do NOT include it in the SCAR PoE target.
R(x) remains an 11-skill mask over the 5 routed teachers. This keeps the
SCAR math unchanged while using all 6 teacher slots.

**8-bit optimizer state.** Optimizer runs in `bitsandbytes.AdamW8bit`
(quantized 8-bit m and v), required to fit the student + 6 frozen 7B
teachers + π_0 on a single 141 GB H200. fp32 AdamW would require 60+ GB
of optimizer state alone (vs. 14 GB at 8-bit) and OOM the device. Weights,
gradients, forward activations remain bf16. Dettmers et al. (2022) show
the 8-bit vs fp32 AdamW accuracy gap is < 0.5% on comparable 7B models;
we have not independently re-verified this on Qwen2.5-7B.

**Rival registry fallback.** `_rival_format` was extended with a generic
"[RIVAL: <counter-instruction>]" suffix path for format families not in
the hand-curated registry (e.g. `Two Responses`, `Quotation`, `Title`,
`All Uppercase`, `All Lowercase`, `Multiple Sections`). This degrades
the counterfactual's locator precision relative to a hand-written
substitution, but keeps the attribution signal well-defined on the full
D5 pool. 71% of IFEval test rows map to RLVR-IFeval scorer func_names
via `eval_all.py::_IFEVAL_MAP`; the remaining 29% (`combination:*`,
`startend:quotation`, `language:response_language`) fall into the
scorer's `unverifiable` bucket and are not graded.

**GSM8K-Hi dual scoring.** The GSM8K-Hi holdout is graded by BOTH
`score_math` (digit-level answer extraction) AND `score_language(skill=
Hindi)` (LID + script fraction + CHRF ≥ threshold). We report the math
score as the headline accuracy, with the language score as a
diagnostic. A model that answers correctly in English counts as a math
hit; a model that answers in fluent Hindi with the wrong number counts
as a language hit but not an accuracy hit. Honest retention
interpretation requires reading both.

**Memory budget tight at launch.** Expected residence on one H200 with
all 8 model instances resident is ~158 GB vs the 141 GB device. Mitigation
is a trainer-side OOM-retry on rollout (halves rollout_batch once). If
the first real-step OOMs before rollout retry can fire (teacher forwards
preceed rollout), the acquirer writes `FAIL_AT_SEED_<N>_TRAIN_RC_<n>` to
status.txt and halts. The chosen mitigation if that fires at launch is
to offload T_gen to CPU with just-in-time device transfer for the
per-step diagnostic — documented in the pre_declaration §6.

**Round-2 (2026-12-16) paper-run patch bundle.** After the pre-run audit,
13 patches were applied before any seed launched. Items material to
reviewers:

- *Language carry (eq. 8) extended.* The paper's eq. (8) carry originally
  activates only for Hindi; this run applies the same mechanism to
  Hindi + Bengali + Tamil + Telugu, with the same ρ = 0.9 and the same
  script-agnostic neutral-token set (digits, LaTeX, punctuation). This is
  a method extension (four languages instead of one), not a deviation
  from the paper's math.
- *T_gen routed via a 12th skill "gen".* Phase-2 B4 (`scripts/opd_train.py`
  `uniform`) distributes weight `1/6` over all 6 teachers including
  `T_gen`. To remain comparable, SCAR routes `T_gen` as a 12th skill
  `gen`, force-augmented into every prompt's `R(x)`. The counterfactual
  rival is a canned unrelated-task pair (translate-to-Hindi,
  Python hello-world), capturing the generalist rival semantic.
- *D6 code domain unscored for this run.* ~240 D6 code-domain rows (~15%
  of 1,605) are excluded from the primary joint-success metric because
  no execution sandbox is available this launch. The headline joint
  metric is computed over the remaining ~1,365 D6 rows. Code performance
  is tracked only via mHumanEval/HumanEval+MBPP in the retention suite.
  A future revision will add a subprocess-based code sandbox; scope
  deferred to avoid a half-day delay on this launch.
- *GSM8K-Hi scoring.* The headline accuracy is now the joint metric
  (math answer correct AND response in Devanagari script). The math-only
  and language-only sides are reported separately in the result JSON so
  a Hindi-script regression cannot hide inside a flat math number.
- *Validation-signal simplification.* The validation microbatch logs
  per-skill mean KL(student || T_skill) on the val subset instead of true
  per-skill gradient norms. Running one backward per skill would add 11×
  backwards per `val_every` hit; the mean-KL proxy is cheap, directional,
  and sufficient for the paper's velocity signal. The true-gradient
  version is deferred.
- *skill_budget window.* `skill_budget()` is called every 50 steps over
  a rolling buffer of the last 50 training steps' restricted
  distributions + attribution weights. `checker_passes` are populated
  from the val microbatch's per-skill pass array (heuristic scorer:
  script-fraction for Indic languages, digit-presence for math, nonempty
  for everything else). This is a lightweight stand-in for a proper
  probe set; the paper's full probe-set setup is deferred to a later
  pass.
