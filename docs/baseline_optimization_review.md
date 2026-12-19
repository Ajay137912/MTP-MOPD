# Mid-run optimization review

Reviewed: 2026-11-09T18:22+05:30. Running jobs remain unchanged. No additional GPU benchmark or experiment launched.

## Findings

- vLLM rollout generation has the largest potential benefit because generation is the dominant measured stage. No speedup factor is established; measure equivalent prompts, generation parameters, and synchronization frequency before claiming an improvement.
- Teacher/student scoring is currently serial per example. Batching can reduce this cost, but scoring/update is much shorter than generation and stages overlap. Preserve the mean loss per example and 16-example optimizer accumulation, padding masks, EMA update order, and gradient clipping/watchdog behavior.
- Transformers generation returns processed sampling scores here; the current code normalizes those scores into behavior log probabilities. vLLM 0.14.1 defaults to raw_logprobs. An adapter must explicitly match processed_logprobs, temperature=0.8, top_p=0.95, effective top_k, stop strings/tokens, artificial end-token treatment, truncation and lag/staleness rules. Installed model generation config does not override top_k; effective Transformers defaults must be inspected rather than copying vLLM defaults.
- Current async resume restores model, optimizer, scheduler, prompt count and global step, but reinitializes reward-normalization EMA, gradient-accumulation counter, watchdog/skip window and auto-LR state. RNG states are saved but not restored by the async path. Pending gradients and in-flight rollout queue are not checkpointed. Existing checkpoints therefore cannot guarantee identical continuation.
- Merely editing files does not patch code already loaded by a running Python process. There is no existing cooperative migration hook that can export all live auxiliary state. Do not claim that a fresh checkpoint from the existing process will automatically fix this omission.
- vLLM integration needs trainer-to-rollout weight synchronization. Installed v0.14.1 exposes collective_rpc/apply_model and Qwen2 load_weights, but current documentation's newer weight-transfer APIs must not be assumed available. Keep the installed training environment unchanged.
- Replacing the HF replica with a vLLM engine requires a planned process restart and explicit GPU/KV-cache budget. Starting another inference engine alongside existing allocations is not a safe shortcut. Recent teacher GPU headroom is only ~6–7 GiB.
- Current lifecycle guards deliberately prohibit a second full launch, implicit resume and resuming from smoke; the full verifier rejects any resumed run. A migration requires an explicit audited resume mode plus preserved training/evaluation/reporting orchestration, not simply rerunning the old launch script.

## Safe decision boundary

Preserving the current experiment protocol means finishing these runs unchanged. A mid-run backend change can preserve learned weights/optimizer/progress, but cannot promise identical sampling/continuation from the existing checkpoints and must be documented as a protocol change.

Before any production cutover: implement an isolated adapter; verify fixed-token log probabilities, batched loss/gradient parity, updated-weight visibility and stopping rules; measure actual end-to-end speed and GPU memory; implement complete state handling for future checkpoints; plan a checkpoint-boundary restart and an explicit migration record. Preserve original checkpoints and rollback paths within the local disk budget. Do not interrupt or restart running baselines during this review.

## Primary references

- https://docs.vllm.ai/en/v0.14.1/api/vllm/config/model/ (raw versus processed log probabilities)
- https://docs.vllm.ai/en/latest/training/weight_transfer/ (conceptual need for trainer/inference weight synchronization; newer API is not assumed installed)
