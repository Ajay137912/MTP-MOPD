"""Single source of truth for Qwen2.5 stop/pad tokens.

Why this module exists: the tokenizer's `eos_token` is `<|endoftext|>` (151643),
but the ChatML template every phase renders with terminates an assistant turn
with `<|im_end|>` (151645). Generation therefore never stopped at the turn
boundary - 994 of 1000 Phase 1 Length probes ran to the decode cap and 231
leaked a fresh `user` turn into the response, which failed structural
constraints that the model had in fact already satisfied.

Both ids are treated as stops. `<|endoftext|>` stays in the list because the
base model emits it, and the four SFT teachers were trained on targets ending
in `<|im_end|>`.

Use STOP_TOKEN_IDS for vLLM SamplingParams(stop_token_ids=...) and for
HuggingFace generate(eos_token_id=...); both accept a list.
"""

from __future__ import annotations

IM_END = 151645        # <|im_end|>   - ends an assistant turn in ChatML
END_OF_TEXT = 151643   # <|endoftext|> - the tokenizer's nominal eos_token
IM_START = 151644      # <|im_start|> - turn opener; only used for assertions

STOP_TOKEN_IDS = [IM_END, END_OF_TEXT]
PAD_TOKEN_ID = END_OF_TEXT


def verify(tokenizer) -> None:
    """Fail loudly if a tokenizer does not match the hardcoded ids."""
    expected = {"<|im_end|>": IM_END, "<|endoftext|>": END_OF_TEXT,
                "<|im_start|>": IM_START}
    for tok, want in expected.items():
        got = tokenizer.convert_tokens_to_ids(tok)
        if got != want:
            raise RuntimeError(
                f"token id mismatch for {tok}: tokenizer says {got}, "
                f"qwen_stop.py hardcodes {want}. Do not generate until this "
                f"is reconciled - a wrong stop id silently disables stopping."
            )


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    verify(tok)
    print(f"STOP_TOKEN_IDS = {STOP_TOKEN_IDS}  PAD_TOKEN_ID = {PAD_TOKEN_ID}")
    print("tokenizer ids verified against Qwen/Qwen2.5-7B")
