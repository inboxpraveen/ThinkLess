"""Exercise the local backend with a tiny Qwen3 checkpoint created offline."""

from __future__ import annotations

import pytest

from thinkless.llm import TransformersLLM


@pytest.mark.local
def test_qwen3_loads_and_generates_on_cpu(tmp_path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    vocab = {"[UNK]": 0, "[EOS]": 1, "hello": 2}
    encoder = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=encoder,
        unk_token="[UNK]",
        eos_token="[EOS]",
        model_input_names=["input_ids", "attention_mask"],
        chat_template="{{ messages[-1]['content'] }}",
    )
    tokenizer.save_pretrained(tmp_path)
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        eos_token_id=1,
        pad_token_id=1,
    )
    Qwen3ForCausalLM(config).save_pretrained(tmp_path)

    llm = TransformersLLM(str(tmp_path), device="cpu")
    try:
        response = llm.complete([{"role": "user", "content": "hello"}], max_tokens=1)
        assert response.usage.input_tokens == response.usage.output_tokens == 1
    finally:
        llm.close()
