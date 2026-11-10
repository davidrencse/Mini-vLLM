from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from transformers import Qwen2Config, Qwen2ForCausalLM

from minivllm.config import ModelGeometry


def dense_attention(query: Tensor, keys: Tensor, values: Tensor, start: int) -> Tensor:
    count, heads, dim = query.shape
    group = heads // keys.shape[1]
    output = torch.empty_like(query)
    for i in range(count):
        visible = start + i + 1
        for head in range(heads):
            scores = keys[:visible, head // group] @ query[i, head] / math.sqrt(dim)
            output[i, head] = scores.softmax(0) @ values[:visible, head // group]
    return output


def hf_model(geometry: ModelGeometry, state: dict[str, Tensor]) -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=geometry.vocab_size,
        hidden_size=geometry.hidden_size,
        intermediate_size=geometry.intermediate_size,
        num_hidden_layers=geometry.num_layers,
        num_attention_heads=geometry.num_heads,
        num_key_value_heads=geometry.num_kv_heads,
        max_position_embeddings=geometry.max_positions,
        rms_norm_eps=geometry.rms_norm_eps,
        rope_parameters={"rope_type": "default", "rope_theta": geometry.rope_theta},
        tie_word_embeddings=geometry.tie_word_embeddings,
        attn_implementation="eager",
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    model = Qwen2ForCausalLM(config).eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = {"lm_head.weight"} if geometry.tie_word_embeddings else set()
    assert set(missing) <= allowed
    assert not unexpected
    model.tie_weights()
    return model


@torch.inference_mode()
def hf_logits(model: Qwen2ForCausalLM, token_ids: Sequence[int]) -> Tensor:
    ids = torch.tensor([list(token_ids)], device=model.device)
    return model(input_ids=ids, use_cache=False).logits[0]


@torch.inference_mode()
def hf_greedy(model: Qwen2ForCausalLM, prompt: Sequence[int], count: int, eos: Sequence[int] = ()) -> list[int]:
    tokens = list(prompt)
    past = None
    pending = tokens
    generated: list[int] = []
    while len(generated) < count:
        ids = torch.tensor([pending], device=model.device)
        result = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = result.past_key_values
        token = int(result.logits[0, -1].argmax())
        generated.append(token)
        if token in eos:
            break
        pending = [token]
    return generated
