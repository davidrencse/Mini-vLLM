from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from minivllm.config import ModelGeometry
from minivllm.errors import ModelLoadError

EMBEDDING = "model.embed_tokens.weight"
FINAL_NORM = "model.norm.weight"
LM_HEAD = "lm_head.weight"

_LAYER_FIELDS = {
    "input_norm": "input_layernorm.weight",
    "query_weight": "self_attn.q_proj.weight",
    "query_bias": "self_attn.q_proj.bias",
    "key_weight": "self_attn.k_proj.weight",
    "key_bias": "self_attn.k_proj.bias",
    "value_weight": "self_attn.v_proj.weight",
    "value_bias": "self_attn.v_proj.bias",
    "output_weight": "self_attn.o_proj.weight",
    "attention_norm": "post_attention_layernorm.weight",
    "gate_weight": "mlp.gate_proj.weight",
    "up_weight": "mlp.up_proj.weight",
    "down_weight": "mlp.down_proj.weight",
}


class Attend(Protocol):
    def __call__(self, layer: int, query: Tensor, key: Tensor, value: Tensor) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class DecoderLayer:
    input_norm: Tensor
    qkv_weight: Tensor
    qkv_bias: Tensor
    output_weight: Tensor
    attention_norm: Tensor
    gate_up_weight: Tensor
    down_weight: Tensor


def expected_shapes(geometry: ModelGeometry) -> dict[str, tuple[int, ...]]:
    hidden, inner = geometry.hidden_size, geometry.intermediate_size
    kv = geometry.num_kv_heads * geometry.head_dim
    layer_shapes: dict[str, tuple[int, ...]] = {
        "input_norm": (hidden,),
        "query_weight": (hidden, hidden),
        "query_bias": (hidden,),
        "key_weight": (kv, hidden),
        "key_bias": (kv,),
        "value_weight": (kv, hidden),
        "value_bias": (kv,),
        "output_weight": (hidden, hidden),
        "attention_norm": (hidden,),
        "gate_weight": (inner, hidden),
        "up_weight": (inner, hidden),
        "down_weight": (hidden, inner),
    }
    shapes: dict[str, tuple[int, ...]] = {
        EMBEDDING: (geometry.vocab_size, hidden),
        FINAL_NORM: (hidden,),
    }
    if not geometry.tie_word_embeddings:
        shapes[LM_HEAD] = (geometry.vocab_size, hidden)
    for index in range(geometry.num_layers):
        for field, suffix in _LAYER_FIELDS.items():
            shapes[f"model.layers.{index}.{suffix}"] = layer_shapes[field]
    return shapes


def random_state(geometry: ModelGeometry, seed: int, std: float = 0.05) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in expected_shapes(geometry).items():
        if "norm" in name:
            state[name] = torch.ones(shape)
        else:
            state[name] = torch.randn(shape, generator=generator) * std
    return state


def load_state(path: Path, device: torch.device) -> dict[str, Tensor]:
    try:
        with safe_open(path, framework="pt", device=str(device)) as archive:
            return {name: archive.get_tensor(name) for name in list(archive.keys())}
    except OSError as exc:
        raise ModelLoadError(f"cannot read {path.name}: {exc}") from exc
