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


class Gate(Protocol):
    def __call__(self, gate_up: Tensor) -> Tensor: ...


def gated_silu(gate_up: Tensor) -> Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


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


class Qwen2Model:
    def __init__(
        self,
        geometry: ModelGeometry,
        state: Mapping[str, Tensor],
        max_context: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if max_context > geometry.max_positions:
            raise ModelLoadError("max_context exceeds the positions supported by the checkpoint")
        shapes = expected_shapes(geometry)
        missing = sorted(shapes.keys() - state.keys())
        unexpected = sorted(state.keys() - shapes.keys())
        if missing or unexpected:
            raise ModelLoadError(f"state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        wrong = [name for name, shape in shapes.items() if tuple(state[name].shape) != shape]
        if wrong:
            raise ModelLoadError(f"unexpected tensor shapes: {wrong[:5]}")

        def place(name: str) -> Tensor:
            return state[name].to(device=device, dtype=dtype).contiguous()

        self.geometry = geometry
        self.dtype = dtype
        self.device = device
        self.embedding = place(EMBEDDING)
        self.final_norm = place(FINAL_NORM)
        self.lm_head = self.embedding if geometry.tie_word_embeddings else place(LM_HEAD)
        self.layers = tuple(self._build_layer(index, place) for index in range(geometry.num_layers))
        self._cos, self._sin = self._rotary_table(max_context)

    def hidden_states(
        self, input_ids: Tensor, positions: Tensor, attend: Attend, gate: Gate = gated_silu
    ) -> Tensor:
        geometry = self.geometry
        heads, kv_heads, dim = geometry.num_heads, geometry.num_kv_heads, geometry.head_dim
        count = input_ids.shape[0]
        cos, sin = self._cos[positions], self._sin[positions]
        hidden = F.embedding(input_ids, self.embedding)
        for index, layer in enumerate(self.layers):
            normed = self._norm(hidden, layer.input_norm)
            projected = F.linear(normed, layer.qkv_weight, layer.qkv_bias).view(count, -1, dim)
            rotated = rotate(projected[:, : heads + kv_heads], cos, sin)
            attended = attend(
                index, rotated[:, :heads].contiguous(), rotated[:, heads:], projected[:, heads + kv_heads :]
            )
            hidden = hidden + F.linear(attended.reshape(count, heads * dim), layer.output_weight)
            gate_up = F.linear(self._norm(hidden, layer.attention_norm), layer.gate_up_weight)
            hidden = hidden + F.linear(gate(gate_up), layer.down_weight)
        return self._norm(hidden, self.final_norm)

    def logits(self, hidden: Tensor) -> Tensor:
        return F.linear(hidden, self.lm_head)

    def _build_layer(self, index: int, place: Callable[[str], Tensor]) -> DecoderLayer:
        def load(*fields: str) -> Tensor:
            return torch.cat([place(f"model.layers.{index}.{_LAYER_FIELDS[field]}") for field in fields])

        return DecoderLayer(
            input_norm=load("input_norm"),
            qkv_weight=load("query_weight", "key_weight", "value_weight"),
            qkv_bias=load("query_bias", "key_bias", "value_bias"),
            output_weight=load("output_weight"),
            attention_norm=load("attention_norm"),
            gate_up_weight=load("gate_weight", "up_weight"),
            down_weight=load("down_weight"),
        )

    def _norm(self, hidden: Tensor, weight: Tensor) -> Tensor:
        return F.rms_norm(hidden, weight.shape, weight, self.geometry.rms_norm_eps)

    def _rotary_table(self, max_context: int) -> tuple[Tensor, Tensor]:
        dim = self.geometry.head_dim
        exponents = torch.arange(0, dim, 2, dtype=torch.float32, device=self.device) / dim
        frequencies = 1.0 / (self.geometry.rope_theta**exponents)
        angles = torch.outer(torch.arange(max_context, dtype=torch.float32, device=self.device), frequencies)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)


def rotate(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    first, second = tensor.chunk(2, dim=-1)
    return torch.addcmul(tensor * cos, torch.cat((-second, first), dim=-1), sin)
