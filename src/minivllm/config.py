from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from minivllm.errors import ModelLoadError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BatchPolicy(StrEnum):
    CHUNKED = "chunked"
    FULL_PREFILL = "full_prefill"
    FIXED = "fixed"


class BackendName(StrEnum):
    REFERENCE = "reference"
    PAGED = "paged"


def blocks_for(tokens: int, block_size: int) -> int:
    return -(-tokens // block_size)


class ModelGeometry(_Strict):
    vocab_size: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    intermediate_size: int = Field(gt=0)
    num_layers: int = Field(gt=0)
    num_heads: int = Field(gt=0)
    num_kv_heads: int = Field(gt=0)
    max_positions: int = Field(gt=0)
    rms_norm_eps: float = Field(gt=0)
    rope_theta: float = Field(gt=0)
    tie_word_embeddings: bool

    @model_validator(mode="after")
    def _divisible(self) -> Self:
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim % 2:
            raise ValueError("rotary embeddings require an even head dimension")
        return self

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def kv_group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    def kv_bytes_per_token(self, element_size: int) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * element_size

    @classmethod
    def from_hf(cls, raw: dict[str, Any]) -> Self:
        if raw.get("architectures") != ["Qwen2ForCausalLM"] or raw.get("model_type") != "qwen2":
            raise ModelLoadError("only Qwen2ForCausalLM checkpoints are supported")
        if raw.get("use_sliding_window"):
            raise ModelLoadError("sliding window attention is not supported")
        if raw.get("rope_scaling"):
            raise ModelLoadError("scaled rotary embeddings are not supported")
        if raw.get("hidden_act") != "silu":
            raise ModelLoadError("only the silu activation is supported")
        if raw.get("quantization_config"):
            raise ModelLoadError("quantized checkpoints are not supported")
        try:
            return cls(
                vocab_size=raw["vocab_size"],
                hidden_size=raw["hidden_size"],
                intermediate_size=raw["intermediate_size"],
                num_layers=raw["num_hidden_layers"],
                num_heads=raw["num_attention_heads"],
                num_kv_heads=raw["num_key_value_heads"],
                max_positions=raw["max_position_embeddings"],
                rms_norm_eps=raw["rms_norm_eps"],
                rope_theta=raw["rope_theta"],
                tie_word_embeddings=raw["tie_word_embeddings"],
            )
        except KeyError as exc:
            raise ModelLoadError(f"checkpoint config is missing {exc.args[0]}") from exc
