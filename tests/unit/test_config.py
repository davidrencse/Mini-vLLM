from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from minivllm.config import (
    ApiKey,
    BatchPolicy,
    EngineConfig,
    ModelGeometry,
    ModelManifest,
    ServerConfig,
    ServiceConfig,
)
from minivllm.errors import ModelLoadError

QWEN = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}


def test_pinned_geometry_matches_the_design_budget():
    geometry = ModelGeometry.from_hf(QWEN)
    assert geometry.head_dim == 64
    assert geometry.kv_bytes_per_token(2) == 12288
    block = geometry.kv_bytes_per_token(2) * 16
    assert divmod(2 << 30, block) == (10922, 131072)


@pytest.mark.parametrize(
    "change",
    [
        {"architectures": ["LlamaForCausalLM"]},
        {"use_sliding_window": True},
        {"rope_scaling": {"type": "linear", "factor": 2}},
        {"hidden_act": "gelu"},
        {"quantization_config": {"bits": 4}},
    ],
)
def test_unsupported_checkpoints_are_rejected(change):
    with pytest.raises(ModelLoadError):
        ModelGeometry.from_hf({**QWEN, **change})
