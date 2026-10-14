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


def test_missing_geometry_field_is_reported():
    with pytest.raises(ModelLoadError, match="num_key_value_heads"):
        ModelGeometry.from_hf({k: v for k, v in QWEN.items() if k != "num_key_value_heads"})


def test_budget_must_leave_room_for_prefill():
    with pytest.raises(ValidationError):
        EngineConfig(max_active=32, step_token_budget=32)
    assert EngineConfig(max_active=32, step_token_budget=33).step_query_cap == 33


def test_full_prefill_has_a_separate_query_cap():
    assert EngineConfig(policy=BatchPolicy.FULL_PREFILL).step_query_cap == 2048


def test_public_bind_requires_keys():
    with pytest.raises(ValidationError):
        ServerConfig(host="0.0.0.0")
    assert ServerConfig(host="0.0.0.0", api_keys=(ApiKey(name="a", key_env="A"),)).host == "0.0.0.0"


def test_manifest_detects_tampering(tmp_path):
    payload = b"weights"
    (tmp_path / "model.safetensors").write_bytes(payload)
    fields = {"repo": "r", "revision": "0" * 40, "license": "x"}
    good = ModelManifest(**fields, files={"model.safetensors": hashlib.sha256(payload).hexdigest()})
    good.verify(tmp_path)
    with pytest.raises(ModelLoadError, match="checksum"):
        ModelManifest(**fields, files={"model.safetensors": "0" * 64}).verify(tmp_path)
    with pytest.raises(ModelLoadError, match="missing"):
        ModelManifest(**fields, files={"other": "0" * 64}).verify(tmp_path)


def test_service_config_overrides_and_relative_paths(tmp_path):
    path = tmp_path / "service.yaml"
    path.write_text(json.dumps({"model": {"path": "weights", "manifest": "m.json", "name": "n"}}))
    config = ServiceConfig.load(path, {"engine.max_active": 2, "server.port": 9000})
    assert config.engine.max_active == 2
    assert config.server.port == 9000
    assert config.model.path == (tmp_path / "weights").resolve()
    with pytest.raises(ValidationError):
        ServiceConfig.load(path, {"engine.unknown": 1})
