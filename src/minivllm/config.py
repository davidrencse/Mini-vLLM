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


class ModelManifest(_Strict):
    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: str
    files: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def verify(self, directory: Path) -> None:
        for name, expected in self.files.items():
            target = directory / name
            if not target.is_file():
                raise ModelLoadError(f"missing model file {name}")
            with target.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ModelLoadError(f"checksum mismatch for {name}: expected {expected}, found {actual}")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class ModelSection(_Strict):
    path: Path
    manifest: Path
    name: str = Field(min_length=1)
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    device: str = "cuda:0"


class EngineConfig(_Strict):
    max_context: int = Field(default=2048, ge=2)
    max_output: int = Field(default=256, ge=1)
    block_size: int = Field(default=16, ge=1)
    step_token_budget: int = Field(default=256, ge=2)
    max_active: int = Field(default=32, ge=1)
    max_prefill_chunk: int = Field(default=128, ge=1)
    policy: BatchPolicy = BatchPolicy.CHUNKED
    backend: BackendName = BackendName.PAGED
    num_blocks: int | None = Field(default=None, ge=1)
    memory_margin_bytes: int = Field(default=512 << 20, ge=0)
    decode_graphs: bool = True
    prefix_cache: bool = False
    prefix_cache_max_nodes: int = Field(default=65536, ge=1)
    max_waiting: int = Field(default=256, ge=1)
    max_waiting_tokens: int = Field(default=262144, ge=1)
    max_output_events: int = Field(default=256, ge=1)
    commands_per_step: int = Field(default=64, ge=1)
    max_tombstones: int = Field(default=4096, ge=1)
    trace_steps: int = Field(default=0, ge=0)
    step_timeout_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.step_token_budget < self.max_active + 1:
            raise ValueError("step_token_budget must exceed max_active so prefill always progresses")
        if self.max_output >= self.max_context:
            raise ValueError("max_output must be smaller than max_context")
        return self

    @property
    def step_query_cap(self) -> int:
        if self.policy is BatchPolicy.FULL_PREFILL:
            return max(self.step_token_budget, self.max_context)
        return self.step_token_budget

    @property
    def row_query_cap(self) -> int:
        return self.max_context if self.policy is BatchPolicy.FULL_PREFILL else self.max_prefill_chunk

    @property
    def max_blocks_per_request(self) -> int:
        return blocks_for(self.max_context, self.block_size)


class ApiKey(_Strict):
    name: str = Field(min_length=1)
    key_env: str = Field(min_length=1)
    max_concurrent: int = Field(default=64, ge=1)


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_keys: tuple[ApiKey, ...] = ()
    max_body_bytes: int = Field(default=1 << 20, ge=1024)
    max_connections: int = Field(default=320, ge=1)
    body_timeout_s: float = Field(default=10.0, gt=0)
    default_timeout_s: float = Field(default=60.0, gt=0)
    max_timeout_s: float = Field(default=300.0, gt=0)
    tokenizer_workers: int = Field(default=2, ge=1)
    tokenizer_queue: int = Field(default=64, ge=1)
    tokenizer_timeout_s: float = Field(default=5.0, gt=0)
    send_timeout_s: float = Field(default=10.0, gt=0)
    drain_timeout_s: float = Field(default=20.0, ge=0)
    trace_path: Path | None = None

    @model_validator(mode="after")
    def _guarded(self) -> Self:
        if self.default_timeout_s > self.max_timeout_s:
            raise ValueError("default_timeout_s must not exceed max_timeout_s")
        if self.host not in {"127.0.0.1", "::1", "localhost"} and not self.api_keys:
            raise ValueError("binding a non-loopback host requires api_keys")
        if len({key.name for key in self.api_keys}) != len(self.api_keys):
            raise ValueError("api key names must be unique")
        return self


class SupervisorConfig(_Strict):
    startup_timeout_s: float = Field(default=300.0, gt=0)
    poll_interval_s: float = Field(default=2.0, gt=0)
    probe_timeout_s: float = Field(default=2.0, gt=0)
    failure_threshold: int = Field(default=3, ge=1)
    stop_timeout_s: float = Field(default=30.0, gt=0)
    max_restarts: int = Field(default=5, ge=0)
    restart_window_s: float = Field(default=600.0, gt=0)
    backoff_s: float = Field(default=1.0, ge=0)
    max_backoff_s: float = Field(default=30.0, ge=0)


class ServiceConfig(_Strict):
    model: ModelSection
    engine: EngineConfig = EngineConfig()
    server: ServerConfig = ServerConfig()
    supervisor: SupervisorConfig = SupervisorConfig()

    @classmethod
    def load(cls, path: Path, overrides: dict[str, Any] | None = None) -> Self:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path} does not contain a configuration mapping")
        for dotted, value in (overrides or {}).items():
            node = raw
            *parents, leaf = dotted.split(".")
            for parent in parents:
                node = node.setdefault(parent, {})
            node[leaf] = value
        for field in ("path", "manifest"):
            value = raw.get("model", {}).get(field)
            if value is not None and not Path(value).is_absolute():
                raw["model"][field] = str((path.parent / value).resolve())
        return cls.model_validate(raw)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelLoadError(f"{path.name} is not a JSON object")
    return value
