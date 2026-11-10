from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch

from minivllm.attention.base import KVStore
from minivllm.attention.reference import ReferenceAttention
from minivllm.config import BackendName, EngineConfig, ModelGeometry
from minivllm.engine import Engine
from minivllm.model.qwen2 import Qwen2Model, random_state
from minivllm.model.runner import ModelRunner
from minivllm.types import RequestSpec, SamplingParams, StepPlan, StepResult

TINY = ModelGeometry(
    vocab_size=97,
    hidden_size=48,
    intermediate_size=64,
    num_layers=2,
    num_heads=6,
    num_kv_heads=2,
    max_positions=256,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
)
_ids = itertools.count()


class VirtualClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeRunner:
    backend_name = "fake"

    def __init__(self, script: Callable[[StepPlan, Any], int] | None = None) -> None:
        self.plans: list[StepPlan] = []
        self.before: Callable[[StepPlan], None] | None = None
        self._script = script or (lambda _plan, row: 10 + row.output_index % 50)

    def execute(self, plan: StepPlan) -> StepResult:
        self.plans.append(plan)
        if self.before is not None:
            self.before(plan)
        tokens = tuple(self._script(plan, row) for row in plan.rows if row.should_sample)
        return StepResult(step_id=plan.step_id, epoch=plan.epoch, tokens=tokens)


class GatedRunner(FakeRunner):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def execute(self, plan: StepPlan) -> StepResult:
        self.entered.set()
        assert self.release.wait(10)
        return super().execute(plan)


def small_config(**overrides: Any) -> EngineConfig:
    values: dict[str, Any] = {
        "max_context": 64,
        "max_output": 32,
        "block_size": 4,
        "step_token_budget": 16,
        "max_active": 4,
        "max_prefill_chunk": 8,
        "backend": BackendName.REFERENCE,
        "max_waiting": 64,
    }
    return EngineConfig(**{**values, **overrides})


def request(
    prompt: Sequence[int],
    max_new_tokens: int = 4,
    *,
    now: float = 1000.0,
    timeout: float = 1e6,
    sampling: SamplingParams | None = None,
    scope: str = "default",
    request_id: str | None = None,
) -> RequestSpec:
    return RequestSpec(
        request_id=request_id or f"request-{next(_ids)}",
        prompt_ids=tuple(prompt),
        max_new_tokens=max_new_tokens,
        received_at=now,
        deadline=now + timeout,
        sampling=sampling or SamplingParams(),
        scope=scope,
    )


def fake_engine(
    runner: Any = None, *, num_blocks: int = 64, eos: Sequence[int] = (1,), clock: Any = None, **overrides: Any
) -> Engine:
    return Engine(
        small_config(**overrides),
        runner or FakeRunner(),
        num_blocks=num_blocks,
        vocab_size=97,
        eos_ids=frozenset(eos),
        model_revision="test",
        clock=clock or VirtualClock(),
    )


def tiny_model(seed: int = 0, dtype: torch.dtype = torch.float32, geometry: ModelGeometry = TINY) -> Qwen2Model:
    return Qwen2Model(geometry, random_state(geometry, seed), geometry.max_positions, dtype, torch.device("cpu"))


def tiny_runner(num_blocks: int = 64, block_size: int = 4, seed: int = 0) -> ModelRunner:
    model = tiny_model(seed)
    store = KVStore(model.geometry, num_blocks, block_size, model.dtype, model.device)
    return ModelRunner(model, store, ReferenceAttention(store))


def tiny_engine(*, num_blocks: int = 64, eos: Sequence[int] = (), clock: Any = None, **overrides: Any) -> Engine:
    config = small_config(**overrides)
    return Engine(
        config,
        tiny_runner(num_blocks, config.block_size),
        num_blocks=num_blocks,
        vocab_size=TINY.vocab_size,
        eos_ids=frozenset(eos),
        model_revision="test",
        clock=clock or VirtualClock(),
    )


def run_all(engine: Engine, limit: int = 10000) -> None:
    for _ in range(limit):
        if not engine.step():
            return
        engine.pool.check()
    raise AssertionError("engine did not become idle")


def output(handle: Any) -> tuple[list[int], Any]:
    events, terminal = handle.drain()
    assert [event.index for event in events] == list(range(len(events)))
    return [event.token_id for event in events], terminal
