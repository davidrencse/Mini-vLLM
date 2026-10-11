from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class SequenceState(StrEnum):
    WAITING = "waiting"
    PREFILL = "prefill"
    DECODE = "decode"
    RETIRING = "retiring"
    TERMINAL = "terminal"


class FinishReason(StrEnum):
    EOS = "completed_eos"
    LENGTH = "completed_length"
    CANCELLED = "cancelled"
    DEADLINE = "deadline"
    ERROR = "error"

    @property
    def successful(self) -> bool:
        return self in (FinishReason.EOS, FinishReason.LENGTH)


@dataclass(frozen=True, slots=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    ignore_eos: bool = False

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    received_at: float
    deadline: float
    sampling: SamplingParams = field(default_factory=SamplingParams)
    scope: str = "default"


@dataclass(frozen=True, slots=True)
class TokenEvent:
    request_id: str
    index: int
    token_id: int
    engine_time: float


@dataclass(frozen=True, slots=True)
class TerminalEvent:
    request_id: str
    reason: FinishReason
    prompt_tokens: int
    sampled_tokens: int
    cached_prompt_tokens: int
    dropped_events: int
    engine_time: float
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class Row:
    request_id: str
    generation: int
    old_computed: int
    new_computed: int
    input_ids: tuple[int, ...]
    block_ids: tuple[int, ...]
    should_sample: bool
    query_start: int
    sampling: SamplingParams
    output_index: int

    @property
    def q(self) -> int:
        return self.new_computed - self.old_computed

    @property
    def query_end(self) -> int:
        return self.query_start + self.q


@dataclass(frozen=True, slots=True)
class StepPlan:
    step_id: int
    epoch: str
    rows: tuple[Row, ...]
    total_q: int


@dataclass(frozen=True, slots=True)
class StepResult:
    step_id: int
    epoch: str
    tokens: tuple[int, ...]
    build_s: float = 0.0
    launch_s: float = 0.0
    wait_s: float = 0.0
    device_s: float = 0.0


NONFINITE_TOKEN = -1


@dataclass(frozen=True, slots=True)
class PoolStats:
    total: int
    free: int
    live: int
    idle: int
    credits: int
    evictions: int


@dataclass(frozen=True, slots=True)
class StepRecord:
    step_id: int
    started_at: float
    decode_rows: int
    prefill_rows: int
    prompt_tokens: int
    sampled_tokens: int
    waiting: int
    active: int
    live_blocks: int
    idle_blocks: int
    credits: int
    committed_tokens: int
    tail_slots: int
    schedule_s: float
    build_s: float
    launch_s: float
    wait_s: float
    device_s: float
    commit_s: float


@dataclass(frozen=True, slots=True)
class EngineHealth:
    epoch: str
    state: str
    ready: bool
    accepting: bool
    stalled: bool
    backend: str
    model_revision: str
    step_id: int
    heartbeat_age_s: float
