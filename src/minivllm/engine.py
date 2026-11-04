from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from enum import StrEnum

from minivllm.batch import build_plan, validate_plan
from minivllm.cache.pool import BlockPool
from minivllm.cache.prefix import PrefixCache
from minivllm.config import EngineConfig, blocks_for
from minivllm.errors import (
    EngineFailure,
    EngineUnavailable,
    InvalidRequest,
    InvariantViolation,
    MiniVLLMError,
    Overloaded,
)
from minivllm.mailbox import RequestHandle
from minivllm.metrics import Metrics
from minivllm.model.runner import Runner
from minivllm.scheduler import Scheduler, Selection
from minivllm.sequence import Sequence
from minivllm.types import (
    NONFINITE_TOKEN,
    EngineHealth,
    FinishReason,
    RequestSpec,
    SequenceState,
    StepPlan,
    StepRecord,
    StepResult,
    TerminalEvent,
    TokenEvent,
)

logger = logging.getLogger(__name__)


class EngineState(StrEnum):
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


class Engine:
    def __init__(
        self,
        config: EngineConfig,
        runner: Runner,
        *,
        num_blocks: int,
        vocab_size: int,
        eos_ids: frozenset[int],
        model_revision: str,
        model_name: str = "model",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.epoch = uuid.uuid4().hex
        self.pool = BlockPool(num_blocks)
        self.prefix_cache = (
            PrefixCache(self.pool, config.block_size, model_revision, config.prefix_cache_max_nodes)
            if config.prefix_cache
            else None
        )
        self.scheduler = Scheduler(config, self.pool, self.prefix_cache)
        self.metrics = Metrics(runner.backend_name, model_name)
        self.trace: deque[StepRecord] = deque(maxlen=config.trace_steps)
        self._runner = runner
        self._vocab_size = vocab_size
        self._eos_ids = eos_ids
        self._model_revision = model_revision
        self._clock = clock
        self._condition = threading.Condition()
        self._state = EngineState.READY
        self._ingress: deque[RequestHandle] = deque()
        self._live: dict[str, RequestHandle] = {}
        self._stopping: set[str] = set()
        self._tombstones: OrderedDict[str, None] = OrderedDict()
        self._queued = 0
        self._queued_tokens = 0
        self._sequences: dict[str, Sequence] = {}
        self._generation = 0
        self._step_id = 0
        self._heartbeat = time.monotonic()
        self._thread: threading.Thread | None = None

    def submit(self, spec: RequestSpec) -> RequestHandle:
        try:
            self._validate(spec)
            handle = self._enqueue(spec)
        except MiniVLLMError as exc:
            self.metrics.rejected(exc.code)
            raise
        self.metrics.accepted()
        return handle

    def cancel(self, request_id: str, reason: FinishReason = FinishReason.CANCELLED) -> bool:
        with self._condition:
            handle = self._live.get(request_id)
            if handle is None:
                return False
            handle.request_stop(reason)
            self._stopping.add(request_id)
            self._condition.notify_all()
            return True

    def health(self) -> EngineHealth:
        now = time.monotonic()
        with self._condition:
            state = self._state
        age = now - self._heartbeat
        running = self._thread is not None and state in (EngineState.READY, EngineState.DRAINING)
        stalled = running and age > self.config.step_timeout_s
        return EngineHealth(
            epoch=self.epoch,
            state=state.value,
            ready=state is EngineState.READY and not stalled,
            accepting=state is EngineState.READY,
            stalled=stalled,
            backend=self._runner.backend_name,
            model_revision=self._model_revision,
            step_id=self._step_id,
            heartbeat_age_s=age,
        )

    def start(self) -> None:
        if self._thread is not None:
            raise InvariantViolation("engine thread already started")
        self._heartbeat = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="minivllm-engine", daemon=True)
        self._thread.start()

    def shutdown(self, drain_timeout: float = 0.0, stop_timeout: float = 30.0) -> bool:
        with self._condition:
            if self._state is EngineState.READY:
                self._state = EngineState.DRAINING
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._live, drain_timeout)
            for request_id, handle in self._live.items():
                handle.request_stop(FinishReason.CANCELLED)
                self._stopping.add(request_id)
            self._condition.notify_all()
        if self._thread is None:
            while self._live and self._state is EngineState.DRAINING:
                self.step()
            with self._condition:
                if self._state is EngineState.DRAINING:
                    self._state = EngineState.STOPPED
        elif self._thread is not threading.current_thread():
            self._thread.join(stop_timeout)
            return not self._thread.is_alive()
        return True
