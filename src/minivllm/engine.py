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

    def step(self) -> bool:
        with self._condition:
            if self._state in (EngineState.FAILED, EngineState.STOPPED):
                raise EngineUnavailable(f"engine is {self._state}")
        try:
            return self._step()
        except BaseException as exc:
            self._fail(exc)
            raise EngineFailure(str(exc)) from exc

    def _validate(self, spec: RequestSpec) -> None:
        config, sampling = self.config, spec.sampling
        prompt = len(spec.prompt_ids)
        if prompt < 1:
            raise InvalidRequest("prompt must contain at least one token", "empty_prompt")
        if not 1 <= spec.max_new_tokens <= config.max_output:
            raise InvalidRequest(f"max_new_tokens must be between 1 and {config.max_output}")
        if prompt + spec.max_new_tokens > config.max_context:
            raise InvalidRequest(
                f"prompt plus max_new_tokens exceeds the context limit of {config.max_context}",
                "context_length_exceeded",
            )
        if min(spec.prompt_ids) < 0 or max(spec.prompt_ids) >= self._vocab_size:
            raise InvalidRequest("prompt contains a token id outside the vocabulary", "invalid_token_id")
        if blocks_for(prompt + spec.max_new_tokens, config.block_size) > self.pool.num_blocks:
            raise InvalidRequest("request can never fit in the KV pool", "exceeds_kv_capacity")
        if not (math.isfinite(sampling.temperature) and 0 <= sampling.temperature <= 100):
            raise InvalidRequest("temperature must be between 0 and 100")
        if not 0 < sampling.top_p <= 1:
            raise InvalidRequest("top_p must be greater than 0 and at most 1")
        if not 0 <= sampling.seed < 1 << 64:
            raise InvalidRequest("seed must be an unsigned 64-bit integer")
        if not math.isfinite(spec.deadline):
            raise InvalidRequest("deadline must be finite")

    def _enqueue(self, spec: RequestSpec) -> RequestHandle:
        with self._condition:
            if self._state is not EngineState.READY:
                raise EngineUnavailable(f"engine is {self._state}")
            if spec.request_id in self._live or spec.request_id in self._tombstones:
                raise InvalidRequest("request id was already used", "duplicate_request_id")
            if self._queued >= self.config.max_waiting:
                raise Overloaded("waiting queue is full")
            if self._queued_tokens + len(spec.prompt_ids) > self.config.max_waiting_tokens:
                raise Overloaded("waiting token budget is exhausted")
            handle = RequestHandle(spec, self.config.max_output_events)
            self._live[spec.request_id] = handle
            self._ingress.append(handle)
            self._queued += 1
            self._queued_tokens += len(spec.prompt_ids)
            self._condition.notify_all()
            return handle

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._state is EngineState.DRAINING and not self._live:
                        self._state = EngineState.STOPPED
                        return
                if not self._step():
                    self._idle()
        except BaseException as exc:
            self._fail(exc)

    def _idle(self) -> None:
        deadline = min((s.spec.deadline for s in self._sequences.values()), default=None)
        timeout = 1.0 if deadline is None else min(1.0, max(0.0, deadline - self._clock()))
        with self._condition:
            self._condition.wait_for(
                lambda: bool(self._ingress or self._stopping) or self._state is EngineState.DRAINING, timeout
            )

    def _step(self) -> bool:
        started = time.perf_counter()
        self._heartbeat = time.monotonic()
        self._receive()
        now = self._clock()
        self._reap(now)
        for sequence in self.scheduler.admit(now):
            self._leave_queue(sequence.spec)
            self.metrics.admitted(now - sequence.spec.received_at, sequence.prompt_len, sequence.cached_tokens)
        selections = self.scheduler.plan()
        if not selections:
            self._observe_occupancy()
            return False
        plan = self._prepare(selections)
        scheduled = time.perf_counter()
        result = self._execute(plan)
        executed = time.perf_counter()
        sampled = self._commit(plan, result)
        self._record(plan, result, started, scheduled, executed, sampled)
        return True

    def _receive(self) -> None:
        with self._condition:
            count = min(len(self._ingress), self.config.commands_per_step)
            arrivals = [self._ingress.popleft() for _ in range(count)]
        for handle in arrivals:
            self._generation += 1
            sequence = Sequence(handle.spec, handle, self._generation, self.config.block_size)
            self._sequences[handle.request_id] = sequence
            self.scheduler.enqueue(sequence)

    def _reap(self, now: float) -> None:
        with self._condition:
            stopping = [request_id for request_id in self._stopping if request_id in self._sequences]
            self._stopping.difference_update(stopping)
        for request_id in stopping:
            sequence = self._sequences[request_id]
            self._finish(sequence, sequence.handle.stop_reason or FinishReason.CANCELLED)
        expired = [s for s in self._sequences.values() if s.spec.deadline <= now]
        for sequence in expired:
            self._finish(sequence, FinishReason.DEADLINE)

    def _prepare(self, selections: list[Selection]) -> StepPlan:
        size = self.config.block_size
        needs = [
            blocks_for(sequence.computed + count, size) - len(sequence.block_ids) for sequence, count in selections
        ]
        fresh = iter(self.pool.allocate(sum(needs)))
        for (sequence, _), need in zip(selections, needs, strict=True):
            sequence.block_ids.extend(next(fresh) for _ in range(need))
            if len(sequence.block_ids) > sequence.credit:
                raise InvariantViolation("sequence exceeded its reserved credits")
        self._step_id += 1
        plan = build_plan(self._step_id, self.epoch, selections)
        validate_plan(plan, self.config, self.pool, self._vocab_size)
        return plan

    def _execute(self, plan: StepPlan) -> StepResult:
        self.pool.begin_step()
        result = self._runner.execute(plan)
        expected = sum(row.should_sample for row in plan.rows)
        if (result.step_id, result.epoch) != (plan.step_id, self.epoch) or len(result.tokens) != expected:
            raise InvariantViolation("step result does not match its plan")
        self.pool.end_step()
        return result

    def _commit(self, plan: StepPlan, result: StepResult) -> int:
        now = self._clock()
        tokens = iter(result.tokens)
        published = 0
        for row in plan.rows:
            sequence = self._sequences[row.request_id]
            token = next(tokens) if row.should_sample else None
            sequence.commit(row.new_computed)
            stop = sequence.handle.stop_reason
            if stop is None and sequence.spec.deadline <= now:
                stop = FinishReason.DEADLINE
            if stop is not None:
                self._finish(sequence, stop)
            elif token is not None:
                published += self._publish(sequence, token, now)
        return published

    def _publish(self, sequence: Sequence, token: int, now: float) -> int:
        if token == NONFINITE_TOKEN:
            self._finish(sequence, FinishReason.ERROR, "nonfinite_logits")
            return 0
        if not 0 <= token < self._vocab_size:
            raise InvariantViolation("sampled token is outside the vocabulary")
        spec, index = sequence.spec, len(sequence.output_ids)
        if sequence.state is SequenceState.PREFILL:
            self.scheduler.begin_decode(sequence)
            if self.prefix_cache is not None:
                self.prefix_cache.publish(spec.scope, spec.prompt_ids, sequence.block_ids)
        reason = sequence.append_output(token, self._eos_ids)
        if not sequence.handle.push(TokenEvent(spec.request_id, index, token, now)):
            self._finish(sequence, FinishReason.CANCELLED, "slow_consumer", dropped=1)
            return 1
        if sequence.last_token_at is None:
            self.metrics.first_token(now - spec.received_at)
        else:
            self.metrics.next_token(now - sequence.last_token_at)
        sequence.last_token_at = now
        if reason is not None:
            self._finish(sequence, reason)
        return 1

    def _finish(
        self, sequence: Sequence, reason: FinishReason, error_code: str | None = None, dropped: int = 0
    ) -> None:
        if sequence.state is SequenceState.WAITING:
            self.scheduler.discard_waiting(sequence)
            self._leave_queue(sequence.spec)
        else:
            self.scheduler.retire(sequence)
        del self._sequences[sequence.spec.request_id]
        self._terminate(sequence.handle, reason, error_code, sequence, dropped)

    def _terminate(
        self,
        handle: RequestHandle,
        reason: FinishReason,
        error_code: str | None,
        sequence: Sequence | None = None,
        dropped: int = 0,
    ) -> None:
        spec, now = handle.spec, self._clock()
        handle.finish(
            TerminalEvent(
                request_id=spec.request_id,
                reason=reason,
                prompt_tokens=len(spec.prompt_ids),
                sampled_tokens=len(sequence.output_ids) if sequence else 0,
                cached_prompt_tokens=sequence.cached_tokens if sequence else 0,
                dropped_events=dropped,
                engine_time=now,
                error_code=error_code,
            )
        )
        self.metrics.finished(reason, now - spec.received_at)
        with self._condition:
            self._live.pop(spec.request_id, None)
            self._stopping.discard(spec.request_id)
            self._tombstones[spec.request_id] = None
            while len(self._tombstones) > self.config.max_tombstones:
                self._tombstones.popitem(last=False)
            self._condition.notify_all()

    def _leave_queue(self, spec: RequestSpec) -> None:
        with self._condition:
            self._queued -= 1
            self._queued_tokens -= len(spec.prompt_ids)

    def _fail(self, cause: BaseException) -> None:
        logger.error("engine epoch %s failed at step %d", self.epoch, self._step_id, exc_info=cause)
        with self._condition:
            self._state = EngineState.FAILED
            outstanding = list(self._live.values())
            self._ingress.clear()
        for handle in outstanding:
            self._terminate(handle, FinishReason.ERROR, EngineFailure.code, self._sequences.get(handle.request_id))

    def _observe_occupancy(self) -> None:
        self.metrics.occupancy(self.scheduler.waiting_count, self.scheduler.active_count, self.pool.stats())

    def _record(
        self,
        plan: StepPlan,
        result: StepResult,
        started: float,
        scheduled: float,
        executed: float,
        sampled: int,
    ) -> None:
        stats = self.pool.stats()
        committed = held = 0
        for sequence in self.scheduler.active():
            committed += sequence.computed
            held += len(sequence.block_ids) * self.config.block_size
        decode_rows = sum(row.output_index > 0 for row in plan.rows)
        record = StepRecord(
            step_id=plan.step_id,
            started_at=started,
            decode_rows=decode_rows,
            prefill_rows=len(plan.rows) - decode_rows,
            prompt_tokens=plan.total_q - decode_rows,
            sampled_tokens=sampled,
            waiting=self.scheduler.waiting_count,
            active=self.scheduler.active_count,
            live_blocks=stats.live,
            idle_blocks=stats.idle,
            credits=stats.credits,
            committed_tokens=committed,
            tail_slots=held - committed,
            schedule_s=scheduled - started,
            build_s=result.build_s,
            launch_s=result.launch_s,
            wait_s=result.wait_s,
            device_s=result.device_s,
            commit_s=time.perf_counter() - executed,
        )
        self.trace.append(record)
        self.metrics.step(record)
        self._observe_occupancy()
