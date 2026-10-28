from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import NamedTuple

from minivllm.cache.pool import BlockPool
from minivllm.cache.prefix import PrefixCache
from minivllm.config import BatchPolicy, EngineConfig
from minivllm.errors import InvariantViolation
from minivllm.sequence import Sequence
from minivllm.types import SequenceState


class Selection(NamedTuple):
    sequence: Sequence
    tokens: int


class Scheduler:
    def __init__(self, config: EngineConfig, pool: BlockPool, prefix_cache: PrefixCache | None = None) -> None:
        self._config = config
        self._pool = pool
        self._prefix_cache = prefix_cache
        self._waiting: deque[Sequence] = deque()
        self._active: dict[int, Sequence] = {}
        self._prefill: deque[Sequence] = deque()

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def waiting(self) -> Iterator[Sequence]:
        return iter(tuple(self._waiting))

    def active(self) -> Iterator[Sequence]:
        return iter(tuple(self._active.values()))

    def enqueue(self, sequence: Sequence) -> None:
        if sequence.state is not SequenceState.WAITING:
            raise InvariantViolation("only waiting sequences can be queued")
        self._waiting.append(sequence)

    def discard_waiting(self, sequence: Sequence) -> None:
        self._waiting.remove(sequence)
        sequence.state = SequenceState.TERMINAL

    def admit(self, now: float) -> list[Sequence]:
        admitted: list[Sequence] = []
        if self._config.policy is BatchPolicy.FIXED and self._active:
            return admitted
        while self._waiting and len(self._active) < self._config.max_active:
            head = self._waiting[0]
            if not self._pool.can_reserve(head.credit):
                break
            self._pool.reserve(head.generation, head.credit)
            self._waiting.popleft()
            if self._prefix_cache is not None:
                blocks = self._prefix_cache.acquire(head.spec.scope, head.spec.prompt_ids)
                head.attach_prefix(blocks, self._config.block_size)
            head.state = SequenceState.PREFILL
            head.admitted_at = now
            self._active[head.generation] = head
            self._prefill.append(head)
            admitted.append(head)
        return admitted

    def plan(self) -> list[Selection]:
        if self._config.policy is BatchPolicy.FULL_PREFILL and self._prefill:
            return self._plan_full_prefill()
        selections = [Selection(s, 1) for s in self._active.values() if s.state is SequenceState.DECODE]
        remaining = self._config.step_token_budget - len(selections)
        for _ in range(len(self._prefill)):
            if remaining == 0:
                break
            sequence = self._prefill.popleft()
            self._prefill.append(sequence)
            count = min(self._config.max_prefill_chunk, sequence.remaining_prompt, remaining)
            selections.append(Selection(sequence, count))
            remaining -= count
        return selections
