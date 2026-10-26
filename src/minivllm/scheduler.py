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
