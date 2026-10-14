from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Sequence

from minivllm.errors import CapacityError, InvariantViolation
from minivllm.types import PoolStats


class BlockPool:
    def __init__(self, num_blocks: int) -> None:
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))
        self._refs = [0] * num_blocks
        self._cached = [False] * num_blocks
        self._generations = [0] * num_blocks
        self._idle: OrderedDict[int, None] = OrderedDict()
        self._credits: dict[int, int] = {}
        self._credit_total = 0
        self._step_open = False
        self._evictions = 0
        self._on_evict: Callable[[int], None] | None = None

    def set_eviction_listener(self, listener: Callable[[int], None]) -> None:
        self._on_evict = listener

    @property
    def credit_total(self) -> int:
        return self._credit_total

    def can_reserve(self, credits: int) -> bool:
        return self._credit_total + credits <= self.num_blocks

    def reserve(self, owner: int, credits: int) -> None:
        if credits < 1:
            raise ValueError("credits must be positive")
        if owner in self._credits:
            raise InvariantViolation(f"owner {owner} already holds credits")
        if not self.can_reserve(credits):
            raise CapacityError(f"cannot reserve {credits} credits")
        self._credits[owner] = credits
        self._credit_total += credits

    def unreserve(self, owner: int) -> None:
        self._require_fenced()
        try:
            self._credit_total -= self._credits.pop(owner)
        except KeyError:
            raise InvariantViolation(f"owner {owner} holds no credits") from None

    def allocate(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count must not be negative")
        self._require_fenced()
        if count > len(self._free) + len(self._idle):
            raise CapacityError(f"cannot allocate {count} blocks")
        while len(self._free) < count:
            self._evict_oldest()
        taken = [self._free.popleft() for _ in range(count)]
        for block in taken:
            if self._refs[block] or self._cached[block]:
                raise InvariantViolation(f"free block {block} is still in use")
            self._refs[block] = 1
            self._generations[block] += 1
        return taken

    def acquire(self, blocks: Sequence[int]) -> None:
        for block in blocks:
            if not self._cached[block]:
                raise InvariantViolation(f"block {block} is not shareable")
        for block in blocks:
            if self._refs[block] == 0:
                del self._idle[block]
            self._refs[block] += 1

    def release(self, blocks: Sequence[int]) -> None:
        self._require_fenced()
        if len(set(blocks)) != len(blocks) or any(self._refs[block] < 1 for block in blocks):
            raise InvariantViolation("released a block that is not referenced")
        for block in reversed(blocks):
            self._refs[block] -= 1
            if self._refs[block] == 0:
                if self._cached[block]:
                    self._idle[block] = None
                else:
                    self._free.append(block)
