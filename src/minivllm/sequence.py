from __future__ import annotations

from minivllm.config import blocks_for
from minivllm.errors import InvariantViolation
from minivllm.mailbox import RequestHandle
from minivllm.types import FinishReason, RequestSpec, SequenceState


class Sequence:
    __slots__ = (
        "admitted_at",
        "block_ids",
        "cached_tokens",
        "computed",
        "credit",
        "generation",
        "handle",
        "last_token_at",
        "output_ids",
        "spec",
        "state",
    )

    def __init__(self, spec: RequestSpec, handle: RequestHandle, generation: int, block_size: int) -> None:
        self.spec = spec
        self.handle = handle
        self.generation = generation
        self.credit = blocks_for(len(spec.prompt_ids) + spec.max_new_tokens, block_size)
        self.state = SequenceState.WAITING
        self.computed = 0
        self.cached_tokens = 0
        self.output_ids: list[int] = []
        self.block_ids: list[int] = []
        self.admitted_at: float | None = None
        self.last_token_at: float | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.spec.prompt_ids)

    @property
    def known_len(self) -> int:
        return self.prompt_len + len(self.output_ids)
