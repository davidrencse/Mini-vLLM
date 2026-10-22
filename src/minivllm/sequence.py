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

    @property
    def remaining_prompt(self) -> int:
        return self.prompt_len - self.computed

    def attach_prefix(self, blocks: list[int], block_size: int) -> None:
        reused = len(blocks) * block_size
        if self.computed or self.block_ids or reused >= self.prompt_len:
            raise InvariantViolation("invalid prefix attachment")
        self.block_ids = list(blocks)
        self.computed = self.cached_tokens = reused

    def pending_ids(self, count: int) -> tuple[int, ...]:
        if self.state is SequenceState.PREFILL:
            if not 1 <= count <= self.remaining_prompt:
                raise InvariantViolation("prefill chunk exceeds the remaining prompt")
            return self.spec.prompt_ids[self.computed : self.computed + count]
        if self.state is SequenceState.DECODE:
            if count != 1 or self.computed != self.known_len - 1:
                raise InvariantViolation("decode must feed exactly the newest token")
            return (self.output_ids[-1],)
        raise InvariantViolation(f"sequence in state {self.state} cannot be scheduled")

    def commit(self, new_computed: int) -> None:
        if not self.computed < new_computed <= self.known_len:
            raise InvariantViolation("committed length must advance within known tokens")
        self.computed = new_computed

    def append_output(self, token_id: int, eos_ids: frozenset[int]) -> FinishReason | None:
        if self.computed != self.known_len:
            raise InvariantViolation("sampled a token before its context was committed")
        self.output_ids.append(token_id)
        if token_id in eos_ids and not self.spec.sampling.ignore_eos:
            return FinishReason.EOS
        if len(self.output_ids) >= self.spec.max_new_tokens:
            return FinishReason.LENGTH
        return None
