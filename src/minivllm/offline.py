from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from minivllm.engine import Engine
from minivllm.errors import Overloaded
from minivllm.mailbox import RequestHandle
from minivllm.types import FinishReason, RequestSpec, SamplingParams, TerminalEvent


@dataclass(frozen=True, slots=True)
class Completion:
    token_ids: tuple[int, ...]
    reason: FinishReason
    terminal: TerminalEvent


def generate(
    engine: Engine,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    sampling: SamplingParams | None = None,
    timeout_s: float = 3600.0,
) -> list[Completion]:
    now = time.monotonic()
    pending = [
        RequestSpec(
            request_id=uuid.uuid4().hex,
            prompt_ids=tuple(prompt),
            max_new_tokens=max_new_tokens,
            received_at=now,
            deadline=now + timeout_s,
            sampling=sampling or SamplingParams(),
        )
        for prompt in prompts
    ]
    order = [spec.request_id for spec in pending]
    pending.reverse()
    live: dict[str, RequestHandle] = {}
    outputs: dict[str, list[int]] = {request_id: [] for request_id in order}
    terminals: dict[str, TerminalEvent] = {}
    while pending or live:
        while pending:
            try:
                handle = engine.submit(pending[-1])
            except Overloaded:
                if not live:
                    raise
                break
            live[handle.request_id] = handle
            pending.pop()
        engine.step()
        for request_id, handle in list(live.items()):
            tokens, terminal = handle.drain()
            outputs[request_id].extend(event.token_id for event in tokens)
            if terminal is not None:
                terminals[request_id] = terminal
                del live[request_id]
    return [
        Completion(tuple(outputs[request_id]), terminals[request_id].reason, terminals[request_id])
        for request_id in order
    ]
