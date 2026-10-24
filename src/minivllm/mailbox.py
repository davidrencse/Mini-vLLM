from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

from minivllm.types import FinishReason, RequestSpec, TerminalEvent, TokenEvent


class RequestHandle:
    def __init__(self, spec: RequestSpec, capacity: int) -> None:
        self.spec = spec
        self._capacity = capacity
        self._condition = threading.Condition()
        self._tokens: deque[TokenEvent] = deque()
        self._terminal: TerminalEvent | None = None
        self._terminal_taken = False
        self._listener: Callable[[], None] | None = None
        self._signalled = False
        self._stop_reason: FinishReason | None = None

    @property
    def request_id(self) -> str:
        return self.spec.request_id

    @property
    def stop_reason(self) -> FinishReason | None:
        return self._stop_reason

    def request_stop(self, reason: FinishReason) -> None:
        with self._condition:
            if self._stop_reason is None:
                self._stop_reason = reason

    def set_listener(self, listener: Callable[[], None] | None) -> None:
        with self._condition:
            self._listener = listener
            self._signalled = False
            pending = bool(self._tokens) or self._terminal is not None
        if pending:
            self._signal()

    def push(self, event: TokenEvent) -> bool:
        with self._condition:
            if self._terminal is not None or len(self._tokens) >= self._capacity:
                return False
            self._tokens.append(event)
            self._condition.notify_all()
        self._signal()
        return True
