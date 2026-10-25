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

    def finish(self, event: TerminalEvent) -> bool:
        with self._condition:
            if self._terminal is not None:
                return False
            self._terminal = event
            self._condition.notify_all()
        self._signal()
        return True

    def drain(self) -> tuple[list[TokenEvent], TerminalEvent | None]:
        with self._condition:
            tokens = list(self._tokens)
            self._tokens.clear()
            self._signalled = False
            terminal = None if self._terminal_taken else self._terminal
            self._terminal_taken = self._terminal is not None
            return tokens, terminal

    def wait(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: bool(self._tokens) or self._terminal is not None, timeout)

    def collect(self, timeout: float | None = None) -> tuple[list[TokenEvent], TerminalEvent]:
        expires = None if timeout is None else time.monotonic() + timeout
        collected: list[TokenEvent] = []
        while True:
            remaining = None if expires is None else expires - time.monotonic()
            if (remaining is not None and remaining <= 0) or not self.wait(remaining):
                raise TimeoutError(f"request {self.request_id} did not finish in time")
            tokens, terminal = self.drain()
            collected.extend(tokens)
            if terminal is not None:
                return collected, terminal

    def _signal(self) -> None:
        with self._condition:
            if self._listener is None or self._signalled:
                return
            self._signalled = True
            listener = self._listener
        listener()
