from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import uvicorn

from minivllm.api import create_app
from minivllm.config import ServerConfig
from minivllm.engine import Engine
from tests.helpers import FakeRunner


class StubTokenizer:
    def encode(self, text: str) -> tuple[int, ...]:
        if text == "slow":
            time.sleep(1.0)
        return tuple(2 + ord(character) % 90 for character in text)

    def decode(self, token_ids: Any) -> str:
        return " ".join(map(str, token_ids))


class PacedRunner(FakeRunner):
    def __init__(self, delay: float = 0.002, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.delay = delay

    def execute(self, plan: Any) -> Any:
        time.sleep(self.delay)
        return super().execute(plan)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@contextlib.contextmanager
def serving(engine: Engine, config: ServerConfig | None = None, **kwargs: Any) -> Iterator[str]:
    port = free_port()
    app = create_app(engine, StubTokenizer(), config or ServerConfig(), "tiny", **kwargs)
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error", timeout_graceful_shutdown=2))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    expires = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive()
        assert time.monotonic() < expires
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(15)
        assert not thread.is_alive()


def parse_events(lines: Any) -> list[tuple[str, dict[str, Any]]]:
    events, name = [], ""
    for line in lines:
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
    return events


def eventually(predicate: Any, timeout: float = 5.0) -> None:
    expires = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < expires, "condition was not reached in time"
        time.sleep(0.01)
