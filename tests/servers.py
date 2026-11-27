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
