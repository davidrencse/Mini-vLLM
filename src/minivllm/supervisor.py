from __future__ import annotations

import logging
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from types import FrameType

import httpx

from minivllm.config import SupervisorConfig

logger = logging.getLogger(__name__)


class Supervisor:
    def __init__(self, command: Sequence[str], base_url: str, config: SupervisorConfig) -> None:
        self._command = list(command)
        self._base_url = base_url
        self._config = config
        self._stop = threading.Event()
        self._restarts: deque[float] = deque()
        self.process: subprocess.Popen[bytes] | None = None

    def request_stop(self) -> None:
        self._stop.set()

    def install_signal_handlers(self) -> None:
        def handler(_signum: int, _frame: FrameType | None) -> None:
            self.request_stop()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def run(self) -> int:
        config = self._config
        backoff = config.backoff_s
        with httpx.Client(base_url=self._base_url, timeout=config.probe_timeout_s, trust_env=False) as client:
            while True:
                started = time.monotonic()
                self.process = subprocess.Popen(self._command)
                logger.info("started worker pid=%d", self.process.pid)
                try:
                    outcome = self._watch(self.process, lambda path: self._probe(client, path))
                finally:
                    self._terminate(self.process, graceful=self._stop.is_set())
                if self._stop.is_set():
                    return 0
                logger.error("worker pid=%d lost: %s", self.process.pid, outcome)
                now = time.monotonic()
                self._restarts.append(now)
                while self._restarts and now - self._restarts[0] > config.restart_window_s:
                    self._restarts.popleft()
                if len(self._restarts) > config.max_restarts:
                    logger.error("restart limit reached")
                    return 1
                if now - started > config.restart_window_s:
                    backoff = config.backoff_s
                if self._stop.wait(backoff):
                    return 0
                backoff = min(max(backoff, 0.1) * 2, config.max_backoff_s)

    def _watch(self, process: subprocess.Popen[bytes], probe: Callable[[str], bool]) -> str:
        config = self._config
        startup_deadline = time.monotonic() + config.startup_timeout_s
        ready = False
        failures = 0
        while not self._stop.wait(config.poll_interval_s):
            code = process.poll()
            if code is not None:
                return f"exited with status {code}"
            if not ready:
                ready = probe("/readyz")
                if not ready and time.monotonic() > startup_deadline:
                    return "startup timed out"
                continue
            failures = 0 if probe("/healthz") else failures + 1
            if failures >= config.failure_threshold:
                return "health checks failed"
        return "stop requested"

    @staticmethod
    def _probe(client: httpx.Client, path: str) -> bool:
        try:
            return client.get(path).status_code == 200
        except httpx.HTTPError:
            return False

    def _terminate(self, process: subprocess.Popen[bytes], graceful: bool) -> None:
        if process.poll() is not None:
            return
        if graceful:
            process.terminate()
            try:
                process.wait(self._config.stop_timeout_s)
                return
            except subprocess.TimeoutExpired:
                logger.error("worker pid=%d ignored termination", process.pid)
        process.kill()
        process.wait()
