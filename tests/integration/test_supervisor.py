from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from minivllm.config import SupervisorConfig
from minivllm.supervisor import Supervisor
from tests.servers import eventually, free_port

WORKER = Path(__file__).with_name("worker.py")


def supervise(mode, log, **overrides):
    port = free_port()
    values = {
        "poll_interval_s": 0.05,
        "probe_timeout_s": 0.3,
        "failure_threshold": 2,
        "backoff_s": 0.05,
        "stop_timeout_s": 5,
        "startup_timeout_s": 10,
    }
    config = SupervisorConfig(**{**values, **overrides})
    return Supervisor([sys.executable, str(WORKER), str(port), mode, str(log)], f"http://127.0.0.1:{port}", config)


def starts(log):
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.mark.parametrize("mode", ["crash-once", "hang"])
def test_lost_workers_are_replaced(tmp_path, mode):
    log = tmp_path / "log"
    supervisor = supervise(mode, log)
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(supervisor.run()))
    thread.start()
    eventually(lambda: starts(log) == 2, timeout=15)
    first_replacement = supervisor.process
    time.sleep(0.5)
    assert supervisor.process is first_replacement
    assert first_replacement.poll() is None
    supervisor.request_stop()
    thread.join(10)
    assert outcome == [0]
    assert first_replacement.poll() is not None


def test_restart_limit(tmp_path):
    log = tmp_path / "log"
    assert supervise("crash", log, max_restarts=2).run() == 1
    assert starts(log) == 3
