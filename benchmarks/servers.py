from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from benchmarks.client import Protocol


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    engine: Literal["minivllm", "vllm"] = "minivllm"
    overrides: tuple[tuple[str, Any], ...] = ()
    args: tuple[str, ...] = ()

    @property
    def protocol(self) -> Protocol:
        return "vllm" if self.engine == "vllm" else "native"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _command(variant: Variant, config: Path, model_path: Path, port: int, trace: Path, vllm: str) -> list[str]:
    if variant.engine == "vllm":
        return [vllm, "serve", str(model_path), "--host", "127.0.0.1", "--port", str(port), *variant.args]
    overrides = {
        **dict(variant.overrides),
        "server.port": port,
        "server.trace_path": str(trace),
        "engine.trace_steps": 200000,
        "model.path": str(model_path),
    }
    command = [sys.executable, "-m", "minivllm", "serve", "--config", str(config)]
    for key, value in overrides.items():
        command += ["--set", f"{key}={json.dumps(value)}"]
    return command


@contextlib.contextmanager
def running(
    variant: Variant, config: Path, model_path: Path, trace: Path, log: Path, vllm: str, startup_s: float = 300.0
) -> Iterator[str]:
    port = _free_port()
    command = _command(variant, config, model_path, port, trace, vllm)
    environment = {**os.environ, "VLLM_NO_USAGE_STATS": "1"}
    if variant.engine == "vllm":
        environment["PATH"] = f"{Path(vllm).parent}{os.pathsep}{environment['PATH']}"
        environment.pop("PYTHONPATH", None)
    with log.open("wb") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, env=environment, start_new_session=True
        )
        base_url = f"http://127.0.0.1:{port}"
        path = "/health" if variant.engine == "vllm" else "/readyz"
        try:
            expires = time.monotonic() + startup_s
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{variant.name} exited during startup, see {log}")
                if time.monotonic() > expires:
                    raise TimeoutError(f"{variant.name} did not become ready, see {log}")
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(base_url + path, timeout=1, trust_env=False).status_code == 200:
                        break
                time.sleep(0.25)
            yield base_url
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
