from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.client import run_open_loop
from benchmarks.metrics import SLO, summarize
from benchmarks.servers import Variant, running
from benchmarks.workload import generate
from minivllm.config import ServiceConfig


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VariantSpec(_Strict):
    engine: str = "minivllm"
    overrides: dict[str, Any] = {}
    args: tuple[str, ...] = ()


class CellSpec(_Strict):
    workload: str
    rate: float = Field(gt=0)
    burst: int = Field(default=1, ge=1)

    @property
    def name(self) -> str:
        suffix = f"-b{self.burst}" if self.burst > 1 else ""
        return f"{self.workload}@{self.rate:g}{suffix}"


class SLOSpec(_Strict):
    ttft_s: float
    tpot_s: float
    e2e_s: float


class Experiment(_Strict):
    variants: dict[str, VariantSpec]
    cells: tuple[CellSpec, ...]
    seeds: tuple[int, ...]
    window_s: float = Field(gt=0)
    timeout_s: float = Field(default=30, gt=0)
    max_send_lag_s: float = Field(default=0.05, gt=0)
    slo: SLOSpec


def gpu_state() -> str:
    query = "name,driver_version,memory.used,temperature.gpu,clocks.sm,power.draw"
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def environment() -> dict[str, Any]:
    packages = {}
    for name in ("torch", "flashinfer-python", "transformers", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "missing"
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_state(),
        "packages": packages,
    }
