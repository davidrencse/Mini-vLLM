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


async def measure(
    base_url: str, variant: Variant, model: str, experiment: Experiment, seed: int, output: Path
) -> None:
    slo = SLO(**experiment.slo.model_dump())
    warmup = generate("mixed", 10_000 + seed, 8, 2)
    await run_open_loop(base_url, variant.protocol, model, warmup, experiment.timeout_s)
    order = list(experiment.cells)
    random.Random(f"{seed}/{variant.name}").shuffle(order)
    for cell in order:
        requests = generate(cell.workload, seed, cell.rate, experiment.window_s, cell.burst)
        before = gpu_state()
        outcomes = await run_open_loop(base_url, variant.protocol, model, requests, experiment.timeout_s)
        summary = summarize(outcomes, slo, experiment.window_s)
        lag = summary["send_lag_s"]
        assert isinstance(lag, dict)
        valid = bool(outcomes) and lag["p99"] <= experiment.max_send_lag_s
        record = {
            "variant": variant.name,
            "cell": cell.name,
            "seed": seed,
            "valid": valid,
            "gpu_before": before,
            "summary": summary,
            "outcomes": [asdict(outcome) for outcome in outcomes],
        }
        with (output / "runs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(
            f"seed={seed} {variant.name:16s} {cell.name:18s} valid={valid} "
            f"good={summary['slo_attainment']:.3f} tok/s={summary['output_tokens_per_s']:.0f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen2.5-0.5b.yaml"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--vllm", default="vllm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = Experiment.model_validate(yaml.safe_load(args.experiment.read_text(encoding="utf-8")))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "environment": environment(),
        "experiment": experiment.model_dump(mode="json"),
        "service": ServiceConfig.load(args.config).model_dump(mode="json"),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    variants = [
        Variant(
            name,
            "vllm" if spec.engine == "vllm" else "minivllm",
            tuple(spec.overrides.items()),
            spec.args,
        )
        for name, spec in experiment.variants.items()
    ]
    for seed in experiment.seeds:
        order = list(variants)
        random.Random(seed).shuffle(order)
        for variant in order:
            stem = f"{variant.name}-{seed}"
            trace, log = args.output / f"{stem}.trace.jsonl", args.output / f"{stem}.log"
            with running(variant, args.config, args.model_path, trace, log, args.vllm) as base_url:
                asyncio.run(measure(base_url, variant, str(args.model_path), experiment, seed, args.output))


if __name__ == "__main__":
    main()
