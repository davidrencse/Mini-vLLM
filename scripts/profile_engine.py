from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from minivllm.config import ServiceConfig
from minivllm.offline import generate
from minivllm.runtime import build_service
from minivllm.types import SamplingParams, StepRecord

SHAPES = {
    "single_short": (1, 64, 64),
    "batch_short": (32, 64, 64),
    "batch_long": (32, 1536, 64),
}


def summarize(records: list[StepRecord]) -> dict[str, float]:
    decode = [record for record in records if record.prefill_rows == 0]
    fields = ("schedule_s", "build_s", "launch_s", "wait_s", "commit_s", "device_s")
    summary = {
        field.replace("_s", "_ms"): 1e3 * statistics.median(getattr(r, field) for r in decode) for field in fields
    }
    host = ("schedule_s", "build_s", "launch_s", "wait_s", "commit_s")
    summary["step_ms"] = 1e3 * statistics.median(sum(getattr(r, field) for field in host) for r in decode)
    summary["decode_steps"] = len(decode)
    return {key: round(value, 4) for key, value in summary.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", action="append", choices=["paged", "reference"])
    parser.add_argument("--operators", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {}
    for backend in args.backend or ["paged", "reference"]:
        config = ServiceConfig.load(args.config, {"engine.backend": backend, "engine.trace_steps": 100000})
        service = build_service(config)
        generator = torch.Generator().manual_seed(0)
        for name, (rows, prompt, count) in SHAPES.items():
            prompts = [torch.randint(0, 150000, (prompt,), generator=generator).tolist() for _ in range(rows)]
            sampling = SamplingParams(ignore_eos=True)
            generate(service.engine, prompts, 4, sampling)
            service.engine.trace.clear()
            generate(service.engine, prompts, count, sampling)
            report[f"{backend}/{name}"] = summarize(list(service.engine.trace))
        if args.operators:
            activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
            with profile(activities=activities) as profiler:
                generate(service.engine, prompts, 8, SamplingParams(ignore_eos=True))
            print(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=25))
        service.engine.shutdown()
        del service
        torch.cuda.empty_cache()
    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
