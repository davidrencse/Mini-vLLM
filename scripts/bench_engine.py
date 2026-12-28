"""Fixed offline benchmark: wall-clock throughput and step latency per scenario.

Greedy token hashes are printed so that a change in output is visible next to a change in speed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmarks.workload import SHAPES
from minivllm.config import ServiceConfig
from minivllm.offline import generate
from minivllm.runtime import build_service
from minivllm.types import SamplingParams

GREEDY = SamplingParams(ignore_eos=True)
NUCLEUS = SamplingParams(temperature=0.8, top_p=0.9, seed=7, ignore_eos=True)
SCENARIOS = {
    "single": (1, 64, 128, GREEDY),
    "batch_short": (32, 64, 128, GREEDY),
    "batch_long": (32, 1536, 64, GREEDY),
    "batch_nucleus": (32, 64, 32, NUCLEUS),
}


def random_prompts(rows: int, length: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 150000, length).tolist() for _ in range(rows)]


def mixed_prompts(count: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 150000, SHAPES["mixed"](rng)[1]).tolist() for _ in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", action="append")
    parser.add_argument("--rows", type=int, help="override the batch size of the batch scenarios")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path, help="append one JSON line")
    args = parser.parse_args()
    overrides = {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in args.set)}
    began = time.perf_counter()
    service = build_service(ServiceConfig.load(args.config, {"engine.trace_steps": 100000, **overrides}))
    engine = service.engine
    report: dict[str, object] = {"label": args.label, "startup_s": round(time.perf_counter() - began, 1)}
    cases = {
        name: (random_prompts(rows if rows == 1 else args.rows or rows, length, 0), count, sampling)
        for name, (rows, length, count, sampling) in SCENARIOS.items()
    }
    cases["mixed_offline"] = (mixed_prompts(256, 1), 64, GREEDY)
    for name, (prompts, count, sampling) in cases.items():
        if args.only and name not in args.only:
            continue
        generate(engine, prompts[: engine.config.max_active], 4, sampling)
        walls, steps, hashes = [], [], set()
        for _ in range(args.repeats if name != "mixed_offline" else max(1, args.repeats - 1)):
            engine.trace.clear()
            torch.cuda.synchronize()
            start = time.perf_counter()
            done = generate(engine, prompts, count, sampling)
            walls.append(time.perf_counter() - start)
            starts = [(r.started_at, r.prefill_rows) for r in engine.trace]
            steps += [b[0] - a[0] for a, b in itertools.pairwise(starts) if a[1] == 0]
            hashes.add(hashlib.sha256(repr([c.token_ids for c in done]).encode()).hexdigest()[:10])
        wall = min(walls)  # interference from other processes only ever adds time
        report[name] = {
            "tok_s": round(len(prompts) * count / wall, 1),
            "median_tok_s": round(len(prompts) * count / statistics.median(walls), 1),
            "spread": round((max(walls) - min(walls)) / wall, 3),
            "decode_ms": round(1e3 * statistics.median(steps), 3) if steps else None,
            "decode_p10_ms": round(1e3 * sorted(steps)[len(steps) // 10], 3) if steps else None,
            "hash": "/".join(sorted(hashes)),
        }
    report["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
    text = json.dumps(report)
    print(text)
    if args.output is not None:
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
    engine.shutdown()


if __name__ == "__main__":
    main()
