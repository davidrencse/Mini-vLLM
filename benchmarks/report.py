from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.metrics import paired_interval

METRICS: dict[str, tuple[str, ...]] = {
    "slo_attainment": ("slo_attainment",),
    "goodput_rps": ("goodput_rps",),
    "output_tokens_per_s": ("output_tokens_per_s",),
    "ttft_p50_s": ("ttft_s", "p50"),
    "ttft_p95_s": ("ttft_s", "p95"),
    "tpot_p50_s": ("tpot_s", "p50"),
    "token_gap_p99_s": ("token_gap_s", "p99"),
    "e2e_p95_s": ("e2e_s", "p95"),
    "cached_prompt_fraction": ("cached_prompt_fraction",),
}


def _pick(summary: dict[str, Any], path: tuple[str, ...]) -> float | None:
    value: Any = summary
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return None if value is None else float(value)


def capacity(directory: Path) -> dict[str, dict[str, float]]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    block_size = manifest["service"]["engine"]["block_size"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(directory.glob("*.trace.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        grouped[path.name.rsplit("-", 1)[0]].extend(records)
    report = {}
    for name, records in sorted(grouped.items()):
        busy = [record for record in records if record["active"]]
        credits = sum(record["credits"] for record in busy) * block_size
        live = sum(record["live_blocks"] for record in busy) * block_size
        committed = sum(record["committed_tokens"] for record in busy)
        host = [r["schedule_s"] + r["build_s"] + r["commit_s"] for r in records]
        report[name] = {
            "steps": len(records),
            "reserved_slots_mean": credits / len(busy),
            "occupied_slots_mean": live / len(busy),
            "committed_slots_mean": committed / len(busy),
            "occupied_over_reserved": live / credits,
            "tail_waste_fraction": sum(record["tail_slots"] for record in busy) / live,
            "decode_rows_mean": float(np.mean([record["decode_rows"] for record in records])),
            "prefill_steps_fraction": float(np.mean([record["prefill_rows"] > 0 for record in records])),
            "scheduler_overhead_p50_ms": 1e3 * float(np.median(host)),
            "launch_p50_ms": 1e3 * float(np.median([record["launch_s"] for record in records])),
            "device_p50_ms": 1e3 * float(np.median([record["device_s"] for record in records])),
        }
    return report


def build(directory: Path, baseline: str) -> dict[str, Any]:
    runs: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    invalid = []
    for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["valid"]:
            runs[record["cell"]][record["variant"]][record["seed"]] = record["summary"]
        else:
            invalid.append([record["variant"], record["cell"], record["seed"]])
    cells: dict[str, Any] = {}
    for cell, variants in sorted(runs.items()):
        cells[cell] = {}
        for variant, seeds in sorted(variants.items()):
            entry: dict[str, Any] = {
                "runs": len(seeds),
                "offered": sum(summary["offered"] for summary in seeds.values()),
                "completed": sum(summary["completed"] for summary in seeds.values()),
            }
            for metric, path in METRICS.items():
                values = {seed: _pick(summary, path) for seed, summary in seeds.items()}
                present = [value for value in values.values() if value is not None]
                if not present:
                    continue
                entry[metric] = {"mean": float(np.mean(present)), "min": min(present), "max": max(present)}
                if variant != baseline and baseline in variants:
                    pairs = [
                        (reference, value)
                        for seed, value in values.items()
                        if value is not None
                        and seed in variants[baseline]
                        and (reference := _pick(variants[baseline][seed], path)) is not None
                    ]
                    if pairs:
                        entry[metric]["difference"] = paired_interval(
                            [reference for reference, _ in pairs], [value for _, value in pairs]
                        )
            cells[cell][variant] = entry
    return {"baseline": baseline, "invalid_runs": invalid, "cells": cells, "capacity": capacity(directory)}
