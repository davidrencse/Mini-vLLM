from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

VOCAB_LIMIT = 150000


@dataclass(frozen=True, slots=True)
class BenchRequest:
    index: int
    arrival_s: float
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    category: str


Shape = tuple[str, int, int]


def _short(_: np.random.Generator) -> Shape:
    return "short", 64, 32


def _long(_: np.random.Generator) -> Shape:
    return "long", 1536, 128


def _mixed(rng: np.random.Generator) -> Shape:
    if rng.random() < 0.8:
        return "short", int(rng.integers(32, 257)), int(rng.integers(16, 129))
    return "long", int(rng.integers(1024, 1665)), int(rng.integers(16, 129))


SHAPES: dict[str, Callable[[np.random.Generator], Shape]] = {
    "short": _short,
    "long": _long,
    "mixed": _mixed,
    "shared_prefix": lambda _: ("shared", 1088, 32),
}


def arrivals(rng: np.random.Generator, rate: float, duration_s: float, burst: int = 1) -> list[float]:
    times: list[float] = []
    now = 0.0
    while True:
        now += float(rng.exponential(burst / rate))
        if now >= duration_s:
            return times
        times.extend([now] * burst)


def generate(name: str, seed: int, rate: float, duration_s: float, burst: int = 1) -> list[BenchRequest]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, sum(name.encode())]))
    prefixes = [rng.integers(0, VOCAB_LIMIT, 1024).tolist() for _ in range(4)] if name == "shared_prefix" else []
    requests = []
    for index, arrival in enumerate(arrivals(rng, rate, duration_s, burst)):
        category, prompt, output = SHAPES[name](rng)
        ids = rng.integers(0, VOCAB_LIMIT, prompt).tolist()
        if prefixes:
            prefix = prefixes[int(rng.integers(len(prefixes)))]
            ids = prefix + ids[len(prefix) :]
        requests.append(BenchRequest(index, arrival, tuple(ids), output, category))
    return requests
