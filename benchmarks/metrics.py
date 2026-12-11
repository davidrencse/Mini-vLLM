from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Outcome:
    index: int
    category: str
    prompt_tokens: int
    requested_tokens: int
    scheduled_s: float
    sent_s: float
    finished_s: float | None
    token_times_s: tuple[float, ...]
    success: bool
    reason: str
    cached_tokens: int = 0

    @property
    def ttft_s(self) -> float | None:
        return self.token_times_s[0] - self.sent_s if self.success and self.token_times_s else None

    @property
    def tpot_s(self) -> float | None:
        if not self.success or len(self.token_times_s) < 2:
            return None
        return (self.token_times_s[-1] - self.token_times_s[0]) / (len(self.token_times_s) - 1)

    @property
    def e2e_s(self) -> float | None:
        return self.finished_s - self.sent_s if self.success and self.finished_s is not None else None


@dataclass(frozen=True, slots=True)
class SLO:
    ttft_s: float
    tpot_s: float
    e2e_s: float

    def met(self, outcome: Outcome) -> bool:
        ttft, tpot, e2e = outcome.ttft_s, outcome.tpot_s, outcome.e2e_s
        if ttft is None or e2e is None or ttft > self.ttft_s or e2e > self.e2e_s:
            return False
        return tpot is None or tpot <= self.tpot_s


def percentiles(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    p50, p95, p99 = np.percentile(np.asarray(values), [50, 95, 99])
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
    }
