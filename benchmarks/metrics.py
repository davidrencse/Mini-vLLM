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


def token_gaps(outcomes: Sequence[Outcome]) -> list[float]:
    return [
        later - earlier
        for outcome in outcomes
        if outcome.success
        for earlier, later in zip(outcome.token_times_s, outcome.token_times_s[1:], strict=False)
    ]


def summarize(outcomes: Sequence[Outcome], slo: SLO, window_s: float) -> dict[str, object]:
    good = sum(slo.met(outcome) for outcome in outcomes)
    ends = [outcome.finished_s for outcome in outcomes if outcome.finished_s is not None]
    span = max([window_s, *ends])
    delivered = sum(len(outcome.token_times_s) for outcome in outcomes)
    reasons: dict[str, int] = {}
    for outcome in outcomes:
        reasons[outcome.reason] = reasons.get(outcome.reason, 0) + 1
    return {
        "offered": len(outcomes),
        "completed": sum(outcome.success for outcome in outcomes),
        "reasons": reasons,
        "slo_attainment": good / len(outcomes) if outcomes else None,
        "goodput_rps": good / window_s,
        "completed_rps": sum(outcome.success for outcome in outcomes) / span,
        "output_tokens_per_s": delivered / span,
        "wall_s": span,
        "ttft_s": percentiles([v for o in outcomes if (v := o.ttft_s) is not None]),
        "tpot_s": percentiles([v for o in outcomes if (v := o.tpot_s) is not None]),
        "token_gap_s": percentiles(token_gaps(outcomes)),
        "e2e_s": percentiles([v for o in outcomes if (v := o.e2e_s) is not None]),
        "send_lag_s": percentiles([o.sent_s - o.scheduled_s for o in outcomes]),
        "cached_prompt_fraction": sum(o.cached_tokens for o in outcomes)
        / max(1, sum(o.prompt_tokens for o in outcomes)),
    }


def paired_interval(
    baseline: Sequence[float], candidate: Sequence[float], seed: int = 0, samples: int = 10000
) -> dict[str, float | int]:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired comparison requires equally sized non-empty runs")
    differences = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, (samples, len(differences))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"runs": len(differences), "mean": float(differences.mean()), "low": float(low), "high": float(high)}
