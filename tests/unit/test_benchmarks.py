from __future__ import annotations

import pytest

from benchmarks.client import _Reader
from benchmarks.metrics import SLO, Outcome, paired_interval, summarize
from benchmarks.workload import generate

LIMITS = SLO(ttft_s=0.5, tpot_s=0.1, e2e_s=5)


def outcome(times, *, success=True, finished=None, sent=0.0):
    end = finished if finished is not None else (times[-1] if times else None)
    return Outcome(0, "short", 10, 4, sent, sent, end, tuple(times), success, "r")


def test_metric_definitions():
    item = outcome([1.2, 1.3, 1.5], sent=1.0, finished=1.6)
    assert item.ttft_s == pytest.approx(0.2)
    assert item.tpot_s == pytest.approx(0.15)
    assert item.e2e_s == pytest.approx(0.6)


def test_one_token_responses_are_exempt_from_tpot():
    assert outcome([0.1]).tpot_s is None
    assert LIMITS.met(outcome([0.1]))


def test_failures_stay_in_the_denominator():
    outcomes = [
        outcome([0.1, 0.15]),
        outcome([0.1, 0.15], success=False),
        outcome([], success=False),
        outcome([0.9]),
    ]
    summary = summarize(outcomes, LIMITS, 2.0)
    assert summary["slo_attainment"] == 0.25
    assert summary["goodput_rps"] == 0.5
    assert summary["ttft_s"]["count"] == 2
