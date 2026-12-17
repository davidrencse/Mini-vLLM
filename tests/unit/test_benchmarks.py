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


def test_readers_count_tokens_not_packets():
    native = _Reader("native")
    native.feed('{"index":0,"token_id":5}', 1.0)
    native.feed('{"index":1,"token_id":6}', 1.0)
    assert not native.success
    native.feed('{"reason":"completed_eos","usage":{"cached_prompt_tokens":3}}', 1.1)
    assert (native.times, native.success, native.cached) == ([1.0, 1.0], True, 3)
    external = _Reader("vllm")
    external.feed('{"choices":[{"token_ids":[1,2],"text":"","finish_reason":null}]}', 2.0)
    external.feed('{"choices":[{"token_ids":[3],"text":"x","finish_reason":"length"}]}', 3.0)
    external.feed("[DONE]", 4.0)
    assert (external.times, external.success) == ([2.0, 2.0, 3.0], True)


def test_workloads_are_reproducible_and_admissible():
    for name in ("short", "long", "mixed", "shared_prefix"):
        first = generate(name, 7, 20, 5)
        assert first == generate(name, 7, 20, 5)
        assert first != generate(name, 8, 20, 5)
        assert all(len(item.prompt_ids) + item.max_new_tokens <= 2048 for item in first)
        assert all(0 <= item.arrival_s < 5 for item in first)
    assert len({item.prompt_ids[:1024] for item in generate("shared_prefix", 1, 50, 5)}) == 4


def test_paired_interval_brackets_a_constant_shift():
    result = paired_interval([1.0, 2.0, 3.0], [1.5, 2.5, 3.5])
    assert result["low"] == result["high"] == result["mean"] == 0.5
    with pytest.raises(ValueError, match="paired"):
        paired_interval([1.0], [])
