from __future__ import annotations

import pytest

from minivllm.batch import build_plan, validate_plan
from minivllm.config import BatchPolicy
from minivllm.errors import EngineFailure, EngineUnavailable, InvalidRequest, InvariantViolation, Overloaded
from minivllm.types import FinishReason, SamplingParams
from tests.helpers import FakeRunner, VirtualClock, fake_engine, output, request, run_all, tiny_engine


def spans(plan):
    return [(row.old_computed, row.new_computed) for row in plan.rows]


def test_documented_token_lifecycle():
    runner = FakeRunner()
    engine = fake_engine(runner, max_prefill_chunk=2)
    handle = engine.submit(request([5] * 5, 3))
    run_all(engine)
    assert [spans(plan)[0] for plan in runner.plans] == [(0, 2), (2, 4), (4, 5), (5, 6), (6, 7)]
    assert [plan.rows[0].should_sample for plan in runner.plans] == [False, False, True, True, True]
    assert [plan.rows[0].input_ids for plan in runner.plans[3:]] == [(10,), (11,)]
    tokens, terminal = output(handle)
    assert tokens == [10, 11, 12]
    assert terminal.reason is FinishReason.LENGTH
    assert handle.drain() == ([], None)


@pytest.mark.parametrize(
    ("limit", "eos_index", "expected"),
    [
        (1, None, (1, FinishReason.LENGTH)),
        (4, 0, (1, FinishReason.EOS)),
        (4, 3, (4, FinishReason.EOS)),
        (4, None, (4, FinishReason.LENGTH)),
    ],
)
def test_termination(limit, eos_index, expected):
    runner = FakeRunner(lambda _plan, row: 1 if row.output_index == eos_index else 9)
    engine = fake_engine(runner)
    handle = engine.submit(request([2, 3], limit))
    run_all(engine)
    tokens, terminal = output(handle)
    assert (len(tokens), terminal.reason) == expected
    assert terminal.sampled_tokens == len(tokens)
    assert len(runner.plans) == len(tokens)


def test_ignore_eos_runs_to_the_limit():
    engine = fake_engine(FakeRunner(lambda _plan, _row: 1))
    handle = engine.submit(request([2], 5, sampling=SamplingParams(ignore_eos=True)))
    run_all(engine)
    assert output(handle)[1].reason is FinishReason.LENGTH


def test_new_requests_join_without_waiting_for_the_batch():
    runner = FakeRunner()
    engine = fake_engine(runner)
    engine.submit(request([2], 20))
    engine.step()
    engine.step()
    late = engine.submit(request([3], 1))
    engine.step()
    assert len(runner.plans[-1].rows) == 2
    assert output(late)[1].reason is FinishReason.LENGTH


def test_fixed_policy_locks_membership():
    runner = FakeRunner()
    engine = fake_engine(runner, policy=BatchPolicy.FIXED)
    engine.submit(request([2], 5))
    engine.step()
    engine.submit(request([3], 1))
    for _ in range(4):
        engine.step()
        assert len(runner.plans[-1].rows) == 1
        assert runner.plans[-1].rows[0].input_ids != (3,)
    engine.step()
    assert runner.plans[-1].rows[0].input_ids == (3,)


def test_full_prefill_policy_separates_phases():
    runner = FakeRunner()
    engine = fake_engine(runner, policy=BatchPolicy.FULL_PREFILL)
    engine.submit(request([2], 5))
    engine.step()
    engine.submit(request([3] * 40, 2))
    engine.step()
    assert spans(runner.plans[-1]) == [(0, 40)]
    engine.step()
    assert len(runner.plans[-1].rows) == 2


def test_minimum_budget_still_rotates_prefill():
    runner = FakeRunner()
    engine = fake_engine(runner, max_active=4, step_token_budget=5, max_prefill_chunk=8)
    engine.submit(request([2], 30))
    engine.step()
    for _ in range(3):
        engine.submit(request([3] * 20, 1))
    for _ in range(3):
        engine.step()
        assert sum(row.q for row in runner.plans[-1].rows) == 5
        assert runner.plans[-1].rows[0].output_index > 0
    served = {row.request_id for plan in runner.plans[-3:] for row in plan.rows if row.output_index == 0}
    assert len(served) == 3


def test_strict_fifo_head_blocks_smaller_requests():
    engine = fake_engine(num_blocks=8)
    engine.submit(request([2] * 12, 8))
    engine.step()
    big = engine.submit(request([2] * 20, 4))
    small = engine.submit(request([2], 1))
    engine.step()
    assert engine.scheduler.waiting_count == 2
    run_all(engine)
    assert output(big)[1].reason.successful
    assert output(small)[1].reason.successful
