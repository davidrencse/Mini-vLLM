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


def test_admission_prevents_growth_deadlock():
    engine = fake_engine(num_blocks=10, max_active=4)
    handles = [engine.submit(request([2] * 4, 32)) for _ in range(4)]
    engine.step()
    assert engine.scheduler.active_count == 1
    run_all(engine)
    assert all(output(handle)[1].reason.successful for handle in handles)


@pytest.mark.parametrize(
    ("spec", "code"),
    [
        (request([], 1), "empty_prompt"),
        (request([1], 0), "invalid_request"),
        (request([1], 33), "invalid_request"),
        (request([1] * 40, 30), "context_length_exceeded"),
        (request([97], 1), "invalid_token_id"),
        (request([-1], 1), "invalid_token_id"),
        (request([1] * 30, 20), "exceeds_kv_capacity"),
        (request([1], 1, sampling=SamplingParams(temperature=float("nan"))), "invalid_request"),
        (request([1], 1, sampling=SamplingParams(temperature=1, top_p=0)), "invalid_request"),
        (request([1], 1, timeout=float("inf")), "invalid_request"),
    ],
)
def test_invalid_requests_are_rejected_up_front(spec, code):
    engine = fake_engine(num_blocks=8)
    with pytest.raises(InvalidRequest) as failure:
        engine.submit(spec)
    assert failure.value.code == code
    assert not engine.step()


def test_queue_bounds_and_id_reuse():
    engine = fake_engine(max_waiting=2, max_waiting_tokens=10)
    first = request([2] * 6, 1)
    engine.submit(first)
    with pytest.raises(Overloaded, match="token"):
        engine.submit(request([2] * 6, 1))
    engine.submit(request([2], 1))
    with pytest.raises(Overloaded, match="queue"):
        engine.submit(request([2], 1))
    with pytest.raises(InvalidRequest):
        engine.submit(first)
    run_all(engine)
    with pytest.raises(InvalidRequest):
        engine.submit(first)
    engine.submit(request([2] * 6, 1))


def test_cancel_waiting_and_active_release_everything():
    engine = fake_engine(max_active=1, step_token_budget=16)
    active = engine.submit(request([2] * 6, 20))
    waiting = engine.submit(request([2], 1))
    engine.step()
    assert engine.cancel(waiting.request_id)
    engine.step()
    assert output(waiting)[1].reason is FinishReason.CANCELLED
    engine.cancel(active.request_id)
    assert not engine.step()
    assert output(active)[1].reason is FinishReason.CANCELLED
    stats = engine.pool.stats()
    assert (stats.live, stats.credits, stats.free) == (0, 0, stats.total)
    assert not engine.cancel(active.request_id)
    assert not engine.cancel("unknown")


def test_cancel_during_a_step_discards_the_sample():
    runner = FakeRunner()
    engine = fake_engine(runner)
    handle = engine.submit(request([2], 10))
    engine.step()
    engine.step()

    def cancel(_plan):
        engine.cancel(handle.request_id)
        assert engine.pool.stats().live == 1

    runner.before = cancel
    engine.step()
    tokens, terminal = output(handle)
    assert len(tokens) == terminal.sampled_tokens == 2
    assert terminal.reason is FinishReason.CANCELLED
    assert engine.pool.stats().live == 0


def test_deadlines_apply_to_waiting_active_and_in_flight():
    clock, runner = VirtualClock(), FakeRunner()
    engine = fake_engine(runner, clock=clock, max_active=1)
    active = engine.submit(request([2], 10, timeout=5))
    waiting = engine.submit(request([2], 10, timeout=2))
    engine.step()
    clock.advance(3)
    engine.step()
    assert output(waiting)[1].reason is FinishReason.DEADLINE
    runner.before = lambda _plan: clock.advance(3)
    engine.step()
    tokens, terminal = output(active)
    assert len(tokens) == 2
    assert terminal.reason is FinishReason.DEADLINE


def test_slow_consumer_is_cancelled_without_blocking_others():
    engine = fake_engine(max_output_events=3)
    slow = engine.submit(request([2], 10))
    fast = engine.submit(request([2], 10))
    received = []
    terminal = None
    while terminal is None:
        engine.step()
        events, terminal = fast.drain()
        received += events
    assert len(received) == 10
    tokens, terminal = output(slow)
    assert len(tokens) == 3
    assert (terminal.reason, terminal.error_code) == (FinishReason.CANCELLED, "slow_consumer")
    assert terminal.dropped_events == 1
