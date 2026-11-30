from __future__ import annotations

import threading
import time

from minivllm.types import FinishReason
from tests.helpers import FakeRunner, GatedRunner, fake_engine, request
from tests.servers import eventually


def now_request(prompt, count, timeout=30.0):
    return request(prompt, count, now=time.monotonic(), timeout=timeout)


def test_concurrent_submit_and_cancel_storm():
    engine = fake_engine(clock=time.monotonic, max_waiting=1000)
    engine.start()
    results = []

    def client(index):
        for turn in range(20):
            handle = engine.submit(now_request([2 + index], 1 + turn % 16))
            if turn % 3 == 0:
                engine.cancel(handle.request_id)
            results.append((turn, handle.collect(10)))

    threads = [threading.Thread(target=client, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert engine.shutdown()
    assert len(results) == 160
    for turn, (events, terminal) in results:
        assert terminal.sampled_tokens == len(events)
        if turn % 3:
            assert terminal.reason is FinishReason.LENGTH
            assert len(events) == 1 + turn % 16
    engine.pool.check()
    assert engine.pool.stats().live == 0


def test_idle_engine_does_not_spin():
    engine = fake_engine(clock=time.monotonic)
    engine.start()
    calls = 0
    original = engine._step

    def counted():
        nonlocal calls
        calls += 1
        return original()

    engine._step = counted
    time.sleep(1.2)
    assert calls <= 3
    engine.shutdown()


def test_waiting_deadline_wakes_the_engine():
    runner = FakeRunner()
    engine = fake_engine(runner, clock=time.monotonic)
    engine.start()
    expired = engine.submit(now_request([2], 3, timeout=-1.0))
    assert expired.collect(2)[1].reason is FinishReason.DEADLINE
    assert runner.plans == []
    engine.shutdown()


def test_hung_step_is_reported_as_stalled():
    runner = GatedRunner()
    engine = fake_engine(runner, clock=time.monotonic, step_timeout_s=0.2)
    engine.start()
    handle = engine.submit(now_request([2], 1))
    eventually(lambda: engine.health().stalled)
    assert not engine.health().ready
    assert not engine.shutdown(0.0, 0.1)
    runner.release.set()
    assert handle.collect(5)[1].reason is FinishReason.CANCELLED
    eventually(lambda: engine.health().state == "stopped")


def test_shutdown_cancels_after_the_drain_window():
    engine = fake_engine(FakeRunner(), clock=time.monotonic)
    runner = engine._runner
    runner.before = lambda _plan: time.sleep(0.05)
    engine.start()
    handle = engine.submit(now_request([2], 32))
    started = time.monotonic()
    assert engine.shutdown(drain_timeout=0.3)
    assert time.monotonic() - started < 1.5
    assert handle.collect(1)[1].reason is FinishReason.CANCELLED
