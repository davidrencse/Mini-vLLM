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
