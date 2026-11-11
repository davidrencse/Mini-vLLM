from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from minivllm.config import BatchPolicy
from minivllm.types import FinishReason
from tests.helpers import FakeRunner, VirtualClock, fake_engine, request

actions = st.lists(
    st.one_of(
        st.tuples(st.just("submit"), st.integers(1, 40), st.integers(1, 20), st.integers(0, 3)),
        st.tuples(st.just("cancel"), st.integers(0, 40), st.just(0), st.just(0)),
        st.tuples(st.just("step"), st.integers(1, 6), st.just(0), st.just(0)),
        st.tuples(st.just("expire"), st.integers(1, 30), st.just(0), st.just(0)),
    ),
    min_size=1,
    max_size=60,
)


@settings(max_examples=200, deadline=None)
@given(
    script=actions,
    policy=st.sampled_from(list(BatchPolicy)),
    num_blocks=st.integers(16, 40),
    block_size=st.sampled_from([1, 3, 4, 16]),
    max_active=st.integers(1, 5),
    slack=st.integers(1, 12),
    chunk=st.integers(1, 9),
    prefix_cache=st.booleans(),
    seed=st.integers(0, 2**16),
)
def test_random_traffic_preserves_every_invariant(
    script, policy, num_blocks, block_size, max_active, slack, chunk, prefix_cache, seed
):
    rng = random.Random(seed)
    clock = VirtualClock()
    runner = FakeRunner(lambda _plan, _row: rng.choice([1, 5, 6, 7, 8, 9]))
    engine = fake_engine(
        runner,
        num_blocks=num_blocks,
        clock=clock,
        policy=policy,
        block_size=block_size,
        max_active=max_active,
        step_token_budget=max_active + slack,
        max_prefill_chunk=chunk,
        prefix_cache=prefix_cache,
        max_context=64,
    )
    handles = []

    def advance() -> bool:
        before = {s.generation: s.computed for s in engine.scheduler.active()}
        launched = len(runner.plans)
        worked = engine.step()
        engine.pool.check()
        if engine.prefix_cache is not None:
            engine.prefix_cache.check()
        for sequence in engine.scheduler.active():
            assert 0 <= sequence.computed <= sequence.known_len
            assert len(sequence.block_ids) <= sequence.credit
            if sequence.output_ids:
                assert sequence.computed == sequence.known_len - 1
                if launched < len(runner.plans) and policy is not BatchPolicy.FULL_PREFILL:
                    assert sequence.computed > before.get(sequence.generation, -1)
            else:
                assert sequence.computed <= sequence.prompt_len
        for plan in runner.plans[launched:]:
            assert plan.total_q <= engine.config.step_query_cap
        return worked
