from __future__ import annotations

import pytest

from minivllm.cache.pool import BlockPool
from minivllm.errors import CapacityError, InvariantViolation


def test_allocation_is_all_or_nothing():
    pool = BlockPool(4)
    pool.reserve(1, 4)
    pool.allocate(3)
    with pytest.raises(CapacityError):
        pool.allocate(2)
    assert pool.stats().free == 1
    pool.check()


def test_double_free_and_unknown_owner_are_rejected():
    pool = BlockPool(4)
    pool.reserve(1, 2)
    blocks = pool.allocate(2)
    pool.release(blocks)
    with pytest.raises(InvariantViolation):
        pool.release(blocks)
    pool.unreserve(1)
    with pytest.raises(InvariantViolation):
        pool.unreserve(1)
    pool.check()


def test_duplicate_blocks_in_one_release_are_rejected():
    pool = BlockPool(4)
    pool.reserve(1, 1)
    block = pool.allocate(1)
    with pytest.raises(InvariantViolation):
        pool.release(block * 2)
    pool.check()


def test_credits_are_bounded():
    pool = BlockPool(4)
    pool.reserve(1, 3)
    assert not pool.can_reserve(2)
    with pytest.raises(CapacityError):
        pool.reserve(2, 2)
    with pytest.raises(InvariantViolation):
        pool.reserve(1, 1)


def test_nothing_is_recycled_while_a_step_is_in_flight():
    pool = BlockPool(4)
    pool.reserve(1, 4)
    blocks = pool.allocate(2)
    pool.begin_step()
    for action in (lambda: pool.release(blocks), lambda: pool.allocate(1), lambda: pool.unreserve(1)):
        with pytest.raises(InvariantViolation):
            action()
    pool.end_step()
    pool.release(blocks)


def test_generation_changes_on_reuse():
    pool = BlockPool(1)
    pool.reserve(1, 1)
    first = pool.allocate(1)
    before = pool.generation(first[0])
    pool.release(first)
    assert pool.allocate(1) == first
    assert pool.generation(first[0]) == before + 1


def test_cached_blocks_become_idle_then_evictable():
    evicted = []
    pool = BlockPool(3)
    pool.set_eviction_listener(evicted.append)
    pool.reserve(1, 3)
    blocks = pool.allocate(2)
    for block in blocks:
        pool.mark_cached(block)
        assert not pool.writable(block)
    pool.release(blocks)
    assert (pool.stats().idle, pool.stats().free) == (2, 1)
    pool.acquire(blocks[:1])
    pool.allocate(2)
    assert evicted == [blocks[1]]
    pool.check()


def test_private_blocks_cannot_be_shared():
    pool = BlockPool(2)
    pool.reserve(1, 1)
    with pytest.raises(InvariantViolation):
        pool.acquire(pool.allocate(1))
