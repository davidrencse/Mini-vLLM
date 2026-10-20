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
