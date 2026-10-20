from __future__ import annotations

import pytest

from minivllm.cache.pool import BlockPool
from minivllm.cache.prefix import PrefixCache


@pytest.fixture
def cache():
    pool = BlockPool(16)
    pool.reserve(0, 16)
    return pool, PrefixCache(pool, 4, "model", 64)


def fill(pool, cache, prompt, scope="a"):
    blocks = pool.allocate(-(-len(prompt) // 4))
    cache.publish(scope, prompt, blocks)
    pool.release(blocks)
    cache.check()
    return blocks


@pytest.mark.parametrize(("length", "reused"), [(3, 0), (4, 0), (5, 1), (8, 1), (9, 2), (16, 3)])
def test_last_prompt_token_is_always_recomputed(cache, length, reused):
    pool, prefix = cache
    prompt = list(range(length))
    fill(pool, prefix, prompt)
    assert len(prefix.acquire("a", prompt)) == reused


def test_scopes_are_isolated(cache):
    pool, prefix = cache
    fill(pool, prefix, list(range(12)))
    assert prefix.acquire("b", list(range(12))) == []


def test_same_suffix_under_a_different_parent_misses(cache):
    pool, prefix = cache
    fill(pool, prefix, [1, 1, 1, 1, 2, 2, 2, 2, 3])
    assert len(prefix.acquire("a", [9, 9, 9, 9, 2, 2, 2, 2, 3])) == 0


def test_partial_blocks_are_not_shared(cache):
    pool, prefix = cache
    blocks = fill(pool, prefix, list(range(7)))
    assert prefix.acquire("a", [0, 1, 2, 3, 4, 5, 9, 9, 9]) == blocks[:1]
