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


def test_eviction_removes_exact_entries_leaf_first(cache):
    pool, prefix = cache
    blocks = fill(pool, prefix, list(range(13)))
    pool.allocate(14)
    prefix.check()
    assert prefix.acquire("a", list(range(13))) == blocks[:2]
    pool.check()


def test_full_eviction_clears_metadata(cache):
    pool, prefix = cache
    fill(pool, prefix, list(range(13)))
    pool.evict_all_idle()
    assert prefix.node_count == 0
    prefix.check()


def test_pinned_hits_survive_pressure(cache):
    pool, prefix = cache
    fill(pool, prefix, list(range(9)))
    pinned = prefix.acquire("a", list(range(9)))
    pool.allocate(14)
    assert all(pool.referenced(block) for block in pinned)
    assert not set(pinned) & set(pool._free)
    pool.check()


def test_metadata_is_bounded():
    pool = BlockPool(32)
    pool.reserve(0, 32)
    prefix = PrefixCache(pool, 4, "model", 3)
    fill(pool, prefix, list(range(24)))
    assert prefix.node_count == 3


def test_duplicate_publication_keeps_the_first_copy(cache):
    pool, prefix = cache
    prompt = list(range(9))
    first, second = pool.allocate(3), pool.allocate(3)
    assert prefix.publish("a", prompt, first) == 2
    assert prefix.publish("a", prompt, second) == 0
    pool.release(second)
    assert prefix.acquire("a", prompt) == first[:2]
    pool.check()
