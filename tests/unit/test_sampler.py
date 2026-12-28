from __future__ import annotations

import pytest
import torch

from minivllm.sampler import _descending, _draw, greedy, nucleus, sample, uniform
from minivllm.types import NONFINITE_TOKEN, SamplingParams


def draw(logits, temperature, top_p, value):
    return int(
        nucleus(
            torch.tensor([logits]), torch.tensor([temperature]), torch.tensor([top_p]), torch.tensor([value])
        ).item()
    )


def test_greedy_ties_choose_the_lowest_id():
    assert greedy(torch.tensor([[1.0, 3.0, 3.0], [2.0, 2.0, 1.0]])).tolist() == [1, 0]


def test_nucleus_keeps_the_crossing_token():
    logits = torch.tensor([0.5, 0.3, 0.2]).log().tolist()
    assert {draw(logits, 1.0, 0.6, u / 100) for u in range(100)} == {0, 1}
    assert {draw(logits, 1.0, 0.5, u / 100) for u in range(100)} == {0}
    assert {draw(logits, 1.0, 1.0, u / 100) for u in range(100)} == {0, 1, 2}


def test_nucleus_always_keeps_one_token():
    assert draw([0.0, 5.0, 1.0], 1.0, 1e-9, 0.999999) == 1


def test_empirical_distribution_matches():
    probabilities = torch.tensor([0.1, 0.6, 0.3])
    count = 20000
    draws = torch.tensor([uniform(7, index) for index in range(count)], dtype=torch.float32)
    tokens = nucleus(probabilities.log().expand(count, 3), torch.ones(count), torch.ones(count), draws)
    observed = torch.bincount(tokens, minlength=3) / count
    torch.testing.assert_close(observed, probabilities, atol=0.015, rtol=0)


def test_sampling_is_independent_of_batch_composition():
    logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
    params = [SamplingParams(1.0, 0.9, seed) for seed in (1, 2, 3)]
    together = sample(logits, params, [4, 5, 6]).tolist()
    alone = [int(sample(logits[i : i + 1], [params[i]], [4 + i])) for i in range(3)]
    assert together == alone


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0, 6.0])
@pytest.mark.parametrize("top_p", [1e-6, 0.5, 0.9, 1.0])
def test_candidate_shortcut_matches_the_full_sort(scale, top_p):
    generator = torch.Generator().manual_seed(int(scale * 10))
    # Rounding creates many exact ties, as bfloat16 logits do.
    logits = (torch.randn(64, 5000, generator=generator) * scale * 4).round() / 4
    temperature, limit = torch.full((64,), 0.8), torch.full((64,), top_p)
    draws = torch.rand(64, generator=generator)
    probabilities = (logits / 0.8).softmax(-1)
    expected = _draw(*_descending(probabilities), limit, draws)
    assert torch.equal(nucleus(logits, temperature, limit, draws), expected)


def test_negative_infinity_is_flagged_for_stochastic_rows():
    logits = torch.tensor([[0.0, float("-inf")], [0.0, 1.0]])
    tokens = sample(logits, [SamplingParams(1.0, 0.9, 1)] * 2, [0, 0]).tolist()
    assert tokens[0] == NONFINITE_TOKEN
    assert tokens[1] in (0, 1)


def test_nonfinite_rows_are_flagged_without_affecting_others():
    logits = torch.tensor([[0.0, float("nan")], [0.0, 1.0], [float("inf"), 0.0]])
    assert sample(logits, [SamplingParams()] * 3, [0, 0, 0]).tolist() == [NONFINITE_TOKEN, 1, NONFINITE_TOKEN]


@pytest.mark.parametrize("seed", [0, 1, 2**64 - 1])
def test_uniform_is_deterministic_and_bounded(seed):
    values = [uniform(seed, index) for index in range(1000)]
    assert values == [uniform(seed, index) for index in range(1000)]
    assert all(0 <= value < 1 for value in values)
    assert len(set(values)) == 1000
