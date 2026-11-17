from __future__ import annotations

import pytest
import torch

from minivllm.errors import ModelLoadError
from minivllm.model.qwen2 import Qwen2Model, random_state
from minivllm.types import Row, SamplingParams, StepPlan
from tests.helpers import TINY, output, request, run_all, tiny_engine, tiny_runner
from tests.oracle import hf_greedy, hf_logits, hf_model


@pytest.fixture(scope="module")
def reference():
    return hf_model(TINY, random_state(TINY, 0))


def prompt_of(length, seed=0):
    return torch.randint(0, TINY.vocab_size, (length,), generator=torch.Generator().manual_seed(seed)).tolist()


def chunked_logits(runner, tokens, chunks, table):
    done, pieces = 0, []
    for count in chunks:
        new = done + count
        pages = tuple(table[: -(-new // runner.store.block_size)])
        row = Row("r", 1, done, new, tuple(tokens[done:new]), pages, True, 0, SamplingParams(), 0)
        pieces.append(runner.all_logits(StepPlan(1, "e", (row,), count)))
        done = new
    assert done == len(tokens)
    return torch.cat(pieces)


@pytest.mark.parametrize("length", [1, 3, 4, 5, 8, 47, 200])
@pytest.mark.parametrize("chunk", [1, 3, 5, 1000])
def test_every_position_matches_the_reference(reference, length, chunk):
    tokens = prompt_of(length, seed=length)
    chunks = [min(chunk, length - start) for start in range(0, length, chunk)]
    table = torch.randperm(64, generator=torch.Generator().manual_seed(1)).tolist()
    actual = chunked_logits(tiny_runner(), tokens, chunks, table)
    expected = hf_logits(reference, tokens)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_concurrent_greedy_generation_matches_the_reference(reference):
    prompts = [prompt_of(length, seed=length) for length in (1, 3, 4, 5, 8, 9, 17, 30)]
    engine = tiny_engine()
    handles = [engine.submit(request(prompt, 12)) for prompt in prompts]
    run_all(engine)
    for prompt, handle in zip(prompts, handles, strict=True):
        tokens, terminal = output(handle)
        assert tokens == hf_greedy(reference, prompt, 12)
        assert terminal.reason == "completed_length"
    assert engine.pool.stats().live == 0
