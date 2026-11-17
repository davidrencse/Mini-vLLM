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


def test_eos_matches_the_reference(reference):
    prompt = prompt_of(9)
    free = hf_greedy(reference, prompt, 12)
    eos = free[5]
    engine = tiny_engine(eos=(eos,))
    handle = engine.submit(request(prompt, 12))
    run_all(engine)
    tokens, terminal = output(handle)
    assert tokens == hf_greedy(reference, prompt, 12, eos=(eos,))
    assert tokens[-1] == eos
    assert terminal.reason == "completed_eos"


def test_strict_state_mapping():
    device, dtype = torch.device("cpu"), torch.float32
    state = random_state(TINY, 0)
    missing = {name: tensor for name, tensor in state.items() if name != "model.norm.weight"}
    with pytest.raises(ModelLoadError, match="missing"):
        Qwen2Model(TINY, missing, 64, dtype, device)
    with pytest.raises(ModelLoadError, match="unexpected"):
        Qwen2Model(TINY, {**state, "lm_head.weight": state["model.embed_tokens.weight"]}, 64, dtype, device)
    with pytest.raises(ModelLoadError, match="shapes"):
        Qwen2Model(TINY, {**state, "model.norm.weight": torch.ones(3)}, 64, dtype, device)
    with pytest.raises(ModelLoadError, match="max_context"):
        Qwen2Model(TINY, state, TINY.max_positions + 1, dtype, device)


def test_untied_head_is_used():
    geometry = TINY.model_copy(update={"tie_word_embeddings": False})
    state = random_state(geometry, 3)
    model = Qwen2Model(geometry, state, 64, torch.float32, torch.device("cpu"))
    torch.testing.assert_close(model.lm_head, state["lm_head.weight"])
    assert model.lm_head is not model.embedding
