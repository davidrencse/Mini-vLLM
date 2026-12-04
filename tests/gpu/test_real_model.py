from __future__ import annotations

import time

import pytest
import torch

from minivllm.attention.base import KVStore
from minivllm.config import BackendName, EngineConfig, ModelGeometry, read_json
from minivllm.engine import Engine
from minivllm.model.qwen2 import Qwen2Model, load_state
from minivllm.model.runner import ModelRunner
from minivllm.offline import generate
from minivllm.runtime import build_runner, make_backend, size_pool
from minivllm.tokenizer import Tokenizer, load_eos_ids
from minivllm.types import Row, SamplingParams, StepPlan
from tests.oracle import hf_logits

NEAR_TIE = 0.25
BF16_MEAN_ERROR = 0.1
BF16_MAX_ERROR = 3.2
FP32_ERROR = 1e-3
TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Water boils at",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who " * 8,
    "1, 2, 3, 4, 5,",
    "List three primary colors:",
    "The quick brown fox jumps over the lazy dog. " * 40,
    "Translate to Spanish: good morning ->",
]


@pytest.fixture(scope="module")
def tokenizer(checkpoint):
    return Tokenizer(checkpoint)


def make_engine(model, checkpoint, backend, num_blocks=2048, **overrides):
    config = EngineConfig(backend=backend, num_blocks=num_blocks, **overrides)
    runner = build_runner(model, config, num_blocks)
    vocab = model.geometry.vocab_size
    eos = load_eos_ids(checkpoint, vocab)
    return Engine(config, runner, num_blocks=num_blocks, vocab_size=vocab, eos_ids=eos, model_revision="pinned")


def chunked_logits(model, backend, tokens, chunk):
    store = KVStore(model.geometry, 128, 16, model.dtype, model.device)
    runner = ModelRunner(model, store, make_backend(backend, store))
    table = torch.randperm(128).tolist()
    pieces = []
    for start in range(0, len(tokens), chunk):
        end = min(start + chunk, len(tokens))
        pages = tuple(table[: -(-end // 16)])
        row = Row("r", 1, start, end, tuple(tokens[start:end]), pages, True, 0, SamplingParams(), 0)
        pieces.append(runner.all_logits(StepPlan(1, "e", (row,), end - start)))
    return torch.cat(pieces).float()


def assert_greedy_equivalent(reference, prompt, tokens, expected):
    if list(tokens) == list(expected):
        return
    split = next(i for i, pair in enumerate(zip(tokens, expected, strict=False)) if pair[0] != pair[1])
    logits = hf_logits(reference, [*prompt, *expected[:split]])[-1].float()
    gap = float(logits.max() - logits[tokens[split]])
    assert gap <= NEAR_TIE, f"diverged at {split} with a margin of {gap}"


@pytest.mark.parametrize(("length", "chunk"), [(1, 1), (15, 4), (16, 16), (17, 5), (33, 32), (600, 128)])
def test_logits_match_the_reference(model, reference, tokenizer, backend, length, chunk):
    tokens = tokenizer.encode(" ".join(TEXTS))[:length]
    assert len(tokens) == length
    actual = chunked_logits(model, backend, tokens, chunk)
    expected = hf_logits(reference, tokens).float()
    error = (actual - expected).abs()
    assert torch.isfinite(actual).all()
    assert error.mean() < BF16_MEAN_ERROR
    assert error.max() < BF16_MAX_ERROR
    top = expected.topk(2).values
    decisive = top[:, 0] - top[:, 1] > NEAR_TIE
    assert torch.equal(actual.argmax(-1)[decisive], expected.argmax(-1)[decisive])


def test_full_precision_logits_match_exactly(checkpoint, tokenizer):
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda:0")
    tokens = tokenizer.encode(" ".join(TEXTS))[:300]
    loaded = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).to(device).eval()
    expected = hf_logits(loaded, tokens)
    del loaded
    geometry = ModelGeometry.from_hf(read_json(checkpoint / "config.json"))
    state = load_state(checkpoint / "model.safetensors", device)
    exact = Qwen2Model(geometry, state, 2048, torch.float32, device)
    actual = chunked_logits(exact, BackendName.REFERENCE, tokens, 37)
    torch.testing.assert_close(actual, expected, atol=FP32_ERROR, rtol=0)
