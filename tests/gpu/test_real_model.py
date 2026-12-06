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


def test_concurrent_greedy_matches_the_reference(model, reference, tokenizer, checkpoint, backend):
    engine = make_engine(model, checkpoint, backend)
    prompts = [tokenizer.encode(text) for text in TEXTS]
    completions = generate(engine, prompts, 32)
    eos = sorted(load_eos_ids(checkpoint, model.geometry.vocab_size))
    for prompt, completion in zip(prompts, completions, strict=True):
        ids = torch.tensor([prompt], device=reference.device)
        expected = reference.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=32,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=eos,
            pad_token_id=eos[0],
        )[0, len(prompt) :].tolist()
        assert_greedy_equivalent(reference, prompt, completion.token_ids, expected)
    assert engine.pool.stats().live == 0


def test_prefix_cache_preserves_real_outputs(model, reference, tokenizer, checkpoint):
    shared = TEXTS[3]
    prompts = [tokenizer.encode(shared + suffix) for suffix in ("One day", "His boat", "The storm")]
    plain = generate(make_engine(model, checkpoint, BackendName.PAGED), prompts, 24)
    engine = make_engine(model, checkpoint, BackendName.PAGED, prefix_cache=True)
    cached = [generate(engine, [prompt], 24)[0] for prompt in prompts]
    assert cached[0].terminal.cached_prompt_tokens == 0
    assert all(item.terminal.cached_prompt_tokens >= 128 for item in cached[1:])
    for prompt, expected, actual in zip(prompts, plain, cached, strict=True):
        assert_greedy_equivalent(reference, prompt, actual.token_ids, expected.token_ids)


def test_seeded_sampling_is_reproducible(model, tokenizer, checkpoint):
    prompt = tokenizer.encode(TEXTS[0])
    engine = make_engine(model, checkpoint, BackendName.PAGED)
    sampling = SamplingParams(temperature=0.8, top_p=0.9, seed=11)
    first, second = (generate(engine, [prompt], 24, sampling)[0].token_ids for _ in range(2))
    assert first == second
    other = generate(engine, [prompt], 24, SamplingParams(temperature=0.8, top_p=0.9, seed=12))[0].token_ids
    assert first != other


def test_sustained_load_keeps_memory_flat(model, checkpoint):
    engine = make_engine(model, checkpoint, BackendName.PAGED, num_blocks=1024)
    generator = torch.Generator().manual_seed(0)
    sampling = SamplingParams(ignore_eos=True)

    def wave(count):
        lengths = torch.randint(1, 900, (count,), generator=generator).tolist()
        prompts = [torch.randint(0, 150000, (n,), generator=generator).tolist() for n in lengths]
        assert all(item.reason.successful for item in generate(engine, prompts, 8, sampling))
        engine.pool.check()
        assert engine.pool.stats().live == 0

    wave(64)
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    started = time.monotonic()
    while time.monotonic() - started < 12:
        wave(64)
    assert torch.cuda.memory_allocated() <= allocated + (1 << 20)
    assert torch.cuda.memory_reserved() <= reserved + (64 << 20)


def test_pool_sizing_leaves_the_requested_margin(model):
    config = EngineConfig(memory_margin_bytes=1 << 30)
    blocks, transient = size_pool(model, config)
    assert blocks >= config.max_blocks_per_request
    assert transient > 0
    before = torch.cuda.memory_allocated()
    runner = build_runner(model, config, blocks)
    assert torch.cuda.memory_allocated() - before >= runner.store.payload_bytes
