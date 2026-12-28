from __future__ import annotations

import pytest
import torch

from minivllm.attention.base import KVStore
from minivllm.batch import pack
from minivllm.config import BackendName, EngineConfig
from minivllm.model.graph import bucket_sizes
from minivllm.model.runner import ModelRunner
from minivllm.runtime import make_backend, record_graphs
from minivllm.types import Row, SamplingParams, StepPlan

BLOCKS = 512


def plan_of(ranges, tables, tokens):
    rows, cursor = [], 0
    for index, ((start, end), table) in enumerate(zip(ranges, tables, strict=True)):
        pages = tuple(table[: -(-end // 16)])
        ids = tuple(tokens[index][start:end])
        rows.append(Row(str(index), index, start, end, ids, pages, True, cursor, SamplingParams(), 0))
        cursor += end - start
    return StepPlan(1, "e", tuple(rows), cursor)


def test_buckets_cover_every_batch_size():
    assert bucket_sizes(1) == (1,)
    assert bucket_sizes(32)[-1] == 32
    assert bucket_sizes(100)[-2:] == (96, 100)


@pytest.mark.parametrize("rows", [1, 3, 8, 13, 16])
def test_replayed_steps_match_eager_logits_and_cache(model, rows):
    """Replay must equal eager execution on the same history, in every bucket and with stale prior contents."""
    config = EngineConfig(max_active=16, num_blocks=BLOCKS)
    generator = torch.Generator().manual_seed(rows)
    lengths = torch.randint(1, 400, (rows,), generator=generator).tolist()
    tokens = [torch.randint(0, 150000, (n + 4,), generator=generator).tolist() for n in lengths]
    order = torch.randperm(BLOCKS, generator=generator).tolist()
    tables = [[order.pop() for _ in range(-(-(n + 4) // 16))] for n in lengths]
    used = [block for table in tables for block in table]
    logits, caches = [], []
    for graphs in (False, True):
        store = KVStore(model.geometry, BLOCKS, 16, model.dtype, model.device)
        runner = ModelRunner(model, store, make_backend(BackendName.PAGED, store))
        if graphs:
            record_graphs(runner, config)
        for index in range(rows):
            runner.all_logits(plan_of([(0, lengths[index])], [tables[index]], [tokens[index]]))
        steps = []
        for step in range(4):
            plan = plan_of([(n + step, n + step + 1) for n in lengths], tables, tokens)
            if graphs:
                with torch.inference_mode():
                    steps.append(runner._graphs.replay(pack(plan, 16))[0].float().clone())
                torch.cuda.synchronize()
            else:
                steps.append(runner.all_logits(plan).float())
        logits.append(torch.stack(steps))
        caches.append(torch.stack([layer[used].float() for layer in store.keys]))
        untouched = torch.tensor(order, device=model.device)
        assert all(not layer[untouched].any() for layer in store.keys), "a padding row wrote to a real block"
    error = (logits[0] - logits[1]).abs()
    print(f"rows={rows} mean={error.mean():.4f} max={error.max():.4f}")
    assert error.mean() < 0.1
    assert error.max() < 3.2
    assert (caches[0] - caches[1]).abs().mean() < 0.05
