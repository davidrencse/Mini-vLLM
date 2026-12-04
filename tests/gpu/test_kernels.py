from __future__ import annotations

import pytest
import torch

from minivllm.attention.base import KVStore
from minivllm.batch import pack
from minivllm.runtime import make_backend
from tests.oracle import dense_attention
from tests.unit.test_attention import plan_for

SCENARIOS = {
    "single": [(0, 1)],
    "decode": [(15, 1), (16, 1), (31, 1), (100, 1)],
    "append": [(0, 16), (5, 27), (17, 15)],
    "mixed": [(37, 1), (15, 1), (0, 5), (11, 5), (0, 32), (60, 40)],
}


@pytest.mark.parametrize("rows", SCENARIOS.values(), ids=SCENARIOS.keys())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_backend_matches_the_dense_oracle(model, backend, rows, dtype):
    geometry, device = model.geometry, model.device
    generator = torch.Generator(device).manual_seed(0)
    store = KVStore(geometry.model_copy(update={"num_layers": 1}), 64, 16, dtype, device)
    store.keys[0].fill_(200)
    store.values[0].fill_(-3000)
    order = torch.randperm(64).tolist()
    tables = [[order.pop() for _ in range(-(-(old + count) // 16))] for old, count in rows]
    plan = plan_for(rows, tables)
    batch = pack(plan, 16)

    def noise(count, heads):
        shape = (count, heads, geometry.head_dim)
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    histories = [
        (noise(old + count, geometry.num_kv_heads), noise(old + count, geometry.num_kv_heads))
        for old, count in rows
    ]
    for (old, _), table, (keys, values) in zip(rows, tables, histories, strict=True):
        slots = torch.tensor([table[p // 16] * 16 + p % 16 for p in range(old)], device=device, dtype=torch.long)
        store.append(0, slots, keys[:old], values[:old])
    query = noise(plan.total_q, geometry.num_heads)
    attention = make_backend(backend, store)
    attention.prepare(batch, torch.from_numpy(batch.slots).to(device))
    actual = attention.attend(
        0,
        query,
        torch.cat([keys[old:] for (old, _), (keys, _) in zip(rows, histories, strict=True)]),
        torch.cat([values[old:] for (old, _), (_, values) in zip(rows, histories, strict=True)]),
    )
    for row, (keys, values) in zip(plan.rows, histories, strict=True):
        span = slice(row.query_start, row.query_end)
        expected = dense_attention(
            query[span].float().cpu(), keys.float().cpu(), values.float().cpu(), row.old_computed
        )
        torch.testing.assert_close(actual[span].float().cpu(), expected, atol=0.02, rtol=0.01)
