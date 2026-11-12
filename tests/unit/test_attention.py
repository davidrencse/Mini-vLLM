from __future__ import annotations

import pytest
import torch

from minivllm.attention.base import KVStore
from minivllm.attention.reference import ReferenceAttention
from minivllm.batch import pack
from minivllm.types import Row, SamplingParams, StepPlan
from tests.helpers import TINY
from tests.oracle import dense_attention

BLOCK = 4


def plan_for(rows, tables):
    built, cursor = [], 0
    for index, ((old, count), table) in enumerate(zip(rows, tables, strict=True)):
        built.append(
            Row(str(index), index, old, old + count, (0,) * count, tuple(table), True, cursor, SamplingParams(), 0)
        )
        cursor += count
    return StepPlan(1, "e", tuple(built), cursor)


def scenario(rows, seed=0, sentinel=1e6):
    generator = torch.Generator().manual_seed(seed)
    store = KVStore(TINY, 64, BLOCK, torch.float32, torch.device("cpu"))
    store.keys[0].fill_(sentinel)
    store.values[0].fill_(-sentinel)
    order = torch.randperm(64, generator=generator).tolist()
    tables = [[order.pop() for _ in range(-(-(old + count) // BLOCK))] for old, count in rows]
    plan = plan_for(rows, tables)
    batch = pack(plan, BLOCK)
    dim, kv = TINY.head_dim, TINY.num_kv_heads
    histories = [
        (torch.randn(o + c, kv, dim, generator=generator), torch.randn(o + c, kv, dim, generator=generator))
        for o, c in rows
    ]
    for (old, _), table, (keys, values) in zip(rows, tables, histories, strict=True):
        for position in range(old):
            store.keys[0][table[position // BLOCK], position % BLOCK] = keys[position]
            store.values[0][table[position // BLOCK], position % BLOCK] = values[position]
    query = torch.randn(plan.total_q, TINY.num_heads, dim, generator=generator)
    new_keys = torch.cat([keys[old:] for (old, _), (keys, _) in zip(rows, histories, strict=True)])
    new_values = torch.cat([values[old:] for (old, _), (_, values) in zip(rows, histories, strict=True)])
    expected = torch.cat(
        [
            dense_attention(query[row.query_start : row.query_end], keys, values, row.old_computed)
            for row, (keys, values) in zip(plan.rows, histories, strict=True)
        ]
    )
    return store, batch, query, new_keys, new_values, expected
