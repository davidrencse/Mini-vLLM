from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from minivllm.attention.base import AttentionBackend, KVStore
from minivllm.batch import PackedBatch, pad_decode
from minivllm.model.qwen2 import Qwen2Model
from minivllm.sampler import greedy

BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def bucket_sizes(max_rows: int) -> tuple[int, ...]:
    return (*(size for size in BUCKETS if size < max_rows), max_rows)


class DecodeGraph:
    """One recorded decode step for a fixed number of rows.

    Recording bakes in every tensor address and kernel launch, so a replay costs one driver call instead of
    several hundred. Inputs reach the recording only through `_inputs` and the backend's fixed page buffers.
    """

    def __init__(self, model: Qwen2Model, store: KVStore, backend: AttentionBackend, rows: int, pool: Any):
        self.rows = rows
        self._store = store
        self._backend = backend
        self._inputs = torch.zeros((3, rows), dtype=torch.int64, device=store.device)
        input_ids, positions, slots = self._inputs.unbind(0)
        self._slots = slots
        # Page tables are sized for the largest replay; contents are rewritten by every prepare().
        self._load(pad_decode(None, rows, store.block_size, store.scratch_block))

        def forward() -> tuple[Tensor, Tensor]:
            logits = model.logits(model.hidden_states(input_ids, positions, backend.attend, backend.gate))
            return logits, greedy(logits)

        forward()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, pool=pool):
            self.logits, self.tokens = forward()

    def replay(self, batch: PackedBatch) -> tuple[Tensor, Tensor]:
        self._load(pad_decode(batch, self.rows, self._store.block_size, self._store.scratch_block))
        self._graph.replay()
        count = len(batch.input_ids)
        return self.logits[:count], self.tokens[:count]

    def _load(self, batch: PackedBatch) -> None:
        merged = np.stack((batch.input_ids, batch.positions, batch.slots))
        self._inputs.copy_(torch.from_numpy(merged), non_blocking=True)
        self._backend.prepare(batch, self._slots)


class DecodeGraphs:
    def __init__(
        self, model: Qwen2Model, store: KVStore, make_backend: Callable[[int], AttentionBackend], max_rows: int
    ) -> None:
        pool = torch.cuda.graph_pool_handle()
        # Largest first, so that the smaller recordings reuse its memory. Only one graph runs at a time.
        sizes = reversed(bucket_sizes(max_rows))
        self._graphs = [DecodeGraph(model, store, make_backend(rows), rows, pool) for rows in sizes][::-1]

    def replay(self, batch: PackedBatch) -> tuple[Tensor, Tensor] | None:
        """Logits and greedy tokens per row, or None if no recording is large enough."""
        rows = len(batch.input_ids)
        graph = next((graph for graph in self._graphs if graph.rows >= rows), None)
        return None if graph is None else graph.replay(batch)
