from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from minivllm.attention.base import KVStore
from minivllm.batch import PackedBatch
from minivllm.model.qwen2 import gated_silu


@dataclass(frozen=True, slots=True)
class _Group:
    start: int
    end: int
    batch: int
    queries: int
    pages: Tensor
    mask: Tensor


class ReferenceAttention:
    name = "reference"

    def __init__(self, store: KVStore) -> None:
        self._store = store
        self._slots: Tensor | None = None
        self._groups: list[_Group] = []

    def prepare(self, batch: PackedBatch, slots: Tensor) -> None:
        self._slots = slots
        counts = np.diff(batch.query_indptr)
        singles = int(np.argmax(counts != 1)) if (counts != 1).any() else len(counts)
        self._groups = []
        if singles:
            self._groups.append(self._group(batch, 0, singles))
        self._groups.extend(self._group(batch, row, row + 1) for row in range(singles, len(counts)))

    def gate(self, gate_up: Tensor) -> Tensor:
        return gated_silu(gate_up)

    def attend(self, layer: int, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        store = self._store
        assert self._slots is not None
        store.append(layer, self._slots, key, value)
        outputs = [
            self._attend_group(group, query, store.keys[layer], store.values[layer]) for group in self._groups
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _group(self, batch: PackedBatch, first: int, last: int) -> _Group:
        size, device = self._store.block_size, self._store.device
        page_counts = np.diff(batch.page_indptr)[first:last]
        width = int(page_counts.max())
        pages = np.zeros((last - first, width), np.int64)
        for index in range(first, last):
            begin, end = batch.page_indptr[index], batch.page_indptr[index + 1]
            pages[index - first, : end - begin] = batch.page_indices[begin:end]
        start, end = int(batch.query_indptr[first]), int(batch.query_indptr[last])
        rows = last - first
        queries = (end - start) // rows
        lengths = (page_counts - 1) * size + batch.last_page_len[first:last]
        limit = int(lengths.max())
        positions = torch.from_numpy(batch.positions[start:end].reshape(rows, 1, queries, 1)).to(device)
        mask = torch.arange(limit, device=device).view(1, 1, 1, limit) <= positions
        return _Group(start, end, rows, queries, torch.from_numpy(pages).to(device), mask)

    def _attend_group(self, group: _Group, query: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        geometry = self._store.geometry
        limit = group.mask.shape[-1]
        shaped = query[group.start : group.end].view(
            group.batch, group.queries, geometry.num_heads, geometry.head_dim
        )
        history_keys = keys[group.pages].flatten(1, 2)[:, :limit].transpose(1, 2)
        history_values = values[group.pages].flatten(1, 2)[:, :limit].transpose(1, 2)
        output = F.scaled_dot_product_attention(
            shaped.transpose(1, 2),
            history_keys.repeat_interleave(geometry.kv_group_size, dim=1),
            history_values.repeat_interleave(geometry.kv_group_size, dim=1),
            attn_mask=group.mask,
            dropout_p=0.0,
            is_causal=False,
        )
        return output.transpose(1, 2).reshape(group.end - group.start, geometry.num_heads, geometry.head_dim)
