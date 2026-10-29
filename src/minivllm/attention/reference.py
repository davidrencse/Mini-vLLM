from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from minivllm.attention.base import KVStore
from minivllm.batch import PackedBatch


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

    def attend(self, layer: int, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        store = self._store
        assert self._slots is not None
        store.append(layer, self._slots, key, value)
        outputs = [
            self._attend_group(group, query, store.keys[layer], store.values[layer]) for group in self._groups
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
