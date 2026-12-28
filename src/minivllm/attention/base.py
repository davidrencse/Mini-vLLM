from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor

from minivllm.batch import PackedBatch
from minivllm.config import ModelGeometry


class KVStore:
    def __init__(
        self,
        geometry: ModelGeometry,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.geometry = geometry
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = device
        # One extra block, unknown to the allocator, absorbs the writes of padding rows.
        self.scratch_block = num_blocks
        shape = (geometry.num_layers, num_blocks + 1, block_size, geometry.num_kv_heads, geometry.head_dim)
        keys = torch.zeros(shape, dtype=dtype, device=device)
        values = torch.zeros(shape, dtype=dtype, device=device)
        self.keys = keys.unbind(0)
        self.values = values.unbind(0)
        self._flat_keys = keys.flatten(1, 2).unbind(0)
        self._flat_values = values.flatten(1, 2).unbind(0)
        self.payload_bytes = 2 * keys.numel() * keys.element_size()

    def append(self, layer: int, slots: Tensor, key: Tensor, value: Tensor) -> None:
        self._flat_keys[layer].index_copy_(0, slots, key)
        self._flat_values[layer].index_copy_(0, slots, value)


class AttentionBackend(Protocol):
    name: str

    def prepare(self, batch: PackedBatch, slots: Tensor) -> None: ...

    def gate(self, gate_up: Tensor) -> Tensor: ...

    def attend(self, layer: int, query: Tensor, key: Tensor, value: Tensor) -> Tensor: ...
