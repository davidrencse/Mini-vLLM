from __future__ import annotations

from importlib import import_module
from typing import Any

import torch
from torch import Tensor

from minivllm.attention.base import KVStore
from minivllm.batch import PackedBatch
from minivllm.errors import CapabilityError

WORKSPACE_BYTES = 128 << 20


class PagedAttention:
    name = "paged"

    def __init__(
        self, store: KVStore, workspace: Tensor | None = None, fixed_rows: int = 0, max_pages: int = 0
    ) -> None:
        """With `fixed_rows`, plan into fixed device buffers so that attention can be recorded in a CUDA graph."""
        if store.device.type != "cuda":
            raise CapabilityError("the paged backend requires a CUDA device")
        if store.dtype not in (torch.bfloat16, torch.float16):
            raise CapabilityError("the paged backend requires bfloat16 or float16")
        try:
            flashinfer = import_module("flashinfer")
        except ImportError as exc:
            raise CapabilityError("the paged backend requires flashinfer") from exc
        self._store = store
        self._silu_and_mul: Any = flashinfer.silu_and_mul
        self._slots: Tensor | None = None
        if workspace is None:
            workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=store.device)
        self.workspace = workspace

        def buffer(length: int) -> Tensor:
            return torch.zeros(length, dtype=torch.int32, device=store.device)

        recording = (
            {
                "use_cuda_graph": True,
                "qo_indptr_buf": buffer(fixed_rows + 1),
                "paged_kv_indptr_buf": buffer(fixed_rows + 1),
                "paged_kv_indices_buf": buffer(max_pages),
                "paged_kv_last_page_len_buf": buffer(fixed_rows),
            }
            if fixed_rows
            else {}
        )
        self._kernel: Any = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", **recording)

    def prepare(self, batch: PackedBatch, slots: Tensor) -> None:
        geometry = self._store.geometry
        self._slots = slots
        self._kernel.plan(
            torch.from_numpy(batch.query_indptr),
            torch.from_numpy(batch.page_indptr),
            torch.from_numpy(batch.page_indices),
            torch.from_numpy(batch.last_page_len),
            geometry.num_heads,
            geometry.num_kv_heads,
            geometry.head_dim,
            self._store.block_size,
            causal=True,
            pos_encoding_mode="NONE",
            q_data_type=self._store.dtype,
            kv_data_type=self._store.dtype,
        )

    def gate(self, gate_up: Tensor) -> Tensor:
        output: Tensor = self._silu_and_mul(gate_up)
        return output

    def attend(self, layer: int, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        store = self._store
        assert self._slots is not None
        store.append(layer, self._slots, key, value)
        history = (store.keys[layer], store.values[layer])
        output: Tensor = self._kernel.run(query, history, out=torch.empty_like(query))
        return output
