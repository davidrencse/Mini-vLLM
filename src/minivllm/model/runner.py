from __future__ import annotations

import time
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from minivllm.attention.base import AttentionBackend, KVStore
from minivllm.batch import PackedBatch, pack
from minivllm.model.qwen2 import Qwen2Model
from minivllm.sampler import sample
from minivllm.types import StepPlan, StepResult


class Runner(Protocol):
    @property
    def backend_name(self) -> str: ...

    def execute(self, plan: StepPlan) -> StepResult: ...


class ModelRunner:
    def __init__(self, model: Qwen2Model, store: KVStore, backend: AttentionBackend) -> None:
        self.model = model
        self.store = store
        self.backend = backend
        self._cuda = store.device.type == "cuda"

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @torch.inference_mode()
    def execute(self, plan: StepPlan) -> StepResult:
        started = time.perf_counter()
        batch = pack(plan, self.store.block_size)
        built = time.perf_counter()
        begin = self._mark()
        input_ids, positions, slots, sample_index = self._transfer(batch)
        self.backend.prepare(batch, slots)
        hidden = self.model.hidden_states(input_ids, positions, self.backend.attend, self.backend.gate)
        sampled = [row for row in plan.rows if row.should_sample]
        tokens: Tensor | None = None
        if sampled:
            logits = self.model.logits(hidden[sample_index])
            chosen = sample(logits, [r.sampling for r in sampled], [r.output_index for r in sampled])
            tokens = chosen.to("cpu", non_blocking=self._cuda)
        end = self._mark()
        launched = time.perf_counter()
        device_s = 0.0
        if begin is not None and end is not None:
            end.synchronize()
            device_s = begin.elapsed_time(end) / 1000
        finished = time.perf_counter()
        return StepResult(
            step_id=plan.step_id,
            epoch=plan.epoch,
            tokens=() if tokens is None else tuple(tokens.tolist()),
            build_s=built - started,
            launch_s=launched - built,
            wait_s=finished - launched,
            device_s=device_s,
        )

    @torch.inference_mode()
    def all_logits(self, plan: StepPlan) -> Tensor:
        batch = pack(plan, self.store.block_size)
        input_ids, positions, slots, _ = self._transfer(batch)
        self.backend.prepare(batch, slots)
        hidden = self.model.hidden_states(input_ids, positions, self.backend.attend, self.backend.gate)
        logits = self.model.logits(hidden)
        if self._cuda:
            # Page metadata is staged in one pinned buffer, so a step must finish before the next is prepared.
            torch.cuda.synchronize(self.store.device)
        return logits

    def _transfer(self, batch: PackedBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        parts = (batch.input_ids, batch.positions, batch.slots, batch.sample_index)
        merged = torch.from_numpy(np.concatenate(parts)).to(self.store.device, non_blocking=self._cuda)
        input_ids, positions, slots, sample_index = torch.split(merged, [len(part) for part in parts])
        return input_ids, positions, slots, sample_index

    def _mark(self) -> torch.cuda.Event | None:
        if not self._cuda:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
