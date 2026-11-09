from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass

import torch

from minivllm.attention.base import AttentionBackend, KVStore
from minivllm.attention.paged import PagedAttention
from minivllm.attention.reference import ReferenceAttention
from minivllm.config import (
    BackendName,
    EngineConfig,
    ModelGeometry,
    ModelManifest,
    ServiceConfig,
    blocks_for,
    read_json,
)
from minivllm.engine import Engine
from minivllm.errors import CapacityError
from minivllm.model.qwen2 import Qwen2Model, load_state
from minivllm.model.runner import ModelRunner
from minivllm.tokenizer import Tokenizer, load_eos_ids
from minivllm.types import Row, SamplingParams, StepPlan

logger = logging.getLogger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
PROBE_BLOCKS = 256


@dataclass(frozen=True, slots=True)
class MemoryReport:
    num_blocks: int
    pool_bytes: int
    transient_bytes: int
    device_free_bytes: int
    allocated_bytes: int
    reserved_bytes: int


@dataclass(frozen=True, slots=True)
class Service:
    engine: Engine
    tokenizer: Tokenizer
    memory: MemoryReport


def make_backend(name: BackendName, store: KVStore) -> AttentionBackend:
    return PagedAttention(store) if name is BackendName.PAGED else ReferenceAttention(store)


def worst_case_plans(config: EngineConfig, num_blocks: int) -> list[StepPlan]:
    budget, chunk, rows = config.step_query_cap, config.row_query_cap, config.max_active
    longest = config.max_context - 1
    chunk = min(chunk, longest)
    mixed_prefill = next((n for n in range(1, rows) if rows - n + n * chunk >= budget), max(rows - 1, 0))
    shapes = [
        [1] * rows,
        [1] * (rows - mixed_prefill) + [chunk] * mixed_prefill,
        [chunk] * rows,
        [1],
    ]
    plans = []
    for index, shape in enumerate(shapes * 2):
        stochastic = SamplingParams(temperature=1.0, top_p=0.9) if index < len(shapes) else SamplingParams()
        cursor = 0
        plan_rows: list[Row] = []
        for wanted in shape:
            count = min(wanted, budget - cursor)
            if count == 0:
                break
            pages = blocks_for(longest, config.block_size)
            first = len(plan_rows) * 7
            plan_rows.append(
                Row(
                    request_id="warmup",
                    generation=0,
                    old_computed=longest - count,
                    new_computed=longest,
                    input_ids=(0,) * count,
                    block_ids=tuple((first + page) % num_blocks for page in range(pages)),
                    should_sample=True,
                    query_start=cursor,
                    sampling=stochastic,
                    output_index=0,
                )
            )
            cursor += count
        plans.append(StepPlan(step_id=0, epoch="warmup", rows=tuple(plan_rows), total_q=cursor))
    return plans
