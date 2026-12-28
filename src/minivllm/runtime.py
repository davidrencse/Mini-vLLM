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


def warm_up(runner: ModelRunner, config: EngineConfig) -> None:
    for plan in worst_case_plans(config, runner.store.num_blocks):
        runner.execute(plan)


def record_graphs(runner: ModelRunner, config: EngineConfig) -> int:
    """Record decode graphs where supported and return the device memory they hold."""
    paged, store = runner.backend, runner.store
    if not config.decode_graphs or not isinstance(paged, PagedAttention):
        return 0
    before = torch.cuda.memory_reserved(store.device)

    def backend(rows: int) -> AttentionBackend:
        return PagedAttention(store, paged.workspace, rows, rows * config.max_blocks_per_request)

    runner.record_decode(backend, config.max_active)
    return torch.cuda.memory_reserved(store.device) - before


def _measure_transient(model: Qwen2Model, config: EngineConfig) -> int:
    device = model.device
    store = KVStore(model.geometry, PROBE_BLOCKS, config.block_size, model.dtype, device)
    runner = ModelRunner(model, store, make_backend(config.backend, store))
    warm_up(runner, config)
    torch.cuda.empty_cache()
    recorded = record_graphs(runner, config)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    warm_up(runner, config)
    return torch.cuda.max_memory_allocated(device) - baseline + recorded


def size_pool(model: Qwen2Model, config: EngineConfig) -> tuple[int, int]:
    device = model.device
    if device.type != "cuda":
        return config.num_blocks or config.max_active * config.max_blocks_per_request, 0
    transient = _measure_transient(model, config)
    gc.collect()
    torch.cuda.empty_cache()
    if config.num_blocks is not None:
        return config.num_blocks, transient
    free, _ = torch.cuda.mem_get_info(device)
    workspace = 160 << 20 if config.backend is BackendName.PAGED else 0
    available = free - transient * 5 // 4 - workspace - config.memory_margin_bytes
    per_token = model.geometry.kv_bytes_per_token(model.dtype.itemsize)
    ceiling = config.max_active * config.max_blocks_per_request * (2 if config.prefix_cache else 1)
    blocks = min(available // (per_token * config.block_size), ceiling)
    if blocks < config.max_blocks_per_request:
        raise CapacityError(f"only {max(blocks, 0)} KV blocks fit in device memory")
    return blocks, transient


def build_runner(model: Qwen2Model, config: EngineConfig, num_blocks: int) -> ModelRunner:
    store = KVStore(model.geometry, num_blocks, config.block_size, model.dtype, model.device)
    runner = ModelRunner(model, store, make_backend(config.backend, store))
    warm_up(runner, config)
    record_graphs(runner, config)
    warm_up(runner, config)
    return runner


def load_model(config: ServiceConfig) -> tuple[Qwen2Model, ModelManifest]:
    section = config.model
    manifest = ModelManifest.load(section.manifest)
    manifest.verify(section.path)
    geometry = ModelGeometry.from_hf(read_json(section.path / "config.json"))
    device = torch.device(section.device)
    state = load_state(section.path / "model.safetensors", device)
    return Qwen2Model(geometry, state, config.engine.max_context, DTYPES[section.dtype], device), manifest


def build_service(config: ServiceConfig) -> Service:
    started = time.perf_counter()
    model, manifest = load_model(config)
    num_blocks, transient = size_pool(model, config.engine)
    runner = build_runner(model, config.engine, num_blocks)
    device = model.device
    cuda = device.type == "cuda"
    report = MemoryReport(
        num_blocks=num_blocks,
        pool_bytes=runner.store.payload_bytes,
        transient_bytes=transient,
        device_free_bytes=torch.cuda.mem_get_info(device)[0] if cuda else 0,
        allocated_bytes=torch.cuda.memory_allocated(device) if cuda else 0,
        reserved_bytes=torch.cuda.memory_reserved(device) if cuda else 0,
    )
    engine = Engine(
        config.engine,
        runner,
        num_blocks=num_blocks,
        vocab_size=model.geometry.vocab_size,
        eos_ids=load_eos_ids(config.model.path, model.geometry.vocab_size),
        model_revision=manifest.revision,
        model_name=config.model.name,
    )
    logger.info(
        "engine ready in %.1fs backend=%s policy=%s memory=%s",
        time.perf_counter() - started,
        runner.backend_name,
        config.engine.policy.value,
        report,
    )
    return Service(engine=engine, tokenizer=Tokenizer(config.model.path), memory=report)
