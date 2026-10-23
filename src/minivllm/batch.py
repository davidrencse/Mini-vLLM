from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from minivllm.cache.pool import BlockPool
from minivllm.config import EngineConfig, blocks_for
from minivllm.errors import InvariantViolation
from minivllm.scheduler import Selection
from minivllm.types import Row, SequenceState, StepPlan


@dataclass(frozen=True, slots=True)
class PackedBatch:
    input_ids: NDArray[np.int64]
    positions: NDArray[np.int64]
    slots: NDArray[np.int64]
    sample_index: NDArray[np.int64]
    query_indptr: NDArray[np.int32]
    page_indptr: NDArray[np.int32]
    page_indices: NDArray[np.int32]
    last_page_len: NDArray[np.int32]


def build_plan(step_id: int, epoch: str, selections: Iterable[Selection]) -> StepPlan:
    ordered = sorted(selections, key=lambda item: item.sequence.state is not SequenceState.DECODE)
    rows: list[Row] = []
    cursor = 0
    for sequence, count in ordered:
        new_computed = sequence.computed + count
        rows.append(
            Row(
                request_id=sequence.spec.request_id,
                generation=sequence.generation,
                old_computed=sequence.computed,
                new_computed=new_computed,
                input_ids=sequence.pending_ids(count),
                block_ids=tuple(sequence.block_ids),
                should_sample=new_computed == sequence.known_len,
                query_start=cursor,
                sampling=sequence.spec.sampling,
                output_index=len(sequence.output_ids),
            )
        )
        cursor += count
    return StepPlan(step_id=step_id, epoch=epoch, rows=tuple(rows), total_q=cursor)


def validate_plan(plan: StepPlan, config: EngineConfig, pool: BlockPool, vocab_size: int) -> None:
    size = config.block_size
    if not plan.rows:
        raise InvariantViolation("empty step plan")
    if len(plan.rows) > config.max_active or plan.total_q > config.step_query_cap:
        raise InvariantViolation("step plan exceeds its budget")
    if len({row.generation for row in plan.rows}) != len(plan.rows):
        raise InvariantViolation("a sequence appears twice in one step")
    cursor = 0
    written: set[int] = set()
    for row in plan.rows:
        if row.query_start != cursor or not 1 <= row.q <= max(1, config.row_query_cap):
            raise InvariantViolation("invalid query range")
        if len(row.input_ids) != row.q or row.old_computed < 0 or row.new_computed > config.max_context:
            raise InvariantViolation("invalid token range")
        if min(row.input_ids) < 0 or max(row.input_ids) >= vocab_size:
            raise InvariantViolation("token id outside the vocabulary")
        if len(row.block_ids) != blocks_for(row.new_computed, size):
            raise InvariantViolation("page table does not cover the sequence exactly")
        if not all(map(pool.referenced, row.block_ids)):
            raise InvariantViolation("page table references an unowned block")
        for block in row.block_ids[row.old_computed // size :]:
            if block in written or not pool.writable(block):
                raise InvariantViolation(f"block {block} is not exclusively writable")
            written.add(block)
        cursor = row.query_end
    if cursor != plan.total_q:
        raise InvariantViolation("query count does not match the plan")
