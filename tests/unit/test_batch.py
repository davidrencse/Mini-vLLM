from __future__ import annotations

import numpy as np
import pytest

from minivllm.batch import pack, pad_decode
from minivllm.errors import InvariantViolation
from tests.unit.test_attention import plan_for

SCRATCH = 64


def test_padding_keeps_real_rows_and_confines_the_rest_to_the_scratch_block():
    batch = pack(plan_for([(5, 1), (8, 1)], [[3, 9], [7, 2, 11]]), 4)
    padded = pad_decode(batch, 4, 4, SCRATCH)
    assert padded.positions.tolist() == [5, 8, 0, 0]
    assert padded.slots.tolist() == [9 * 4 + 1, 11 * 4, SCRATCH * 4, SCRATCH * 4]
    assert padded.query_indptr.tolist() == [0, 1, 2, 3, 4]
    assert padded.page_indptr.tolist() == [0, 2, 5, 6, 7]
    assert padded.page_indices.tolist() == [3, 9, 7, 2, 11, SCRATCH, SCRATCH]
    assert padded.last_page_len.tolist() == [2, 1, 1, 1]
    for name in ("query_indptr", "page_indptr", "page_indices", "last_page_len"):
        assert getattr(padded, name).dtype == np.int32


def test_padding_from_nothing_yields_only_scratch_rows():
    padded = pad_decode(None, 3, 4, SCRATCH)
    assert padded.page_indices.tolist() == [SCRATCH] * 3
    assert padded.query_indptr.tolist() == [0, 1, 2, 3]


def test_an_exact_fit_is_returned_unchanged():
    batch = pack(plan_for([(5, 1)], [[3, 9]]), 4)
    assert pad_decode(batch, 1, 4, SCRATCH) is batch


@pytest.mark.parametrize(("rows", "size"), [([(5, 1), (8, 1)], 1), ([(0, 3)], 8)])
def test_batches_that_cannot_be_padded_are_rejected(rows, size):
    batch = pack(plan_for(rows, [list(range(1 + (old + count - 1) // 4)) for old, count in rows]), 4)
    with pytest.raises(InvariantViolation):
        pad_decode(batch, size, 4, SCRATCH)
