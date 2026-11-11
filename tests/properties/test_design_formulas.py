from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from minivllm.batch import pack
from minivllm.types import Row, SamplingParams, StepPlan


@given(
    rows=st.lists(st.tuples(st.integers(0, 70), st.integers(1, 40)), min_size=1, max_size=6),
    block_size=st.integers(1, 17),
    data=st.data(),
)
def test_packing_maps_every_position_to_its_physical_slot(rows, block_size, data):
    total_pages = sum(-(-(old + count) // block_size) for old, count in rows)
    order = data.draw(st.permutations(range(total_pages)))
    built, cursor, taken = [], 0, 0
    for index, (old, count) in enumerate(rows):
        pages = -(-(old + count) // block_size)
        table = tuple(order[taken : taken + pages])
        taken += pages
        ids = tuple(range(cursor, cursor + count))
        built.append(
            Row(str(index), index, old, old + count, ids, table, index % 2 == 0, cursor, SamplingParams(), 0)
        )
        cursor += count
    batch = pack(StepPlan(1, "e", tuple(built), cursor), block_size)
    expected = [
        row.block_ids[position // block_size] * block_size + position % block_size
        for row in built
        for position in range(row.old_computed, row.new_computed)
    ]
    assert batch.slots.tolist() == expected
    assert len(set(expected)) == len(expected)
    assert batch.input_ids.tolist() == list(range(cursor))
    for index, row in enumerate(built):
        begin, end = batch.page_indptr[index], batch.page_indptr[index + 1]
        assert tuple(batch.page_indices[begin:end].tolist()) == row.block_ids
        assert (end - begin - 1) * block_size + batch.last_page_len[index] == row.new_computed
        assert 1 <= batch.last_page_len[index] <= block_size
    assert batch.sample_index.tolist() == [row.query_end - 1 for row in built if row.should_sample]
