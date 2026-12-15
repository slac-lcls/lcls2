"""Multiple controller read owners with real CUDA parsing and KvikIO input."""
import numpy as np
import pytest

from gpu_group_fixture import available, group_case


@pytest.mark.gpu
@pytest.mark.skipif(not available(), reason='no CUDA device')
@pytest.mark.parametrize('grouped', [False, True])
def test_two_read_owners_before_collection_with_exact_device_fields(
        tmp_path, mixed_packet, monkeypatch, grouped):
    from psana.gpu.gpu_kvikio_read import KvikioGpuReader
    case = group_case(tmp_path, mixed_packet, fast_padding=16 * 1024,
                      slow_padding=64 * 1024)
    m = case.manager
    m._admission_capacity = 2 * 1024**2
    m.dsparms.gpu_bulk_target_bytes = 1
    if not grouped:
        m.gpu_reader.close()
        m.gpu_reader = KvikioGpuReader(n_slots=2, budget=m._gpu_budget, bulk_read=False)
        m._group_inputs = None
        m.dsparms.gpu_bulk_read = False
    # Unequal parser caches exposed the plan-review budget hole: both records
    # must not estimate against warm slot 0 then parse B into empty slot 1.
    from psana.gpu.gpudgram.batch import DGRAM_NCOLS, REF_NCOLS, LOC_NCOLS
    parser = m.gpu_xtc_parser
    warm = parser._slots[0]
    warm.dgram_records, _ = warm._rows(None, 1000, (DGRAM_NCOLS,))
    warm.shape_counts, _ = warm._rows(None, 1000, ())
    warm.shape_refs, _ = warm._rows(None, 1000, (parser.max_shapes_per_dgram, REF_NCOLS))
    warm.batched_locator_rows(len(parser.field_handles), 1000)
    warm.input_bases, _ = warm._rows(None, 1000, (3,))
    assert parser._slots[1].memory_bytes == 0
    print('KvikIO path:', m.gpu_reader.io_path)
    issue, wait = m._issue_gpu_read, m._wait_gpu_read
    issued, waited = [], []
    def record_issue(subbatch, slot):
        owner = issue(subbatch, slot)
        issued.append((subbatch._start, slot))
        assert len(m._gpu_submissions) + m.event_pool.active_count <= 2
        return owner
    def record_wait(owner):
        if not waited:
            assert len(issued) == 2
            assert {slot for _, slot in issued} == {0, 1}
            assert len(m._gpu_submissions) == 2
            assert {s.parser_slot.slot_id for s in m._gpu_submissions.values()} == {0, 1}
            assert all(not p.completed for p in m.gpu_reader._pending)
        waited.append(owner.subbatch._start)
        return wait(owner)
    monkeypatch.setattr(m, '_issue_gpu_read', record_issue)
    monkeypatch.setattr(m, '_wait_gpu_read', record_wait)
    observed = []
    def check(envelopes):
        for envelope in envelopes:
            index = envelope.dgrams[0].timestamp() - case.timestamp_base
            expected = case.expected.copy()
            expected.flat[0] = index
            actual = envelope.gpu_state.detector('fast').field('raw', 'arrayRaw').on_cpu[1]
            np.testing.assert_array_equal(actual, expected)
            observed.append(index)
    try:
        check(m._process_batch({}, {0: (case.packet, [])}, {}))
        check(m.finish())
        assert observed == list(range(1000))
        assert [start for start, _ in issued] == waited
        assert len(issued) > 2
        assert not m._gpu_submissions and not m.event_pool.reserved_count
        assert m._gpu_budget._held == 0
    finally:
        m.close()
