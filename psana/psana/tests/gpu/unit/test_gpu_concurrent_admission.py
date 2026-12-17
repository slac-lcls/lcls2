"""Controller admission must fill independent slots before collecting reads."""
import pytest

from test_gpu_bulk_read import io
from test_gpu_group_runtime import build
from psana.gpu.gpu_kvikio_read import KvikioGpuReader
from psana.gpu.gpu_stream import EventPool


def case(io, monkeypatch, mixed_packet, *, grouped, depth=2):
    m = build(io, monkeypatch)
    m.max_retries, m.use_smds = 0, []
    m.event_pool = EventPool(n=depth)
    m.dsparms.n_gpu_streams = depth
    if grouped:
        # Large independent groups avoid the intentional one-small-group credit.
        m.dsparms.gpu_bulk_target_bytes = 1
    else:
        m.gpu_reader.close()
        m.gpu_reader = KvikioGpuReader(n_slots=depth, budget=m._gpu_budget, bulk_read=False)
        m.dsparms.gpu_bulk_read = False
        m._group_inputs = None
        m.gpu_xtc_parser = None
    # Admission ranges remain small, while the actual budget permits overlap.
    m._admission_capacity = 128
    m._subbatch_budget_bytes = 64
    io.files['/fast'] = bytes(range(160)) * 2
    packet = mixed_packet(n_events=40, fast_size=8, slow_size=8, interval=100)
    return m, packet


@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('depth', [1, 2])
def test_real_controller_fills_reads_before_wait_and_refills_in_order(
        io, monkeypatch, mixed_packet, grouped, depth):
    m, packet = case(io, monkeypatch, mixed_packet, grouped=grouped, depth=depth)
    issue, wait = m._issue_gpu_read, m._wait_gpu_read
    issued, waited, owners = [], [], []
    def record_issue(subbatch, slot):
        owner = issue(subbatch, slot)
        issued.append(subbatch._start)
        owners.append(owner)
        assert len(m._gpu_submissions) + m.event_pool.active_count <= depth
        return owner
    def record_wait(owner):
        if not waited:
            assert len(issued) == depth
            assert all(not f.gets for f in io.futures)
            assert len({x.slot.slot_id for x in owners}) == depth
        waited.append(owner.subbatch._start)
        return wait(owner)
    monkeypatch.setattr(m, '_issue_gpu_read', record_issue)
    monkeypatch.setattr(m, '_wait_gpu_read', record_wait)
    try:
        output = list(m._process_batch({}, {0: (packet, [])}, {}))
        output.extend(m.finish())
        assert [e.dgrams[0].timestamp() for e in output] == list(range(1000, 1040))
        assert len(issued) > depth and issued == waited == sorted(set(issued))
        assert not m._gpu_submissions and not m.event_pool.reserved_count
        assert m._gpu_budget._held == 0
        assert all(f.gets == 1 for f in io.futures)
    finally:
        m.close()


@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('failure', ['read', 'cpu', 'submit'])
def test_failure_with_two_pending_owners_drains_every_read(
        io, monkeypatch, mixed_packet, grouped, failure):
    from psana.gpu import gpu_events
    m, packet = case(io, monkeypatch, mixed_packet, grouped=grouped)
    if failure == 'read':
        io.fail_get = 0
    elif failure == 'submit':
        def broken_submit(*args, **kwargs):
            raise RuntimeError('submission failed')
        monkeypatch.setattr(m.event_pool, 'submit', broken_submit)
    else:
        class BrokenCPU:
            def __init__(self, *args):
                assert len(m._gpu_submissions) == 2
                raise RuntimeError('CPU preparation failed')
        monkeypatch.setattr(gpu_events, 'EventManager', BrokenCPU)
    try:
        with pytest.raises(RuntimeError, match='completion|CPU preparation|submission failed'):
            list(m._process_batch({0: (b'cpu', [])} if failure == 'cpu' else {},
                                  {0: (packet, [])}, {}))
        assert m._gpu_submissions  # another pending owner survives the first error
        batch_id = m._input_batch_id
        with pytest.raises(RuntimeError, match='outstanding'):
            list(m._process_batch({}, {0: (packet, [])}, {}))
        assert m._input_batch_id == batch_id
        assert not m.event_pool.active_count
    finally:
        if failure == 'cpu':
            # Both reads are still pending. A failed first collection during
            # close must not prevent the other owner from being drained.
            assert all(f.gets == 0 for f in io.futures)
            io.fail_get = 0
            with pytest.raises(RuntimeError, match='completion'):
                m.close()
            assert all(f.gets == 1 for f in io.futures)
            assert not m._gpu_submissions and m.event_pool.reserved_count == 0
            assert m._gpu_budget._held == 0 and not m._closed
        m.close()
    assert all(f.gets == 1 for f in io.futures)
    assert all(h.closed for h in io.handles)
    assert m._gpu_budget._held == 0
    assert not m._gpu_submissions and m.event_pool.reserved_count == 0
    assert not m.gpu_reader._pending
    m.close()


@pytest.mark.parametrize('grouped', [False, True])
def test_max_events_and_generator_close_release_prefetched_reads(
        io, monkeypatch, mixed_packet, grouped):
    m, packet = case(io, monkeypatch, mixed_packet, grouped=grouped)
    m.dsparms.max_events = 1
    loop = m._process_batch({}, {0: (packet, [])}, {})
    try:
        assert next(loop).dgrams[0].timestamp() == 1000
    finally:
        loop.close()
        m.close()
    assert all(f.gets == 1 for f in io.futures)
    assert not m._gpu_submissions and m.event_pool.reserved_count == 0
    assert m._gpu_budget._held == 0


def test_multiple_records_keep_separate_holds_and_fifo_submission(pool):
    from types import SimpleNamespace as NS
    from test_gpu_submission_ownership import manager_with_read
    from psana.gpu.gpu_budget import GpuMemoryPressureError
    m, _ = manager_with_read(pool)
    m._reserve_gpu_subbatch = lambda *args: m._gpu_budget.hold(40)
    m.gpu_reader.issue_batch = lambda *a, **k: NS(completed=False)
    def wait(pending):
        pending.completed = True
        return None
    m.gpu_reader.wait_batch = wait
    a, b = NS(), NS()
    first, second = m._issue_gpu_read(a, 0), m._issue_gpu_read(b, 1)
    assert first.hold is not second.hold and m._gpu_budget._held == 80
    assert m._gpu_budget._active_hold is None
    with pytest.raises(GpuMemoryPressureError):
        m._gpu_budget.hold(21)
    m._submit_gpu(a, m._wait_gpu_read(first), [])
    assert m._gpu_budget._held == 40 and pool.reservation_active(second.slot)
    m._submit_gpu(b, m._wait_gpu_read(second), [])
    assert not m._gpu_submissions and m._gpu_budget._held == 0


from test_gpu_submission_ownership import pool  # noqa: E402,F401


def test_real_pre_io_pressure_submits_pending_then_trims_and_retries(
        io, monkeypatch, mixed_packet):
    m, packet = case(io, monkeypatch, mixed_packet, grouped=False)
    m._gpu_budget._limit = 128
    # A conservative preparation estimate leaves 16 unused bytes in each hold.
    # A's 64 raw bytes + its hold leave insufficient credit for B's 80-byte
    # admission. B must wait for A's submission, then cached storage trimming.
    m._task_input_requirements = lambda *args: [(16, 0)]
    trims, issued = [], []
    trim, issue = m._trim_gpu_caches, m.gpu_reader.issue_batch
    def record_trim():
        assert not m._gpu_submissions
        assert m.event_pool.active_count == m.event_pool.reserved_count == 0
        assert m._gpu_budget._held == 0
        trims.append(True)
        trim()
    def record_issue(subbatch, *args, **kwargs):
        issued.append(subbatch._start)
        return issue(subbatch, *args, **kwargs)
    monkeypatch.setattr(m, '_trim_gpu_caches', record_trim)
    monkeypatch.setattr(m.gpu_reader, 'issue_batch', record_issue)
    try:
        observed = list(m._process_batch({}, {0: (packet, [])}, {}))
        observed.extend(m.finish())
        assert [e.dgrams[0].timestamp() for e in observed] == list(range(1000, 1040))
        assert trims and issued == [0, 8, 16, 24, 32]
        assert all(f.gets == 1 for f in io.futures)
        assert m._gpu_budget._held == 0
    finally:
        m.close()


def test_ordered_admission_query_never_skips_an_occupied_head(pool):
    a = pool.reserve_slot(0)
    assert pool.next_admission_slot_id == 1
    b = pool.reserve_slot(1)
    assert pool.next_admission_slot_id is None
    pool.submit(None, None, [], reservation=a)
    assert pool.next_admission_slot_id is None
    pool.cancel_reservation(b)
    assert pool.next_admission_slot_id == 1
    pool.submit(None, None, [])
    assert pool.next_admission_slot_id is None


def test_parser_exhaustion_fails_before_io_and_returns_execution_claim(
        io, monkeypatch, mixed_packet):
    from psana.gpu.gpu_budget import GpuMemoryPressureError
    m, packet = case(io, monkeypatch, mixed_packet, grouped=True)
    m.gpu_xtc_parser._owners = [object()] * 30
    try:
        with pytest.raises(GpuMemoryPressureError, match='parser slots'):
            list(m._process_batch({}, {0: (packet, [])}, {}))
        assert not io.futures
        assert not m._gpu_submissions and not m.event_pool.reserved_count
        assert not m.gpu_xtc_parser._reservations and m._gpu_budget._held == 0
    finally:
        m.close()
