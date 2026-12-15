"""Reservations and read owners must survive until explicit ownership transfer."""
import sys
from types import SimpleNamespace as NS

import pytest

from psana.gpu.gpu_stream import EventPool
from test_gpu_input_window import Stream, Token


@pytest.fixture
def pool(monkeypatch):
    # No synchronization should occur merely to claim a free execution slot.
    class NoWaitStream(Stream):
        def synchronize(self):
            raise AssertionError('slot reservation waited for CUDA')
    monkeypatch.setitem(sys.modules, 'cupy', NS(cuda=NS(Stream=NoWaitStream, Event=Token)))
    return EventPool(n=2)


def test_distinct_reservations_exhaust_capacity_without_advancing_submission(pool):
    a, b = pool.reserve_slot(), pool.reserve_slot()
    assert (a.slot_id, b.slot_id) == (0, 1)
    assert pool.reserve_slot() is None
    assert pool.next_slot_id == 0
    assert pool.active_count == 0 and pool.reserved_count == 2
    assert pool.reserved_stream(a) is pool.streams[0]
    pool.cancel_reservation(b)
    replacement = pool.reserve_slot()
    assert replacement.slot_id == 1 and replacement is not b
    assert pool.reservation_active(a) and not pool.reservation_active(b)


def test_stale_foreign_and_duplicate_reservations_do_not_release_other_owner(pool):
    a = pool.reserve_slot(0)
    with pytest.raises(RuntimeError, match='reserved'):
        pool.reserve_slot(0)
    foreign = EventPool(n=2).reserve_slot(0)
    for token in (foreign, NS(slot_id=0)):
        with pytest.raises(RuntimeError, match='reservation'):
            pool.cancel_reservation(token)
    assert pool.reservation_active(a)
    pool.cancel_reservation(a)
    b = pool.reserve_slot(0)
    with pytest.raises(RuntimeError, match='reservation'):
        pool.cancel_reservation(a)
    assert pool.reservation_active(b)


def test_reservation_cannot_be_bypassed_or_submitted_out_of_order(pool):
    a, b = pool.reserve_slot(), pool.reserve_slot()
    with pytest.raises(RuntimeError, match='reserved'):
        pool.submit(None, None, [])
    with pytest.raises(RuntimeError, match='order'):
        pool.submit(None, None, [], reservation=b)
    assert pool.reservation_active(a) and pool.reservation_active(b)
    first = pool.submit(None, None, [], reservation=a)
    assert first.slot_id == 0 and not pool.reservation_active(a)
    assert pool.active_count == pool.reserved_count == 1
    with pytest.raises(RuntimeError, match='reservation'):
        pool.cancel_reservation(a)
    with pytest.raises(RuntimeError, match='occupied'):
        pool.reserve_slot(0)
    second = pool.submit(None, None, [], reservation=b)
    assert second.slot_id == 1 and pool.reserved_count == 0
    assert pool._slots == [first, second]


def test_cancelling_head_keeps_later_reservation_behind_ring_head(pool):
    a, b = pool.reserve_slot(), pool.reserve_slot()
    assert pool.begin_retire_next() is None
    assert list(pool.flush()) == []
    assert pool.reserved_count == 2
    pool.cancel_reservation(a)
    assert pool.next_slot_id == 0
    with pytest.raises(RuntimeError, match='order'):
        pool.submit(None, None, [], reservation=b)
    replacement = pool.reserve_slot(0)
    pool.submit(None, None, [], reservation=replacement)
    assert pool.submit(None, None, [], reservation=b).slot_id == 1


@pytest.mark.parametrize('unknown_completion', [False, True])
def test_failed_execution_transfers_reservation_only_when_quarantined(monkeypatch, unknown_completion):
    class FailingEvent(Token):
        def record(self, stream):
            raise RuntimeError('producer event failed')
    class MaybeFailedStream(Stream):
        fail = unknown_completion
        def synchronize(self):
            if self.fail:
                raise RuntimeError('CUDA completion unknown')
    monkeypatch.setitem(sys.modules, 'cupy', NS(cuda=NS(Stream=MaybeFailedStream, Event=FailingEvent)))
    pool = EventPool(n=2)
    a = pool.reserve_slot(0)
    message = 'CUDA completion unknown' if unknown_completion else 'producer event failed'
    with pytest.raises(RuntimeError, match=message):
        pool.submit(None, None, [], reservation=a)
    if unknown_completion:
        assert pool.next_slot_id == 1 and pool.active_count == 1
        assert not pool.reservation_active(a)
        with pytest.raises(RuntimeError, match='reservation'):
            pool.cancel_reservation(a)
        with pytest.raises(RuntimeError, match='occupied'):
            pool.reserve_slot(0)
        with pytest.raises(RuntimeError, match='completion unknown'):
            list(pool.flush())
        assert pool.active_count == 1
        MaybeFailedStream.fail = False
        list(pool.flush())
        assert pool.active_count == 0
    else:
        assert pool.next_slot_id == 0 and pool.active_count == 0
        assert pool.reservation_active(a)
        pool.cancel_reservation(a)
    assert pool.reserved_count == 0


def manager_with_read(pool):
    from psana.gpu.gpu_events import GpuEventManager
    from psana.gpu.gpu_budget import _GpuBudget
    manager = GpuEventManager.__new__(GpuEventManager)
    manager.event_pool = pool
    manager.dm = None
    manager._input_batch_id = 7
    manager._gpu_budget = _GpuBudget(100)
    manager._reserve_gpu_subbatch = lambda *args: manager._gpu_budget.hold(80)
    manager.input_preparers = {}
    manager.gpu_xtc_parser = None
    pending = NS(completed=False)
    def wait(read):
        assert read is pending
        pending.completed = True
        return 'input'
    manager.gpu_reader = NS(issue_batch=lambda *a, **kw: pending, wait_batch=wait)
    return manager, pending


def test_ready_read_retains_its_token_hold_and_captured_context_until_submit(pool, monkeypatch):
    manager, pending = manager_with_read(pool)
    subbatch = NS(scope=object())
    owner = manager._issue_gpu_read(subbatch, 0)
    assert owner.pending is pending and owner.scope is subbatch.scope
    assert manager._gpu_budget._held == 80
    assert pool.reservation_active(owner.slot)
    with pytest.raises(RuntimeError, match='not ready'):
        manager._submit_gpu(subbatch, owner, [])
    from psana.gpu.gpu_budget import GpuMemoryPressureError
    with pytest.raises(GpuMemoryPressureError):
        manager._issue_gpu_read(NS(), 1)
    assert manager._wait_gpu_read(owner) is owner
    assert manager._wait_gpu_read(owner) is owner  # no second read collection
    assert pending.completed and owner.read == 'input'
    assert manager._gpu_budget._held == 80 and pool.reservation_active(owner.slot)
    manager._input_batch_id = 99
    calls = []
    submit = pool.submit
    def capture(*args, **kwargs):
        calls.append(kwargs)
        return submit(*args, **kwargs)
    monkeypatch.setattr(pool, 'submit', capture)
    record = manager._submit_gpu(subbatch, owner, [])
    assert calls[0]['batch_id'] == 7 and calls[0]['reservation'] is owner.slot
    assert record.slot_id == 0 and manager._submit_seq == 1
    assert manager._gpu_budget._held == 0 and not manager._gpu_submissions
    assert not pool.reservation_active(owner.slot) and pool.active_count == 1
    with pytest.raises(RuntimeError, match='unowned'):
        manager._wait_gpu_read(owner)
    with pytest.raises(RuntimeError, match='unowned'):
        manager._submit_gpu(subbatch, owner, [])


def test_unknown_read_completion_keeps_claim_and_hold_until_cleanup_retry(pool):
    manager, pending = manager_with_read(pool)
    owner = manager._issue_gpu_read(NS(), 0)
    def fail(read):
        raise RuntimeError('read completion unknown')
    manager.gpu_reader.wait_batch = fail
    with pytest.raises(RuntimeError, match='completion unknown'):
        manager._wait_gpu_read(owner)
    with pytest.raises(RuntimeError, match='completion unknown'):
        manager._drain_pending_gpu_read()
    assert pool.reservation_active(owner.slot) and manager._gpu_budget._held == 80
    assert manager._gpu_submissions == {0: owner}
    completed = []
    def finish(read):
        completed.append(read)
        read.completed = True
    manager.gpu_reader.wait_batch = finish
    manager._drain_pending_gpu_read()
    manager._drain_pending_gpu_read()
    assert completed == [pending]
    assert pool.reserved_count == 0 and manager._gpu_budget._held == 0
    assert not manager._gpu_submissions


def test_trim_rejects_reserved_slots_and_read_records(pool):
    manager, _ = manager_with_read(pool)
    calls = []
    manager.gpu_reader.trim_free_buffers = lambda: calls.append('trim')
    token = pool.reserve_slot(0)
    with pytest.raises(RuntimeError, match='reservations'):
        manager._trim_gpu_caches()
    pool.cancel_reservation(token)
    owner = manager._issue_gpu_read(NS(), 0)
    manager._wait_gpu_read(owner)
    with pytest.raises(RuntimeError, match='reservations'):
        manager._trim_gpu_caches()
    assert calls == []
    manager._drain_pending_gpu_read()
    manager._trim_gpu_caches()
    assert calls == ['trim']


def test_manager_releases_unused_hold_but_not_quarantined_execution(monkeypatch):
    from psana.gpu.gpu_events import _GpuSubmission
    from psana.gpu.gpu_budget import _GpuBudget
    from psana.gpu.gpu_events import GpuEventManager
    budget = _GpuBudget(100)
    class FailingEvent(Token):
        def record(self, stream):
            budget.reserve(20)
            raise RuntimeError('producer event failed')
    class FailedStream(Stream):
        fail = True
        def synchronize(self):
            if self.fail:
                raise RuntimeError('completion unknown')
    monkeypatch.setitem(sys.modules, 'cupy', NS(cuda=NS(Stream=FailedStream, Event=FailingEvent)))
    pool = EventPool(n=2)
    manager = GpuEventManager.__new__(GpuEventManager)
    manager.event_pool, manager.gpu_xtc_parser = pool, None
    submission = _GpuSubmission(None, pool.reserve_slot(0), 0, None,
                                hold=budget.hold(80), ready=True)
    manager._gpu_submissions = {0: submission}
    with pytest.raises(RuntimeError, match='completion unknown'):
        manager._submit_gpu(None, submission, [])
    assert budget._held == 0 and budget.committed() == 20
    assert not manager._gpu_submissions and not pool.reserved_count
    assert pool.active_count == 1 and pool.next_slot_id == 1
    assert getattr(manager, '_submit_seq', 0) == 0
    with pytest.raises(RuntimeError, match='reservation'):
        pool.cancel_reservation(submission.slot)
    FailedStream.fail = False
    list(pool.flush())
    assert pool.active_count == 0


def test_cleanup_attempts_each_registered_owner_after_a_completed_read_error(pool):
    # Exercise cleanup's registry independently of the stage-one serial admission
    # guard. Each record has its own hold, and no two holds are entered together.
    from psana.gpu.gpu_events import _GpuSubmission
    manager, _ = manager_with_read(pool)
    a, b = NS(completed=False), NS(completed=False)
    owners = [_GpuSubmission(None, pool.reserve_slot(slot), 0, None,
                             hold=manager._gpu_budget.hold(size), pending=pending)
              for slot, size, pending in ((0, 30, a), (1, 40, b))]
    manager._gpu_submissions = dict(enumerate(owners))
    waits = []
    def wait(pending):
        waits.append(pending)
        pending.completed = True
        if pending is a:
            raise RuntimeError('first read failed after completion')
        assert manager._gpu_budget._held == 40
    manager.gpu_reader.wait_batch = wait
    with pytest.raises(RuntimeError, match='first read failed'):
        manager._drain_pending_gpu_read()
    assert waits == [a, b] and not manager._gpu_submissions
    assert manager._gpu_budget._held == 0 and pool.reserved_count == 0
    manager._drain_pending_gpu_read()
    assert waits == [a, b]


def test_early_close_drains_per_dgram_owner_before_reader_close_once(pool):
    manager, pending = manager_with_read(pool)
    manager._closed = manager._closing = False
    manager._issue_gpu_read(NS(), 0)
    log = []
    wait = manager.gpu_reader.wait_batch
    def collect(pending):
        log.append('read-complete')
        return wait(pending)
    manager.gpu_reader.wait_batch = collect
    def close_reader():
        assert pending.completed and manager._gpu_budget._held == 0
        assert pool.reserved_count == 0
        log.append('reader-close')
    manager.gpu_reader.close = close_reader
    manager.close()
    manager.close()
    assert log == ['read-complete', 'reader-close'] and manager._closed
