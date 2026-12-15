"""Transition delivery through the REAL `_process_batch` (issue #153).

Why this file exists, separately from `test_gpu_transition_order.py`: those
tests drive `_handle_steps` / `_yield_ready` / `_flush_event_pool` directly
and emulate `_process_batch`'s ordering in the test body. That is fine for
the queue mechanics, but it cannot cover a fix that LIVES in
`_process_batch` -- the test would be exercising its own copy of the fix.

Demonstrated: deleting the CPU-only branch's drain from `_process_batch`
leaves all 313 cases in the other two files passing. These three fail.

Each test names the production line it pins, so a reviewer can delete that
line and watch exactly one test fail:

  * the CPU-only branch's `_flush_event_pool()` when work is in flight --
    and that it is skipped for a transition-only packet;
  * `_drain_transitions()` in `_process_batch`'s terminal branch;
  * `_drain_transitions()` in `finish()`.
"""
from types import SimpleNamespace as NS

import pytest

from psana.event import EventEnvelope
from psana.gpu import gpu_events
from psana.psexp import TransitionId as T


class _Dgram:
    """A dgram carrying only what the delivery path reads from it."""

    def __init__(self, service, ts):
        self._service, self._ts = service, ts

    def service(self):
        return self._service

    def timestamp(self):
        return self._ts

    def env(self):
        return self._service << 24


class _Pool:
    """A pool whose flush() yields whatever submissions are in flight."""

    next_admission_slot_id = None  # this fixture models sequential GPU submission

    def __init__(self, harness):
        self._h = harness

    @property
    def active_count(self):
        return len(self._h.in_flight)

    def flush(self):
        while self._h.in_flight:
            yield self._h.ready(self._h.in_flight.pop(0))


class _Harness:
    def __init__(self):
        m = gpu_events.GpuEventManager.__new__(gpu_events.GpuEventManager)
        m.event_pool = _Pool(self)
        m.run = NS(runnum=1, _handle_transition=lambda dgrams: None)
        m.configs = [None]
        m.dm = None
        m.max_retries = 0
        m.use_smds = []
        m._first_batch_logged = True
        m._n_events = 0
        m._done = False
        m._closed = False
        m._group_inputs = None
        m._gpu_submissions = {}
        m.gpu_reader = None
        m.dsparms = NS(max_events=0, gpu_bulk_read=False)
        m.log_memory = m.log_high_water = lambda *a: None
        m._attach_gpu = lambda envelope, *a, **k: envelope
        m._trim_gpu_caches = lambda: None
        self.m, self.in_flight = m, []

    def ready(self, stamps):
        return NS(event_envelopes=[EventEnvelope([_Dgram(T.L1Accept, ts)])
                                   for ts in stamps],
                  gpu_results_by_ts={}, leases_by_ts={}, pending_d2h_by_ts={},
                  cached_cpu_results_by_ts={})


def _fake_event_manager(monkeypatch, timestamps):
    """Make EventManager yield one L1 envelope per timestamp.

    _process_batch builds its CPU envelopes from EventManager, so a fake is
    the smallest thing that lets the real method run without xtc files.
    """
    class _EM:
        exit_id = 0

        def __init__(self, *a, **k):
            pass

        def __iter__(self):
            for ts in timestamps:
                yield EventEnvelope([_Dgram(T.L1Accept, ts)])

    monkeypatch.setattr(gpu_events, 'EventManager', _EM)


def _stream(envelopes):
    return [(e.dgrams[0].service(), e.dgrams[0].timestamp())
            for e in envelopes]


def test_a_cpu_only_packet_drains_in_flight_work_before_its_events(monkeypatch):
    """Pins the `_flush_event_pool()` in _process_batch's CPU-only branch.

    A packet with no GPU work takes the `else` branch, whose events belong to
    no submission and so advance no sequence number. With an earlier GPU
    submission still in flight, the packet's own leading BeginStep carries
    that submission's seq -- so without the drain it comes due only AFTER
    these events, which it should precede. That is GPU-148-01 in the
    direction this work set out to fix.

    Delete the `if ... active_count: yield from self._flush_event_pool()`
    lines from the CPU-only branch and this test fails; the queue-mechanics
    tests in test_gpu_transition_order.py do not notice, because they
    perform that flush themselves.
    """
    h = _Harness()
    m = h.m
    # An earlier GPU packet's submission, left in flight and unretired.
    m._submit_seq = 1
    h.in_flight.append([100, 200])

    # This packet: a leading BeginStep, then two CPU-only events.
    transitions = [(T.BeginStep, [_Dgram(T.BeginStep, 250)])]
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    _fake_event_manager(monkeypatch, [300, 400])

    delivered = list(m._process_batch(
        {0: (b'smd', None)}, {}, {0: (b'step', [])}))

    assert _stream(delivered) == [
        (T.L1Accept, 100), (T.L1Accept, 200),   # the earlier submission
        (T.BeginStep, 250),                     # before the events it opens
        (T.L1Accept, 300), (T.L1Accept, 400),
    ], 'the CPU-only branch did not drain in-flight work first'


def test_a_transition_only_packet_does_not_drain_in_flight_work(monkeypatch):
    """Pins the `event_envelopes and` half of that same condition.

    A transition-only packet -- a BeginStep the EB broke on right after a
    full batch -- also takes the CPU-only branch, with NOTHING to order. The
    drain above exists to put CPU-only events behind in-flight GPU events;
    with no such events it only reinstates the step-boundary drain that
    StepScope removes (issue #153). So the pool must be left alone and the
    transition left queued: it goes out after the in-flight submission
    retires and before anything later, which the retire + drain below shows.

    Delete `event_envelopes and` from the condition and this fails: the
    packet drains the in-flight submission itself.
    """
    h = _Harness()
    m = h.m
    m._submit_seq = 1
    h.in_flight.append([100, 200])

    transitions = [(T.BeginStep, [_Dgram(T.BeginStep, 250)])]
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    _fake_event_manager(monkeypatch, [])          # no CPU-only events at all

    delivered = list(m._process_batch(
        {0: (b'smd', None)}, {}, {0: (b'step', [])}))

    assert delivered == [], 'a transition-only packet must deliver nothing itself'
    assert h.in_flight == [[100, 200]], 'it must not drain the pool'
    assert [e[2] for e in m._queued_transitions] == [T.BeginStep], \
        'the BeginStep must stay queued'

    # The in-flight submission retires on its own schedule; then the stream
    # ends. The BeginStep comes out after those events, never before.
    delivered += list(m._yield_ready(h.ready(h.in_flight.pop(0))))
    delivered += list(m._drain_transitions())
    assert _stream(delivered) == [
        (T.L1Accept, 100), (T.L1Accept, 200), (T.BeginStep, 250)]


def test_end_of_stream_delivers_a_trailing_endrun_after_its_events(monkeypatch):
    """Pins `_drain_transitions()` in _process_batch's terminal branch.

    _flush_event_pool deliberately releases nothing of its own -- it also runs
    mid-packet on memory pressure -- so the terminal branch must drain
    explicitly. Without it the EndRun is never delivered at all.
    """
    h = _Harness()
    m = h.m
    transitions = [(T.EndRun, [_Dgram(T.EndRun, 900)])]
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    _fake_event_manager(monkeypatch, [100, 200])

    delivered = list(m._process_batch(
        {0: (b'smd', None)}, {}, {0: (b'step', [])}))

    assert _stream(delivered) == [
        (T.L1Accept, 100), (T.L1Accept, 200), (T.EndRun, 900)]
    assert m._done, 'EndRun must terminate the stream'


def test_run_completeness_is_recorded_before_endrun_is_yielded(monkeypatch):
    """Pins the position of `_run_complete = ...` in the terminal branch.

    Run.events() returns on the EndRun envelope, so _process_batch stays
    suspended at the yield that delivered it and nothing after that yield
    runs. The flag must therefore be set before the drain, or close() reports
    "incomplete" for every normally ended run -- which is what a run-77
    stateful task showed on an A100 before this. Consumed here exactly as
    Run.events() consumes it: stop at EndRun.
    """
    h = _Harness()
    m = h.m
    m._run_complete = False
    transitions = [(T.EndRun, [_Dgram(T.EndRun, 500)])]
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    _fake_event_manager(monkeypatch, [100, 200])

    for envelope in m._process_batch({0: (b'smd', None)}, {}, {0: (b'step', [])}):
        if envelope.dgrams[0].service() == T.EndRun:
            break                       # the consumer returns here

    assert m._run_complete is True, 'EndRun was delivered but not recorded'

    # And a run cut by max_events is incomplete even with EndRun in the packet.
    h = _Harness()
    m = h.m
    m._run_complete = False
    m.dsparms = NS(max_events=1, gpu_bulk_read=False)
    _fake_event_manager(monkeypatch, [100, 200])
    for envelope in m._process_batch({0: (b'smd', None)}, {}, {0: (b'step', [])}):
        if envelope.dgrams[0].service() == T.EndRun:
            break
    assert m._run_complete is False


def test_finish_delivers_a_transition_left_queued(monkeypatch):
    """Pins `_drain_transitions()` in finish().

    finish() is the other end-of-stream path -- reached when the consumer
    stops before EndRun -- and has the same obligation: no further submission
    can come, so whatever is queued behind one that never happened is due.
    """
    h = _Harness()
    m = h.m
    # The transition must be queued BEHIND the in-flight submission, i.e.
    # seq == the number already submitted. _handle_steps stamps an entry with
    # the current _submit_seq, so submit first and queue second -- the order
    # a trailing BeginStep actually arrives in.
    #
    # Getting this backwards makes the test vacuous: an entry with seq=0
    # precedes the submission, so _yield_ready's own tail releases it during
    # the flush and finish() has nothing left to drain. Verified by deleting
    # the drain -- with seq=0 the test still passed.
    m._submit_seq = 1
    h.in_flight.append([100, 200])
    transitions = [(T.BeginStep, [_Dgram(T.BeginStep, 250)])]
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    list(m._handle_steps({0: (b'step', [])}))
    assert [e[0] for e in m._queued_transitions] == [1], (
        'precondition: the BeginStep sits behind the in-flight submission')

    m.close = lambda: None          # finish() closes in its finally
    delivered = list(m.finish())

    assert _stream(delivered) == [
        (T.L1Accept, 100), (T.L1Accept, 200), (T.BeginStep, 250)], (
        'finish() did not drain the queued transition')
    assert not m._queued_transitions, 'nothing may be left queued'


# --------------------------------------------------------------------------
# PR #344 review, R1, through the real `_process_batch`.
#
# The earlier cut-point test called `note_submitted(B)` by hand, which built
# in an assumption about where rowless submissions come from: it treated them
# as "submitted, nothing selected by the task filter". They also come from
# READ-AHEAD. Once max_events is reached, `_process_batch` still submits the
# remaining subbatches of the packet, and those carry no events at all.
#
# This drives the real cutoff computation so the distinction is observed
# rather than assumed. The gate that acts on it lives in EventPool.submit and
# is pinned structurally by
# test_read_ahead_past_the_cutoff_does_not_move_the_frontier; a submit()-level
# behavioural test needs the device harness.
# --------------------------------------------------------------------------

class _Scope(NS):
    pass


def _gpu_harness(monkeypatch, subbatch_stamps, max_events, scopes):
    """A manager whose GPU path runs for real, with the device parts faked.

    `subbatch_stamps` is one list of timestamps per subbatch, in submission
    order. Returns (manager, submissions), where submissions records
    (scope index, number of events the manager selected) per submission --
    the same probe the review reported as [(A, 2), (B, 0)].
    """
    h = _Harness()
    m = h.m
    m.dsparms = NS(max_events=max_events, gpu_bulk_read=False)
    m._step_generation = 0
    m._queued_transitions = []
    m._new_transitions = None
    m._submit_seq = m._retire_seq = 0

    submissions = []

    view = NS(has_work=True)

    class _Sub:
        def __init__(self, stamps, scope):
            self.timestamps, self.scope = stamps, scope
            self._end = len(stamps)
            self._parent = view          # _process_batch groups by parent view

    subbatches = [_Sub(s, scopes[i]) for i, s in enumerate(subbatch_stamps)]

    monkeypatch.setattr(gpu_events, 'GpuBatchView',
                        lambda packet, validate=False: view)
    m._plan_packets = lambda views, transitions: {
        id(v): NS(scope=scopes[0], transitions=(), next_generation=0,
                  begin_ts=0) for v in views}
    m._split_subbatches = lambda view, scope: list(subbatches)
    m._reposition_transitions = lambda placements, subs: None
    m._retire_issue_and_yield = lambda sub: iter(())
    m._wait_gpu_read = lambda pending: None

    def _submit_gpu(subbatch, gpu_read, sb_envelopes):
        submissions.append((subbatch.scope.index, len(sb_envelopes)))
    m._submit_gpu = _submit_gpu
    return m, submissions


def test_read_ahead_subbatches_after_the_cutoff_carry_no_events(monkeypatch):
    """R1's precondition, from the real manager.

    max_events=2, step A holding events 100 and 101, then a subbatch of step
    B. The manager submits B -- its reads were already planned -- but selects
    none of its events, because the cap was reached inside A. So a submission
    can be rowless because its events were never delivered, not because a
    task filter matched nothing, and the two must not advance the same
    counter.
    """
    A, B = _Scope(index=1, begin_ts=900), _Scope(index=2, begin_ts=1000)
    m, submissions = _gpu_harness(
        monkeypatch, [[100, 101], [200, 201]], max_events=2, scopes=[A, B])
    monkeypatch.setattr(gpu_events, '_iter_step_events', lambda b, c: [])
    _fake_event_manager(monkeypatch, [100, 101, 200, 201])

    list(m._process_batch({0: (b'smd', None)},
                          {0: (b'gpu', [])}, {0: (b'step', [])}))

    assert submissions == [(1, 2), (2, 0)], (
        'the manager submitted step B with no events selected; got '
        f'{submissions}')
    # The cap, not EndRun, ended the stream: the run is incomplete, which is
    # the status under which finalization decides what was truncated.
    assert m._done is True and m._run_complete is False


def test_the_cutoff_is_not_reached_when_every_event_fits(monkeypatch):
    """The control: with room for all four, both subbatches carry events and
    both are eligible. Without this, the test above would pass even if the
    manager had stopped submitting entirely."""
    A, B = _Scope(index=1, begin_ts=900), _Scope(index=2, begin_ts=1000)
    m, submissions = _gpu_harness(
        monkeypatch, [[100, 101], [200, 201]], max_events=0, scopes=[A, B])
    monkeypatch.setattr(gpu_events, '_iter_step_events', lambda b, c: [])
    _fake_event_manager(monkeypatch, [100, 101, 200, 201])

    list(m._process_batch({0: (b'smd', None)},
                          {0: (b'gpu', [])}, {0: (b'step', [])}))
    assert submissions == [(1, 2), (2, 2)], f'got {submissions}'


# --------------------------------------------------------------------------
# PR #344 review, R1 follow-up: eligible TRANSITION-only progress.
#
# The event-submission frontier says nothing about a step whose events are all
# in and whose EndStep has since gone out, which is the state an explicit
# early close finds after a transition-only packet. Finalization reported that
# step truncated and dropped the step the same packet opened, although the
# consumer had received both controls.
#
# Driven through the real `_process_batch` transition path and the real
# `close()`, with a real TaskWorkers whose worker emits in end_step, because
# the fix spans the two: the manager decides which controls are eligible and
# TaskWorkers decides what that means for completion.
# --------------------------------------------------------------------------

def _stateful_harness(monkeypatch, max_events=0):
    """A manager with a real TaskWorkers over one stream.

    Returns (manager, workers, records). The worker emits in end_step, so a
    record in `records` is proof that scope's hook pair ran, and its
    `complete` flag is what the review's expectations are about.
    """
    import sys

    import numpy as np

    from psana.gpu import GpuTask, GpuTaskWorker, RunInstance
    from psana.gpu.gpu_task_worker import TaskWorkers

    monkeypatch.setitem(sys.modules, 'cupy', NS(zeros=np.zeros, empty=np.empty))

    class _W(GpuTaskWorker):
        def process(self, batch, stream):
            pass

        def end_step(self, ctx, stream):
            ctx.emit('c', key='k', n=np.array([1]))

    records = []
    task = GpuTask(factory=_W, state_bytes_per_stream=0,
                   aggregate_outputs={'c': {'n': 'sum'}},
                   aggregate_sink=records.append)

    h = _Harness()
    m = h.m
    m.dsparms = NS(max_events=max_events, gpu_bulk_read=False)
    m._closing = False
    m._iter = None
    m._task_constants = None
    m._run_complete = False
    m._past_cutoff = False
    # close() is exercised for its finalization order; the pipeline's own
    # resource teardown is covered by test_gpu_task_worker_finish.py.
    m._close_resources = lambda collective=True: None

    # Two streams: the reducer finishes a scope only once EVERY stream has
    # reported it, so a catch-up that reaches one stream and not the other
    # delivers nothing. With one stream that is unobservable.
    workers = TaskWorkers.build(
        task, streams=[None, None], budget=NS(available=lambda: 10 ** 6),
        run_instance=RunInstance('xpp', 1, 123, 0), input_preparers={},
        margin=0, scopes=m._known_scopes())
    m._task_workers = workers
    return m, workers, records


def _packet(monkeypatch, m, transitions, events=()):
    """Run one transition-only (or CPU-only) packet through _process_batch."""
    monkeypatch.setattr(gpu_events, '_iter_step_events',
                        lambda b, c: list(transitions))
    _fake_event_manager(monkeypatch, list(events))
    return list(m._process_batch({0: (b'smd', None)}, {},
                                 {0: (b'step', [])}))


def test_an_early_close_keeps_the_steps_whose_controls_were_delivered(monkeypatch):
    """R1 follow-up. Step A's events are in and retired; a transition-only
    packet then delivers EndStep A and BeginStep B; the consumer closes before
    any event of B.

    A is complete -- its EndStep was delivered, which can only happen after
    every event of A -- and B was entered, so it gets its hook pair and is
    finalized as an empty incomplete step. Before this, only A's record
    existed and it was marked truncated.
    """
    m, w, records = _stateful_harness(monkeypatch)

    # BeginStep A. The manager appends scope A and, with nothing in flight,
    # delivers the control in the same packet.
    delivered = _packet(monkeypatch, m, [(T.BeginStep, [_Dgram(T.BeginStep, 100)])])
    assert _stream(delivered) == [(T.BeginStep, 100)]
    A = m._scopes[1]
    assert A.begin_ts == 100

    # A's event work: admitted, then retired. These are the two calls
    # EventPool.submit makes for a subbatch that carries rows.
    w.note_submitted(A)
    w.enter_scope(0, A, None)

    # EndStep A, then BeginStep B, with no event of B behind them.
    delivered = _packet(monkeypatch, m, [
        (T.EndStep, [_Dgram(T.EndStep, 150)]),
        (T.BeginStep, [_Dgram(T.BeginStep, 200)])])
    assert _stream(delivered) == [(T.EndStep, 150), (T.BeginStep, 200)], \
        'both controls reached the consumer'
    B = m._scopes[2]
    assert B.begin_ts == 200

    m.close()                                   # the explicit early close

    assert not m._run_complete, 'no EndRun: the run is incomplete'
    by_ts = {r.begin_ts: r.complete for r in records}
    assert by_ts == {100: True, 200: False}, (
        'expected A complete and B an entered incomplete step; got '
        f'{by_ts}')


def test_controls_past_the_cutoff_are_still_excluded(monkeypatch):
    """The guard on the test above: delivery alone must not make a control
    eligible.

    _process_batch's terminal branch drains EVERY queued transition, so once
    max_events has cut the stream the read-ahead controls go out too. Counting
    those is the original R1 defect -- a fully delivered step reported
    truncated and the next step given hooks and output for events nobody
    received. Delete the `note_cutoff()` report and this fails while the test
    above still passes.
    """
    m, w, records = _stateful_harness(monkeypatch, max_events=1)

    _packet(monkeypatch, m, [(T.BeginStep, [_Dgram(T.BeginStep, 100)])])
    A = m._scopes[1]
    w.note_submitted(A)
    w.enter_scope(0, A, None)

    # The cap is already used up, so this packet's event is not delivered and
    # the two controls behind it go out only through the terminal drain.
    m._n_events = 1
    delivered = _packet(monkeypatch, m, [
        (T.EndStep, [_Dgram(T.EndStep, 150)]),
        (T.BeginStep, [_Dgram(T.BeginStep, 200)])], events=[160])

    assert m._done and w._cut, 'the cap, not EndRun, ended the stream'
    assert (T.L1Accept, 160) not in _stream(delivered), \
        'the event past the cap was never delivered'

    m.close()

    by_ts = {r.begin_ts: r.complete for r in records}
    assert by_ts == {100: False}, (
        "A stays truncated -- its EndStep was read-ahead -- and B, whose "
        f'BeginStep was too, gets no hooks and no output; got {by_ts}')


@pytest.mark.parametrize('a_retired', [True, False])
def test_a_cut_runs_step_flags_do_not_depend_on_gpu_retirement(monkeypatch,
                                                               a_retired):
    """A cut run must report the same steps however the device was scheduled.

    `max_events=2` with the cap landing exactly on step A's last event. The
    cap is only detected when the NEXT packet's first event is tried, so the
    transition-only packet carrying EndStep A and BeginStep B is processed
    while the run still looks live. Whether those controls are RELEASED there
    depends on whether A's submission has retired -- retirement is itself a
    release site -- so it varies with device timing, not with the data.

    Both parametrisations must therefore agree. Filtering controls at release
    time instead of reporting the cutoff once gave `(True, False)` for A when
    A had retired and `(False, True)` when it had not, for identical input.
    """
    m, w, records = _stateful_harness(monkeypatch, max_events=2)

    _packet(monkeypatch, m, [(T.BeginStep, [_Dgram(T.BeginStep, 90)])])
    A = m._scopes[1]
    w.note_submitted(A)
    w.enter_scope(0, A, None)
    # Two events fill the cap exactly, so the per-timestamp check never fires
    # and the run is NOT yet cut.
    m._n_events = 2
    m._submit_seq = 1
    if a_retired:
        m._retire_seq = 1
    else:
        m._retire_seq = 0
        m.event_pool._h.in_flight.append([100, 101])

    _packet(monkeypatch, m, [(T.EndStep, [_Dgram(T.EndStep, 150)]),
                             (T.BeginStep, [_Dgram(T.BeginStep, 200)])])
    # Now the cap bites, on B's first event.
    _packet(monkeypatch, m, [], events=[200, 201])
    m.close()
    # Deliberately no assertion on _cut here: that is the guard test's job,
    # and asserting it would fire first and hide the records below, which are
    # what this test is about.

    got = {r.begin_ts: (r.complete, r.truncated)
           for r in records if r.begin_ts is not None}
    assert got == {90: (False, True)}, (
        'a cut run takes completion from the event frontier alone, so A is '
        f'truncated and B gets nothing, whatever the device did; got {got}')
