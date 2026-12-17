"""Per-stream worker instances for ``GpuTask(factory=...)`` (PR #270 phase 1).

The declaration lives in gpu_task; this module owns what the manager does
with it: mint the run instance identity, build one ``GpuTaskWorker`` per CUDA
execution stream at setup inside a budget reservation, hand each ``process``
call to the right instance, and run ``end_run``/``close`` exactly once when
the run's stream is over. CuPy is imported only inside methods that allocate.
"""
from collections import Counter
from contextlib import nullcontext
from typing import NamedTuple

import numpy as np

from .gpu_allocation import POOL_BLOCK, allocation_capacity
from .gpu_budget import GpuMemoryPressureError
from .gpu_task import GpuTaskWorker


class RunInstance(NamedTuple):
    """Identity of one opening of a run, identical on every BD.

    The run number alone can repeat within a job (the same run opened twice,
    two experiments sharing a number), so records that outlive the run carry
    this instead. ``ordinal`` counts earlier openings of the same
    ``(expt, runnum)`` in this process; every rank opens runs in the same
    order, so every BD computes the same value without communicating. Unique
    within a job; cross-job uniqueness is the sink's concern.
    """
    expt: object
    runnum: object
    begin_run_ts: object
    ordinal: int


_openings = Counter()


def mint_run_instance(run):
    """One RunInstance per opened run, from what Run already knows.

    Cached on the run object, so a second events()/steps() call on the same
    Run -- which builds a second manager on the MPI path -- reuses it: the
    ordinal counts openings of the run, not managers.
    """
    cached = getattr(run, '_gpu_run_instance', None)
    if cached is not None:
        return cached
    key = (getattr(run, 'expt', None), getattr(run, 'runnum', None))
    ordinal = _openings[key]
    _openings[key] += 1
    instance = RunInstance(key[0], key[1], getattr(run, 'timestamp', None), ordinal)
    try:
        run._gpu_run_instance = instance
    except (AttributeError, TypeError):
        pass
    return instance


class InputSpec(NamedTuple):
    """Per-event shape and dtype of a declared dense input, from validated
    configuration rather than from any event -- so an instance that never
    receives an event can still size its state."""
    event_shape: tuple
    dtype: object


def state_bytes(*arrays):
    """The reservation ``ctx.state`` needs for these ``(shape, dtype)`` pairs.

    Each allocation is charged at the pool's rounded capacity, not its exact
    byte count, so a reservation summed from ``nbytes`` comes up short by a
    few hundred bytes per array. Use this for ``state_bytes_per_stream``.
    """
    total = 0
    for shape, dtype in arrays:
        dims = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        nbytes = int(np.prod([int(n) for n in dims], dtype=np.int64)) * np.dtype(dtype).itemsize
        total += ((nbytes + POOL_BLOCK - 1) // POOL_BLOCK) * POOL_BLOCK
    return total


class StateAllocator:
    """Device allocations charged against one instance's setup reservation.

    The reservation was committed to the budget at setup, so allocations here
    are NOT charged to it again; they are counted against the reservation and
    refused beyond it. References are dropped in ``release()``, after which
    the manager returns the reservation to the budget.
    """

    def __init__(self, reservation):
        self.reservation = int(reservation)
        self.used = 0
        self._arrays = []

    def _take(self, shape, dtype, fill):
        import cupy as cp
        dtype = np.dtype(dtype)
        dims = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        nbytes = int(np.prod([int(n) for n in dims], dtype=np.int64)) * dtype.itemsize
        capacity = allocation_capacity(cp, nbytes)
        if self.used + capacity > self.reservation:
            raise GpuMemoryPressureError(
                f'task state reservation exceeded: {self.used} used + {capacity} '
                f'requested > {self.reservation} reserved per stream '
                f'(GpuTask.state_bytes_per_stream)')
        array = (cp.zeros if fill == 0 else cp.empty)(dims, dtype=dtype)
        self.used += capacity
        self._arrays.append(array)
        return array

    def zeros(self, shape, dtype):
        return self._take(shape, dtype, 0)

    def empty(self, shape, dtype):
        return self._take(shape, dtype, None)

    def release(self):
        self._arrays.clear()
        self.used = 0


class WorkerContext:
    """What a lifecycle hook may see. Deliberately no EnvStore, no scan/step
    payload values, no SlowUpdate values, no communicator (PR #172 scope)."""

    def __init__(self, run_instance, stream_index, state, input_specs, reducer=None):
        self.run_instance = run_instance
        self.stream_index = stream_index
        self.state = state
        self.step_scope = None          # the step a step hook is about
        self.run_status = None          # "complete" | "incomplete" | "failed", in end_run
        self._input_specs = input_specs
        self._reducer = reducer
        self._hook = None               # name of the hook currently running
        # Optional backend hook: device_emit(name, key, fields_on_device,
        # stream_index, begin_ts) -> bool, begin_ts None for a run-level
        # record.  Returns True if it took the record (it then owns the merge
        # and the completion of that output), False to fall back to the host
        # reducer.  Set by LegateDataSource for Aggregate-declared outputs;
        # never set on the serial/MPI paths.
        self._device_emit = None
        # Companion of _device_emit: device_scope_done(begin_ts, truncated),
        # called after every end_step exactly where the host reducer's
        # scope_done is, so the backend can flag truncated steps the same way.
        self._device_scope_done = None

    def input_spec(self, name):
        try:
            return self._input_specs[name]
        except KeyError:
            raise KeyError(f'{name!r} is not a declared dense input of this task') from None

    def emit(self, name, key, **fields):
        """Deliver a keyed snapshot of device arrays to the aggregate sink.

        Allowed in end_step and end_run only. Each array is copied to the host
        on this instance's stream and the copy is waited for before returning,
        so the worker may clear or reuse the array immediately; this waits on
        one stream's own work, never on the pool. The record is keyed
        (run_instance, step_scope.begin_ts, key) -- begin_ts None in end_run
        -- and merged by the reducer with the other streams' records.
        """
        if self._hook not in ('end_step', 'end_run'):
            raise RuntimeError('ctx.emit is allowed in end_step and end_run only')
        if self._reducer is None:
            raise RuntimeError('ctx.emit requires GpuTask(aggregate_outputs=..., aggregate_sink=...)')
        if self._device_emit is not None and self._device_emit(
                name, key, fields, self.stream_index,
                None if self.step_scope is None else self.step_scope.begin_ts):
            return
        host = {}
        for fname, array in fields.items():
            get = getattr(array, 'get', None)
            # CuPy: a D2H copy on the current (this instance's) stream that
            # blocks until it lands. NumPy stand-ins pass straight through.
            host[fname] = np.asarray(get() if callable(get) else array)
        begin_ts = None if self.step_scope is None else self.step_scope.begin_ts
        self._reducer.add(name, self.run_instance, begin_ts, key, host, self.stream_index)


def _entered(stream):
    """`with stream:` when it is a CUDA stream; tests pass None."""
    return nullcontext() if stream is None else stream


# Last-resort owner for state a budget stand-in cannot quarantine. Never
# released, which is the safe direction: the alternative is dropping arrays
# a stream may still be reading.
_UNQUARANTINED = []


def _quarantine(budget, stream, owners, release):
    """Hand `owners` to whatever durable owner the budget offers.

    `getattr` rather than a direct call: this runs while a setup error is on
    its way out, and a budget stand-in without the method would raise an
    AttributeError that REPLACES that error -- the one the user needs -- and
    skip the remaining streams.
    """
    keep = getattr(budget, 'quarantine_state', None)
    if keep is None:
        _UNQUARANTINED.append((stream, tuple(owners)))
        return
    try:
        keep(stream, owners, release=release)
    except BaseException:
        _UNQUARANTINED.append((stream, tuple(owners)))


def _join(stream):
    """Wait for everything queued on `stream`, so its memory may be released.

    Lifecycle hooks enqueue GPU work (a state clear in begin_step, a reduction
    in end_step) and ``emit`` is optional, so nothing else establishes that
    this instance's last work has finished. Without this join, ``close()``
    could drop the arrays and the reservation could go back to the budget
    while that work was still running: correctness would rest on the default
    CuPy pool freeing through ``cudaFree``, which happens to synchronize the
    device. That is incidental, and it disappears under an async pool.

    Duck-typed like ``emit``'s handling of host stand-ins: a real CuPy stream
    always has ``synchronize``, while tests pass None or a context-manager
    stand-in that has nothing to wait for.
    """
    if stream is None:
        return
    synchronize = getattr(stream, 'synchronize', None)
    if callable(synchronize):
        synchronize()


class TaskWorkers:
    """The per-stream instances of one stateful task, for one run instance."""

    def __init__(self, task, instances, contexts, streams, budget, reserved, scopes,
                 reducer=None):
        self._reducer = reducer
        self._instances = instances
        self._contexts = contexts
        self._streams = streams
        self._budget = budget
        self._reserved = reserved
        # The manager's ordered scope list, shared by reference; scopes[k]
        # has index k. It grows by one StepScope per step and is deliberately
        # not compacted: the index IS the step's identity here and in every
        # record the reducer has already delivered, so renumbering would
        # rewrite history to save a few dozen bytes per step. The reducer's
        # own per-scope bookkeeping, which holds sets and array layouts, is
        # retired in _finish_scope as each scope completes.
        # Per slot, the scope whose begin_step is open.
        self._scopes = scopes
        self._current = [None] * len(instances)
        # Per slot, the first scope index whose hook pair has NOT been placed.
        # Without it, servicing an idle slot twice would re-run begin_step and
        # end_step for scopes it had already closed.
        self._filled = [0] * len(instances)
        # Scope 0 is the interval before the first BeginStep. Its hook pair
        # is placed only if some stream processed events in it: submission
        # order is non-decreasing, so once a scope >= 1 is submitted no
        # scope-0 subbatch can follow and the decision is final.
        self._scope0_seen = False
        # Highest scope any submission carried, rows or not: the cut point
        # for truncation. A subbatch with no task-selected rows places no
        # hooks, but it still proves every earlier scope was fully submitted.
        self._reached = None
        # Eligible CONTROL progress, tracked apart from _reached because the
        # two carry different evidence. _reached follows event submissions, so
        # it says nothing about a step whose events are all in and whose
        # EndStep has since been delivered -- the state an explicit early
        # close finds after a transition-only packet. Highest scope index
        # whose EndStep went out, and the highest whose BeginStep did.
        self._ended = None
        self._entered = None
        # Set when max_events ended the run, and then the two frontiers above
        # are ignored: completion comes from the event frontier alone. NOT a
        # gate at the moment a control is recorded -- a control's release time
        # depends on when earlier GPU submissions retire, so gating on it made
        # `complete` a function of device timing. With the cap landing on step
        # A's last event, A reported complete when its submission had already
        # retired and truncated when it was still in flight, for the same data
        # and the same cap. One decision, taken once, at finalization.
        self._cut = False
        self.failed = False
        self._finished = False

    @classmethod
    def build(cls, task, *, streams, budget, run_instance, input_preparers, margin,
              scopes=()):
        """Reserve, construct and begin_run every instance, or none of them.

        ``margin`` is the admission headroom the pipeline keeps for itself
        (the manager's 10% rule); the reservation must leave more than that,
        or the first subbatch could never be admitted.
        """
        n = len(streams)
        need = task.state_bytes_per_stream * n
        available = budget.available()
        if need and available - need - margin <= 0:
            raise RuntimeError(
                f'GpuTask.state_bytes_per_stream={task.state_bytes_per_stream} x '
                f'{n} streams = {need} bytes does not fit: {available} bytes are '
                f'available after fixed storage, and {margin} must stay free for '
                f'event admission (limit {budget.limit()})')
        if need:
            budget.reserve(need)
        specs = {name: InputSpec(tuple(p.det_shape), p._dtype)
                 for name, p in (input_preparers or {}).items()
                 if hasattr(p, 'det_shape')}
        reducer = None
        if task.aggregate_sink is not None:
            from .gpu_aggregate import AggregateReducer
            reducer = AggregateReducer(task.aggregate_outputs, n, task.aggregate_sink,
                                       task.aggregate_host_bytes)
        instances, contexts = [], []
        try:
            for index, stream in enumerate(streams):
                instance = task.factory()
                if not isinstance(instance, GpuTaskWorker):
                    raise TypeError('GpuTask.factory must return a GpuTaskWorker, '
                                    f'got {type(instance).__name__}')
                instances.append(instance)
                ctx = WorkerContext(run_instance, index,
                                    StateAllocator(task.state_bytes_per_stream), specs,
                                    reducer)
                contexts.append(ctx)
                with _entered(stream):
                    ctx._hook = 'begin_run'
                    try:
                        instance.begin_run(ctx, stream)
                    finally:
                        ctx._hook = None
        except BaseException:
            # Close only what was constructed, in order, then give the
            # reservation back; no event was admitted, so nothing else is owed.
            # A close() that itself raises must not stop the others or hide
            # the setup error, which is the one the user needs to see.
            # close() runs on the instance's own stream, like every other hook.
            # begin_run may already have queued work (a state clear) on an
            # instance's stream, including on instances built before the one
            # that failed. Join each stream before dropping its arrays, for
            # the same reason finish_run does. A join that fails means that
            # instance's state may still be in use: keep it and keep its
            # charge, and let the setup error -- the one the user needs --
            # still be the exception that propagates.
            #
            # Keeping the charge is not keeping the allocation. Unlike
            # finish_run, which has a live TaskWorkers to hold the instances,
            # this path never constructs one: `instances` and `contexts` are
            # locals, so the only thing keeping an unjoinable instance's
            # arrays alive was this frame, reachable through the setup error's
            # traceback. A caller that catches that error and drops the
            # traceback let CuPy free device memory queued work may still be
            # reading, while the budget went on charging for it. Transfer
            # those owners to the budget, which outlives us and already waits
            # on the stream before dropping them.
            share = task.state_bytes_per_stream
            quarantined = []
            for instance, ctx, stream in zip(instances, contexts, streams):
                joined = True
                try:
                    _join(stream)
                except BaseException:
                    joined = False
                if joined:
                    try:
                        with _entered(stream):
                            instance.close()
                    except BaseException:
                        pass
                    try:
                        _join(stream)
                    except BaseException:
                        joined = False
                if joined:
                    ctx.state.release()
                else:
                    # Collected rather than quarantined here: the handover
                    # must not raise before every stream has been attempted.
                    quarantined.append((instance, ctx, stream))
            # Per stream, not all-or-nothing. Only an unjoined stream's share
            # is still owed; the shares of the streams that joined -- and of
            # any stream whose instance was never built, which `zip` above
            # never reached -- are free now, and holding the whole run's
            # reservation because one stream would not join charged the budget
            # for memory that had already gone back to the pool.
            if need:
                budget.release(need - share * len(quarantined))
            # Not gated on `need`: a task that reserved nothing can still have
            # queued a clear in begin_run, and can hold device memory of its
            # own that ctx.state never saw.
            for instance, ctx, stream in quarantined:
                _quarantine(budget, stream, (instance, ctx), share)
            raise
        return cls(task, instances, contexts, list(streams), budget, need, scopes, reducer)

    @property
    def n(self):
        return len(self._instances)

    def instance(self, slot):
        return self._instances[slot]

    def context(self, slot):
        return self._contexts[slot]

    def mark_failed(self):
        self.failed = True

    def _step(self, slot, hook, scope, stream, truncated=False):
        ctx = self._contexts[slot]
        ctx.step_scope, ctx._hook = scope, hook
        try:
            getattr(self._instances[slot], hook)(ctx, stream)
        finally:
            ctx._hook = None
        # Completion comes from the framework, not from whether the hook
        # emitted: a stream that finished a step contributes to that step's
        # completion even if it had nothing to say. `truncated` marks a step
        # the run ended inside (max_events, early close), so its merged
        # record is not reported complete.
        if hook == 'end_step' and self._reducer is not None:
            self._reducer.scope_done(slot, ctx.run_instance, scope.begin_ts,
                                     truncated=truncated)
        if hook == 'end_step' and ctx._device_scope_done is not None:
            # A backend that merges declared outputs itself (Legate) needs the
            # same completion facts the host reducer gets.
            ctx._device_scope_done(scope.begin_ts, truncated)

    def _close_scope(self, slot, stream, stop, truncated_from=None):
        """End this stream's open scope, then begin/end every scope below
        `stop` it never saw: steps this stream received no subbatch for still
        complete, with zero-count state, so a reducer can record every
        stream's completion. Scope 0 is skipped unless some stream processed
        events in it. Scopes at or after `truncated_from` are reported
        truncated. Must run inside `with stream:`."""
        def truncated(scope):
            return truncated_from is not None and scope.index >= truncated_from
        current = self._current[slot]
        start = self._filled[slot]
        if current is not None:
            self._step(slot, 'end_step', current, stream, truncated=truncated(current))
            start = max(start, current.index + 1)
            self._current[slot] = None
        for scope in self._scopes[start:stop]:
            if scope.index == 0 and not self._scope0_seen:
                continue
            self._step(slot, 'begin_step', scope, stream)
            self._step(slot, 'end_step', scope, stream, truncated=truncated(scope))
        self._filled[slot] = max(self._filled[slot], stop)

    def note_submitted(self, scope):
        """Record ELIGIBLE progress into `scope`: a subbatch of it was
        submitted carrying events that are being delivered.

        Called whether or not the subbatch selected any task rows -- a task
        filter that matches nothing still proves every earlier scope was
        fully submitted -- but NOT for a subbatch whose events all fall past
        the delivery cutoff. The manager reads ahead: once ``max_events`` is
        reached it still submits the remaining subbatches of the packet, with
        no events selected. Letting those advance the frontier reported a
        fully delivered step as truncated and gave the next step hooks and
        output for events the user never saw.

        Submission order is non-decreasing, so the last scope noted is the
        highest eligible one.
        """
        if self._reached is None or scope.index > self._reached.index:
            self._reached = scope

    def note_cutoff(self):
        """``max_events`` ended the run: controls are no longer progress.

        Her original R1 rule, kept whole: past the cap, a control is read-ahead
        and the step it would close is truncated. The follow-up's "a transition
        that reached the user is progress" governs an explicit early close,
        where there is no cap and this is never called.
        """
        self._cut = True

    def note_step_ended(self, index):
        """Record that `index`'s EndStep was DELIVERED, so the step is over.

        Sound because a transition is released only after every event
        positioned before it (_reposition_transitions, _release_transitions):
        EndStep k out means every event of scope k was out first, so k is
        complete no matter where the event frontier sits. Without this an
        explicit close right after a transition-only packet reported a fully
        delivered step as truncated.
        """
        if self._ended is None or index > self._ended:
            self._ended = index

    def note_step_entered(self, index):
        """Record that `index`'s BeginStep was DELIVERED: the step was opened.

        An entered step is eligible even with no events of its own -- the user
        saw its BeginStep -- so it must receive its hook pair and be reported
        incomplete, rather than be dropped as read-ahead.
        """
        if self._entered is None or index > self._entered:
            self._entered = index

    def enter_scope(self, slot, scope, stream):
        """Place this stream's step hooks for a submission in `scope`.

        Called by EventPool.submit with `stream` about to run the subbatch.
        Scopes are non-decreasing per stream, so a change means the previous
        scope is finished on this stream: end_step for it, begin/end pairs for
        the scopes in between, begin_step for the new one. Everything is
        enqueued on the stream ahead of process, so "this instance's
        contributions are complete" holds by stream order -- no drain.
        """
        self.note_submitted(scope)
        if scope.index == 0:
            self._scope0_seen = True
        current = self._current[slot]
        if current is not None and scope.index <= current.index:
            if scope.index < current.index:
                raise RuntimeError(
                    f'stream {slot} received scope {scope.index} after scope '
                    f'{current.index}; submission order must not decrease')
            return
        with _entered(stream):
            self._close_scope(slot, stream, scope.index)
            self._step(slot, 'begin_step', scope, stream)
        self._current[slot] = scope

    def service_idle(self, exclude=None):
        """Let streams that received no rows report the steps they have passed.

        A stream only places its step hooks when a submission selects rows for
        it, so a worker fed nothing but zero-row subbatches reported no step
        completion at all until a later nonempty submission or finalization.
        Until then the reducer cannot finish those scopes -- it waits for every
        stream -- so its per-scope bookkeeping kept growing and the other
        streams' contributions sat undelivered. A 100-step run with one starved
        worker retained 99 completion entries and 97 spilled layouts.

        Submission order is non-decreasing, so every scope strictly below the
        eligible frontier is finished for every stream: no later subbatch can
        carry one. Closing them here is therefore not a guess, and it enqueues
        the hooks on the idle stream rather than draining anything -- no GPU
        barrier at a step boundary, which is what StepScope exists to avoid.

        Bounded by the frontier, so read-ahead scopes past the delivery cutoff
        are untouched, and genuinely empty eligible steps still get their
        hooks. The scope being submitted now is left open.
        """
        frontier = self._reached
        if frontier is None or self._finished:
            return
        stop = frontier.index          # strictly below: the frontier may grow
        if stop <= 0:
            return
        for slot, stream in enumerate(self._streams):
            if slot == exclude or self._instances[slot] is None:
                continue
            current = self._current[slot]
            if current is not None and current.index >= stop:
                continue
            if current is None and self._filled[slot] >= stop:
                continue
            with _entered(stream):
                self._close_scope(slot, stream, stop)

    def finish_run(self, status):
        """end_run (unless failed) then close, per instance on its stream; once.

        Called by the manager after the execution pool has been flushed, so
        every admitted contribution has retired. ``status`` is "complete" only
        when EndRun was seen; a failed run skips end_run -- a partially
        updated sum must not be exported as a result -- and only closes.

        On an incomplete run, the step the run ended inside, and any later
        step, is exported as truncated. Submission order is global and
        non-decreasing, so every scope below the highest one any stream
        reached was fully submitted; only that scope and later ones can be
        short.

        Every instance is finished and closed, and its state released, even
        when another instance's hook raises; the first such error is raised
        after all of them, so one failing worker cannot leave the others
        open or the reservation held.
        """
        if self._finished:
            return
        self._finished = True

        # Catch-up stops at the ELIGIBLE frontier, not at every decoded scope.
        # On an incomplete run the manager has usually read ahead past the
        # delivery cutoff, so `self._scopes` holds scopes whose events were
        # never delivered; running hooks through them exported results for
        # events the user never saw. A complete run delivered everything, so
        # every decoded scope is eligible there -- including a trailing empty
        # step no submission ever carried, which must still get its hooks.
        truncated_from = None
        stop = len(self._scopes)
        if status != 'complete':
            # Two kinds of eligible progress, combined with max because each
            # only ever proves more was delivered: events submitted into a
            # scope, and step controls delivered to the consumer.
            #
            # A run cut by max_events takes its answer from the event frontier
            # alone. Nothing past the cap is progress, and everything eligible
            # before it is already covered by that frontier -- so the controls
            # are not consulted at all rather than filtered one by one, which
            # is what keeps this independent of when submissions retired.
            reached = self._reached
            entered = None if self._cut else self._entered
            ended = None if self._cut else self._ended
            # Hooks cover every eligible scope. A step whose BeginStep went
            # out was entered even if no event of it ever did, so it gets its
            # pair; read-ahead scopes past the cutoff reach neither frontier
            # and stay out.
            frontier = [index for index in
                        (reached.index if reached is not None else None,
                         entered) if index is not None]
            stop = max(frontier) + 1 if frontier else 0
            # Complete below the event frontier -- submission order is
            # non-decreasing, so those scopes were fully submitted -- and
            # complete through the last EndStep delivered. Genuinely empty
            # eligible steps in between are still covered by the slice.
            truncated_from = reached.index if reached is not None else 0
            if ended is not None:
                truncated_from = max(truncated_from, ended + 1)

        first_error = None
        # Science hooks and exports stop at the first finalization error:
        # otherwise a later worker could end a step whose completion then
        # delivered a merged record to the sink AFTER another worker's
        # end_run had already failed. Cleanup below continues for every
        # instance regardless -- that is what keeps the reservation honest.
        skip_science = (status == 'failed')
        released = 0
        for slot, (instance, ctx, stream) in enumerate(
                zip(self._instances, self._contexts, self._streams)):
            ctx.run_status = status
            error = None
            with _entered(stream):
                try:
                    if not skip_science:
                        # End of stream: close this stream's open scope,
                        # complete every later eligible scope the run opened
                        # that this stream never saw, then end the run.
                        self._close_scope(slot, stream, stop, truncated_from)
                        ctx.step_scope, ctx._hook = None, 'end_run'
                        try:
                            instance.end_run(ctx, stream)
                        finally:
                            ctx._hook = None
                        if self._reducer is not None:
                            # From the status, not from truncated_from: a run
                            # that did not reach EndRun is truncated even when
                            # every step it entered ended cleanly, which is
                            # now reachable -- a delivered EndStep can push
                            # truncated_from past the last scope.
                            self._reducer.run_done(
                                slot, truncated=status != 'complete')
                except BaseException as exc:
                    error = exc
                # Cleanup runs whatever happened above, and is kept out of a
                # `finally` on purpose: an exception raised while unwinding
                # one REPLACES the exception being unwound, so a join that
                # failed after a hook had already failed used to hide the
                # hook's error -- the one the user needs.
                #
                # Join before close() and before the state goes back: the
                # hooks queued work on this stream and emit is optional, so
                # nothing else proves it has finished. A join that fails
                # leaves this instance and its charge alone, quarantined
                # rather than released, and close() is not called either --
                # its arrays may still be in use.
                try:
                    _join(stream)
                    close_error = None
                    try:
                        instance.close()
                    except BaseException as exc:
                        # A user close() that raises is an error to report,
                        # not evidence that GPU work is still pending: the
                        # join below is what decides whether the state is safe
                        # to drop. Holding the whole run's reservation for the
                        # rest of the process because of a bug in close() is
                        # too high a price.
                        close_error = exc
                    _join(stream)          # close() may queue work too
                    ctx.state.release()
                    released += 1
                    if close_error is not None:
                        raise close_error
                except BaseException as exc:
                    if error is None:
                        error = exc
            if error is not None:
                if first_error is None:
                    first_error = error
                # Nothing after the first error may reach user science code,
                # and later instances' close() must see the run as failed: one
                # that branches on run_status -- writing a summary, say -- is
                # misled by being told the run completed.
                skip_science = True
                status = 'failed'
                self.failed = True

        if released == len(self._instances):
            # Drop the instances with the reservation: an instance whose
            # close() kept its arrays would otherwise hold device memory the
            # budget now counts as free, for as long as the manager lives.
            self._instances = [None] * len(self._instances)
            if self._reserved:
                self._budget.release(self._reserved)
                self._reserved = 0
        # else: at least one instance's work could not be joined. Its state is
        # still live on the device, so the instances stay referenced and the
        # reservation stays charged -- the budget must keep accounting for
        # memory that pending work may still touch.

        if first_error is not None:
            raise first_error
