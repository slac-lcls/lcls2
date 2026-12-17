"""
legate_tasks.py — Legate GPU task that runs a user GpuTask on one tile of batches.

Role
----
LegateDataSource (legate_ds.py) is the coordinator: it reads SMD, builds
GPUBAT1 descriptor batches, and groups them into *waves*.  Each wave is one
Legate index launch of ``bd_gputask`` over ``(n_tasks, 1)`` points; each point
(a "tile") owns ``btpt`` consecutive batches.

For each batch in its tile, the GPU variant here does exactly what a BD rank's
``GpuEventManager`` does for one execution subbatch, by calling the same unit:

    KvikioGpuReader.issue_batch / wait_batch       raw bigdata -> device
    EventPool.submit(..., task=user GpuTask)       device XTC parse,
                                                   dense input preparation,
                                                   user callback, publish
    publications_by_ts                             device arrays per event

and then copies each published row into the tile's slice of the per-name
Legate output store.  The user's ``GpuTask`` and the dense inputs it sees are
therefore produced by the branch's own code, not re-implemented here.

Why EventPool.submit and not GpuEventManager
--------------------------------------------
GpuEventManager is a pipelined generator: a batch's events come out on a later
call, it delivers results to HOST, and it owns run/transition state that the
control-replicated coordinator already owns.  A Legate task must finish its
tile before returning (that is how Legion tracks the dependency), and the
outputs should stay on the device so they can land in a Legate store.
EventPool.submit is the narrowest real unit that parses, selects, prepares,
dispatches and validates publications — synchronously, with device results.

Per-GPU state
-------------
Reader, parser, preparers, constants and EventPool are long-lived and CUDA
bound, so they are built lazily on the first task that runs on a device and
cached per device (``_executors``).  Legion runs a GPU processor's tasks on one
thread, so a per-device executor is never entered concurrently.

The coordinator installs the run context with ``set_run_context()`` before the
first launch.  Module state is used instead of task arguments for the same
reasons as before: Python objects cannot be task arguments, and a large
constants store would be co-partitioned across GPUs.

Output stores
-------------
The coordinator creates one Legate store per published name, shaped
``(padded_window, max_events_per_batch, *row_shape)`` with the row dtype, and
passes them as OutputArrays tiled ``(btpt, max_events, *row_shape)``.  Row
``(j, e)`` of a tile holds batch ``j``'s event at GPUBAT1 index ``e``.  The
coordinator pairs rows to events by (batch, batch_event_index), never by
position.  Shapes are fixed per run by ``probe_publications()``, which runs the
user task once on a real batch before the first wave.

Environment
-----------
  PS_LEGATE_GPU_VIEW_BYTES   GPUBAT1 slot size per batch row (default 131072)
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

_LEGATE_AVAILABLE = False
try:
    import legate.core as lg           # noqa: F401
    from legate.core.task import InputArray, OutputArray
    from legate.core._lib.utilities.typedefs import VariantCode
    _LEGATE_AVAILABLE = True
except ImportError:
    pass

if _LEGATE_AVAILABLE:
    # Import cupy in the coordinator at module import, before any GPU task can
    # run.  Importing cupy for the FIRST time inside a Legion GPU task body
    # corrupts the heap at teardown ("double free or corruption", exit 250);
    # bisected on the previous branch with an otherwise trivial task.
    try:
        import cupy as _cupy_preload  # noqa: F401
    except ImportError:
        _cupy_preload = None

# PS_LEGATE_TASK_TIMING=1: per-process breakdown of the task body, printed at
# executor close.  wall vs thread CPU time per phase separates "waiting for
# I/O or the GIL" (wall >> cpu) from "doing work" (cpu ~ wall).
_TASK_TIMING = os.environ.get("PS_LEGATE_TASK_TIMING", "0") == "1"

# PS_LEGATE_SYNC_DEFAULT_STREAM=1 restores EventPool.submit's per-batch wait on
# the CUDA default stream.  Off by default here: the Legate executor issues
# its own consumer work (the copy into the output store) on the slot's stream
# and retires the slot only after that stream is synchronized, so nothing of
# the slot's previous use is left on the default stream for submit to wait
# for.  The serial/MPI path keeps the default (on).
_SYNC_DEFAULT_STREAM = os.environ.get("PS_LEGATE_SYNC_DEFAULT_STREAM", "0") == "1"

# PS_LEGATE_PIPELINE=0 restores one-batch-at-a-time execution inside a task.
# Default: n_gpu_streams batches in flight per device (see _run_pipelined).
_PIPELINE = os.environ.get("PS_LEGATE_PIPELINE", "1") != "0"


class _PhaseTimer:
    def __init__(self):
        self.wall, self.cpu, self.n = {}, {}, {}

    def add(self, name, wall, cpu):
        self.wall[name] = self.wall.get(name, 0.0) + wall
        self.cpu[name] = self.cpu.get(name, 0.0) + cpu
        self.n[name] = self.n.get(name, 0) + 1

    def report(self, tag):
        if not self.n:
            return
        parts = [f"{k}={self.wall[k] * 1e3 / self.n[k]:.1f}ms(cpu {self.cpu[k] / max(self.wall[k], 1e-9) * 100:.0f}%)"
                 for k in self.n]
        print(f"[legate-task-timing] {tag} batches={self.n.get('submit', 0)} per-batch: "
              + "  ".join(parts), file=sys.stderr, flush=True)


_TASK_TOTAL = []        # (wall, cpu) per task body, this process

# PS_LEGATE_GPU_TIMELINE=<dir>: per-batch timeline of what Legion cannot see
# -- host phases (perf_counter) and the batch's GPU work on its stream (CUDA
# events) -- written as JSON per process at executor close, one record per
# batch: {batch, rank, device, phases: {name: seconds}, gpu_ms}.
_TIMELINE_DIR = os.environ.get("PS_LEGATE_GPU_TIMELINE") or None


# PS_LEGATE_PROF_RANGES=1: also mark every task-body phase as a Legion
# profiler range (legate.core.ProfileRange), so `legate --profile` shows
# read_wait / submit / drain_wait ... inside each _bd_gputask bar.
_PROF_RANGES = os.environ.get("PS_LEGATE_PROF_RANGES", "0") == "1"
_ProfileRange = None
if _PROF_RANGES:
    try:
        from legate.core import ProfileRange as _ProfileRange
    except ImportError:
        _ProfileRange = None


class _phase:
    __slots__ = ("t", "name", "w", "c", "r")

    def __init__(self, t, name):
        self.t, self.name, self.r = t, name, None

    def __enter__(self):
        if _ProfileRange is not None:
            self.r = _ProfileRange(self.name)
            self.r.__enter__()
        if self.t is not None:
            self.w, self.c = time.perf_counter(), time.thread_time()

    def __exit__(self, *exc):
        if self.t is not None:
            self.t.add(self.name, time.perf_counter() - self.w, time.thread_time() - self.c)
        if self.r is not None:
            self.r.__exit__(None, None, None)
            self.r = None


PS_LEGATE_GPU_VIEW_BYTES = int(
    os.environ.get("PS_LEGATE_GPU_VIEW_BYTES", str(128 * 1024))
)


def gpubat1_view_bytes(n_events: int, n_desc: int) -> int:
    """Exact GPUBAT1 size for a batch (header + event table + descriptor table)."""
    from psana.gpu.gpu_batch import GPU_HEADER_NBYTES, GPU_EVENT_NBYTES, GPU_DESC_NBYTES
    return GPU_HEADER_NBYTES + n_events * GPU_EVENT_NBYTES + n_desc * GPU_DESC_NBYTES


# ---------------------------------------------------------------------------
# File identity per batch
# ---------------------------------------------------------------------------

class BatchFiles:
    """The bigdata file identity a batch's descriptors refer to.

    KvikioGpuReader.issue_batch resolves each descriptor's file through
    ``bd_dm.xtc_files[stream]`` and ``bd_dm.get_chunk_id(stream)``.  On the
    serial/MPI path the reader runs right after the CPU EventManager, so the
    DgramManager's current chunk is the batch's chunk.  Here the task runs
    LATER than the coordinator parsed the batch — after possibly several more
    batches have advanced a chunk boundary — so the coordinator snapshots the
    identity per batch and the task reads through this view instead.
    """

    __slots__ = ('xtc_files', 'chunk_ids', 'fds')

    def __init__(self, xtc_files, chunk_ids):
        self.xtc_files = tuple(str(f) for f in xtc_files)
        self.chunk_ids = tuple(chunk_ids) if chunk_ids else ()
        # GpuBatchView.iter_read_descs only bounds-checks stream ids against
        # len(bd_dm.fds); the reader opens files by path, never by fd.
        self.fds = self.xtc_files

    @classmethod
    def snapshot(cls, dm):
        return cls(dm.xtc_files, list(dm.chunk_ids))

    def get_chunk_id(self, stream_id):
        if not self.chunk_ids:
            return None
        return self.chunk_ids[stream_id]

    def key(self):
        return (self.xtc_files, self.chunk_ids)


# ---------------------------------------------------------------------------
# Run context (installed by the coordinator, read by every task)
# ---------------------------------------------------------------------------

class RunContext:
    """Everything a task needs that is fixed for a run.

    Built on the coordinator from objects GpuEventManager would use; holds no
    CUDA state, so it is safe to share across GPU processor threads.
    """

    def __init__(self, *, configs, dsparms, runnum, run_instance,
                 gpu_det_names, streams_by_detector, segments_table,
                 output_schema=None):
        self.configs = configs
        self.dsparms = dsparms
        self.runnum = runnum
        self.run_instance = run_instance
        self.gpu_det_names = tuple(gpu_det_names)
        self.streams_by_detector = dict(streams_by_detector)
        self.segments_table = dict(segments_table)
        # wave id -> WaveInfo.  Keyed, not overwritten: a rank dispatches wave
        # N+1 as soon as ITS tiles of wave N are collected, while another
        # rank's tile of wave N may still be running in this process.  An
        # entry is dropped only once every point task of its wave is known to
        # have finished (release_waves_through), never by age.
        self.waves = {}
        self._waves_lock = threading.Lock()
        # point index -> highest wave id that point has STARTED in this
        # process (set by the task body before it reads its WaveInfo)
        self.started = {}
        # point index -> CUDA device it ran on.  Several invariants assume one
        # point per GPU: the per-GPU wave ordering of a stateful worker, the
        # single DeviceAggregates per device, and owned_rows' round-robin
        # tile ownership.  The launch shape makes it true by construction
        # (n_tasks is derived from the GPU count), so this only has to catch a
        # placement that breaks it -- see note_wave_started.
        self.point_device = {}
        # {name: (row_shape, dtype)}; None until probe_publications() ran
        self.output_schema = output_schema
        # bumped by the coordinator to make executors refresh constants
        self.constants_generation = 0
        # begin_ts of every StepScope the coordinator has opened, by index
        # (index 0 = before the first BeginStep, begin_ts 0)
        self.scope_begin_ts = [0]
        # set when max_events cut the run (TaskWorkers.note_cutoff)
        self.cut = False
        # highest scope index whose BeginStep / EndStep reached the user
        self.entered = None
        self.ended = None
        # how many points of the fixed launch run in this process (0 =
        # unknown); release_started_waves waits until all have reported
        self.points_here = 0
        # Aggregate-declared outputs merged on the GPUs: {name: Aggregate}.
        # Empty unless the task declares some (and is stateful).
        self.agg_layouts = {}
        self.agg_names = ()           # sorted names; bd_aggregate's tag indexes it


class WaveInfo:
    """What a wave's tasks need per batch row.

    files   row -> BatchFiles (file identity at the time the batch was parsed)
    steps   row -> (StepScope index, begin_ts)
    select  row -> timestamps to submit: the batch's GPU events, minus any
            past the max_events cutoff (those are not delivered, and a
            stateful worker must not count them)
    bins    row -> {timestamp: bin} from GpuTask(binning=...), absent when no
            binning is declared.  Host data only, like the rest of WaveInfo:
            it needs no Legate store and no change to the task signature.
    """
    __slots__ = ("files", "steps", "select", "bins")

    def __init__(self, files, steps, select=None, bins=None):
        self.files = files
        self.steps = steps
        self.select = select or {}
        self.bins = bins or {}


def register_wave(ctx, wave_id, info):
    """Make a wave's per-row data visible to its point tasks.

    Kept until release_waves_through() is called for it.  There is no age
    limit: a rank can fall arbitrarily far behind another without its tasks
    losing their wave (the review's 16-wave window failed in that case).
    """
    with ctx._waves_lock:
        ctx.waves[wave_id] = info


def lookup_wave(ctx, wave_id):
    with ctx._waves_lock:
        return ctx.waves.get(wave_id), sorted(ctx.waves)


def check_point_device(ctx, point, dev):
    """Enforce one point per GPU.  Safe to call from any task body.

    Three things assume it: a stateful worker's per-GPU wave ordering (the
    token orders a POINT's waves, so two points sharing a GPU would interleave
    their steps), the one DeviceAggregates per device that the merge consumes,
    and owned_rows' round-robin tile ownership.  The launch shape makes it true
    -- n_tasks comes from the GPU count -- so a violation means Legate placed
    points differently than assumed, and every one of those fails silently.

    The merge launches check it too, not just bd_gputask: they take
    _pending_aggregates by DEVICE, so two merge points on one GPU would leave
    another GPU's accumulator unclaimed and quietly drop its contribution.
    """
    with ctx._waves_lock:
        seen = ctx.point_device.setdefault(point, dev)
        if seen != dev:
            raise RuntimeError(
                f"legate task: point {point} ran on device {dev} after "
                f"device {seen}; one point per GPU is assumed by the "
                f"per-GPU wave ordering, the per-device aggregate merge "
                f"and owned_rows")
        other = [p for p, d in ctx.point_device.items() if d == dev and p != point]
        if other:
            raise RuntimeError(
                f"legate task: points {sorted(other + [point])} all ran on "
                f"device {dev}; one point per GPU is assumed by the per-GPU "
                f"wave ordering, the per-device aggregate merge (which would "
                f"then drop a GPU's contribution) and owned_rows")


def note_wave_started(ctx, point, wave_id, dev=None):
    """Record that ``point`` has started ``wave_id`` here, on device ``dev``."""
    with ctx._waves_lock:
        if wave_id > ctx.started.get(point, -1):
            ctx.started[point] = wave_id
    if dev is not None:
        check_point_device(ctx, point, dev)


def release_started_waves(ctx):
    """Drop waves no task in this process can still read.

    Only point tasks running in THIS process read this process's registry;
    each reads its WaveInfo once, when it starts, and the token chain makes a
    point start wave w only after it finished wave w-1.  So once every point
    that runs here has started wave >= m, no task here will read a wave < m
    again.

    Which points run here is Legate's placement, so the rule is
    conservative: until ``ctx.points_here`` distinct points have reported a
    started wave, nothing is released.  The coordinator sets points_here
    from the fixed launch shape (n_tasks / n_ranks: equal GPUs per rank, one
    point per GPU); a point that never runs here simply holds every entry,
    which costs memory (a few KiB per wave), never correctness.
    """
    with ctx._waves_lock:
        here = ctx.points_here
        if not here or len(ctx.started) < here:
            return
        m = min(ctx.started.values())
        for w in [w for w in ctx.waves if w < m]:
            del ctx.waves[w]


def release_waves_through(ctx, wave_id):
    """Drop every wave with id <= wave_id.

    The caller guarantees all point tasks of those waves have finished: after
    a blocking execution fence (every task in this process is done), or once
    the waves are older than a wave whose tasks are ordered after them by a
    shared read-write store (the stateful token chain).  Task bodies take
    their WaveInfo at start, so dropping an entry never affects a task
    already running.
    """
    with ctx._waves_lock:
        for w in [w for w in ctx.waves if w <= wave_id]:
            del ctx.waves[w]


_run_ctx: RunContext | None = None
_run_ctx_lock = threading.Lock()


def set_run_context(ctx: RunContext) -> None:
    """Install the run context; drops executors from a previous run."""
    global _run_ctx
    with _run_ctx_lock:
        old = _run_ctx
        _run_ctx = ctx
    if old is not None and old is not ctx:
        close_executors()


def get_run_context() -> RunContext:
    ctx = _run_ctx
    if ctx is None:
        raise RuntimeError("legate_tasks: no run context; LegateRun must call "
                           "set_run_context() before dispatching tasks")
    return ctx


# ---------------------------------------------------------------------------
# Per-device executor
# ---------------------------------------------------------------------------

def _gpu_budget(dsparms):
    """Device budget for this executor.

    _GpuBudget.auto() would claim the whole card, ignoring the framebuffer
    Legion has already reserved for its own pool (--fbmem).  An explicit
    DataSource(gpu_memory_budget_gb=...) is used as given and is the
    recommended setting under Legate: it does not depend on what else
    happens to be allocated on the device when the executor is built.
    Otherwise take what is free now (Legion's reservation already
    subtracted) times PS_LEGATE_GPU_BUDGET_FRACTION (0.85).
    """
    from psana.gpu.gpu_budget import _GpuBudget
    gb = float(getattr(dsparms, "gpu_memory_budget_gb", 0) or 0)
    if gb > 0:
        return _GpuBudget(limit_bytes=int(gb * 1024**3))
    import cupy as cp
    free, _total = cp.cuda.Device().mem_info
    frac = float(os.environ.get("PS_LEGATE_GPU_BUDGET_FRACTION", "0.85"))
    return _GpuBudget(limit_bytes=int(free * frac))


class DeviceAggregates:
    """Per-GPU device accumulators for Aggregate-declared outputs.

    ``emit`` is installed as each worker context's ``_device_emit``.  A
    ``ctx.emit(name, key, **fields)`` of a declared output -- run-level (from
    end_run) or step-level (from end_step) -- is ADDED on the GPU, on the
    worker's current stream, into the accumulator of its scope:
    ``acc[(name, begin_ts)][field][key]``, begin_ts None for run level.  No
    D2H, no host reducer.  Outputs that were not declared return False and
    take the normal host path.

    Scopes are created on first emit, so a step this GPU saw nothing of
    costs nothing.  bd_aggregate later deposits every scope into run-level
    Legate stores with ADD privilege, merging every GPU of every rank.
    ``touched[(name, begin_ts)]`` records which keys any stream emitted, so
    delivery skips keys nobody contributed.
    """

    def __init__(self, layouts):
        self.layouts = dict(layouts)                 # name -> Aggregate
        self.acc = {}                                # (name, begin_ts) -> {field: array}
        self.touched = {}                            # (name, begin_ts) -> set(keys)
        self.status = None
        # begin_ts -> truncated, OR-ed over this GPU's streams, from the same
        # end_step calls that drive the host reducer's scope_done
        self.step_truncated = {}

    def scope_done(self, begin_ts, truncated):
        self.step_truncated[begin_ts] = self.step_truncated.get(begin_ts, False) or bool(truncated)

    def _scope(self, name, begin_ts):
        key = (name, begin_ts)
        acc = self.acc.get(key)
        if acc is None:
            import cupy as cp
            agg = self.layouts[name]
            acc = {f: cp.zeros((agg.keys,) + shape, dtype=dt)
                   for f, (shape, dt) in agg.layout().items()}
            self.acc[key] = acc
            self.touched[key] = set()
        return acc

    def scopes(self, name):
        """begin_ts values this GPU emitted for ``name`` (None = run level)."""
        return [b for (n, b) in self.acc if n == name]

    def emit(self, name, key, fields, stream_index, begin_ts=None):
        agg = self.layouts.get(name)
        if agg is None:
            return False
        import cupy as cp
        k = int(key)
        if not 0 <= k < agg.keys:
            raise ValueError(f"ctx.emit({name!r}, key={key!r}): key outside the declared "
                             f"Aggregate(keys={agg.keys})")
        layout = agg.layout()
        if set(fields) != set(layout):
            raise ValueError(f"ctx.emit({name!r}): fields {sorted(fields)} differ from the "
                             f"declared {sorted(layout)}")
        acc = self._scope(name, begin_ts)
        if os.environ.get("PS_LEGATE_AGG_DEBUG"):
            print(f"[agg-debug] emit name={name} key={k} scope={begin_ts!r} type={type(begin_ts).__name__} "
                  f"stream={stream_index} vals={ {f: cp.asnumpy(cp.asarray(v)).reshape(-1)[:2].tolist() for f, v in fields.items()} }",
                  file=sys.stderr, flush=True)
        for f, arr in fields.items():
            shape, dt = layout[f]
            src = cp.asarray(arr)
            if tuple(src.shape) != shape:
                raise ValueError(f"ctx.emit({name!r}).{f}: shape {tuple(src.shape)} != "
                                 f"declared {shape}")
            # current stream = the worker's stream (hooks run inside it)
            acc[f][k] += src.astype(dt, copy=False)
        # ctx.emit's contract: the worker may clear or reuse the arrays as
        # soon as emit returns (the host path waits for its D2H copy).  The
        # add above is queued on the worker's stream and reads the worker's
        # live state, so wait for it here too -- otherwise a later end_step
        # that zeroes or reuses the bank races the add (seen: a step merged
        # as 0).  One stream sync per emit, at a step boundary.
        cp.cuda.get_current_stream().synchronize()
        self.touched[(name, begin_ts)].add(k)
        return True

    def free(self):
        self.acc = {}
        self.touched = {}


class GpuTaskExecutor:
    """One device's reader / parser / preparers / constants / EventPool.

    Mirrors GpuEventManager._setup_gpu_pipeline for the non-bulk, stateless
    GpuTask case, minus the parts the coordinator owns (transitions, steps,
    admission splitting, host D2H).
    """

    def __init__(self, ctx: RunContext):
        import cupy as cp
        from psana.gpu.gpu_input import GpuDetectorBinding
        from psana.gpu.gpu_kvikio_read import KvikioGpuReader
        from psana.gpu.gpudgram import GpuStreamConfigTable, GpuXtcBatchPool
        from psana.gpu.gpu_stream import EventPool
        from psana.gpu.gpu_task import prepare_task_inputs, RequestedConstants

        self.device_id = cp.cuda.runtime.getDevice()
        self.ctx = ctx
        task = getattr(ctx.dsparms, "gpu_fn", None)
        if task is None:
            raise RuntimeError("LegateDataSource GPU path requires gpu_fn=GpuTask(...)")
        self.task = task
        self.budget = _gpu_budget(ctx.dsparms)
        # Execution depth = n_gpu_streams (default 2), as on a BD rank: that
        # many batches are in flight on this device, one per EventPool slot
        # and stream.  Batches round-robin over the slots, so for a stateful
        # task each stream's worker instance sees a disjoint, ordered share --
        # the BD-rank semantics.
        n_streams = max(1, int(getattr(ctx.dsparms, "n_gpu_streams", 2) or 1))

        self.xtc_configs = GpuStreamConfigTable.from_configs(ctx.configs)
        self.bindings = {}
        field_handles = []
        for det in ctx.gpu_det_names:
            stream_ids = ctx.streams_by_detector[det]
            stream_segments = dict(ctx.segments_table.get(det, {}))
            canonical = sorted({s for sid in stream_ids
                                for s in stream_segments.get(sid, ())})
            routed = {sid: tuple(stream_segments.get(sid, ())) for sid in stream_ids}
            by_name = self.xtc_configs.detector_field_handles(det, stream_segments=routed)
            for handles in by_name.values():
                field_handles.extend(handles.values())
            self.bindings[det] = GpuDetectorBinding(
                det, canonical_segment_ids=canonical,
                field_handles_by_segment={}, field_handles_by_name=by_name)

        self.n_streams = n_streams
        self.depth = n_streams
        self.pool = EventPool(n=n_streams, budget=self.budget)
        self.parser = GpuXtcBatchPool(
            self.xtc_configs, field_handles=tuple(dict.fromkeys(field_handles)),
            n_slots=n_streams, budget=self.budget)
        task.validate_detectors(list(ctx.gpu_det_names))
        self.preparers = prepare_task_inputs(
            task, self.xtc_configs, self.bindings, n_slots=n_streams, budget=self.budget)
        for preparer in self.preparers.values():
            preparer.configure_gather(self.parser.handle_indices)
        self.constants = RequestedConstants(task.calibconst, self.budget)
        self.constants.refresh(getattr(ctx.dsparms, "calibconst", {}))
        self._constants_generation = ctx.constants_generation
        # bulk_read=False: issue_batch is the per-dgram path EventPool.submit
        # parses with parse_window.  The bulk path needs GpuFileEpochs and
        # InputGroupPool, which assume the reader follows the CPU loop.
        # depth + 1 read slots: `depth` batches may still be parsing from
        # their raw buffers on the GPU while the next batch's reads land in
        # another (one read-ahead, as GpuEventManager keeps).  A slot is
        # reused only after the batch that read into it has been retired.
        self._n_read_slots = n_streams + 1
        self.reader = KvikioGpuReader(n_slots=self._n_read_slots, budget=self.budget,
                                      bulk_read=False)
        self._read_slot = 0
        self._ahead = None        # (gpu_view, PendingBatch) issued, not yet waited
        self.stream = None        # stream of the batch currently exposed
        self._batch_id = 0
        self.timer = _PhaseTimer() if _TASK_TIMING else None
        self.timeline = [] if _TIMELINE_DIR else None
        self._t0 = time.perf_counter()
        self._ev0 = None
        self._drain = None
        # Stateful: the scope list is this device's own, grown from the
        # scopes batches carry (scopes[k].index == k, as TaskWorkers needs).
        self.scopes = []
        self.workers = None
        self.finished = False
        self.agg = None
        # Set by probe_publications on its throw-away executor, so its one-batch
        # read stats are tagged role=probe and not mistaken for the run's.
        self._probe = False
        if task.stateful:
            from psana.gpu.gpu_plan import StepScope
            from psana.gpu.gpu_task_worker import TaskWorkers
            self.scopes.append(StepScope(ctx.runnum, 0, 0))
            self.workers = TaskWorkers.build(
                task, streams=self.pool.streams, budget=self.budget,
                run_instance=ctx.run_instance, input_preparers=self.preparers,
                margin=self.budget.limit() // 10, scopes=self.scopes)
            # Declared (Aggregate) outputs: run-level emits are added into a
            # device accumulator per output on THIS GPU instead of being
            # copied to the host reducer; bd_aggregate merges the GPUs.
            self.agg = DeviceAggregates(ctx.agg_layouts) if ctx.agg_layouts else None
            if self.agg is not None:
                for wctx in self.workers._contexts:
                    wctx._device_emit = self.agg.emit
                    wctx._device_scope_done = self.agg.scope_done

    def scope_for(self, index, begin_ts):
        """The StepScope with this index, extending the list in order.

        Every batch carries its (index, begin_ts); indices arrive
        non-decreasing on a device, but a device may skip steps it got no
        batch for, so fill the gap from the coordinator's list.
        """
        from psana.gpu.gpu_plan import StepScope
        index = int(index)
        while len(self.scopes) <= index:
            k = len(self.scopes)
            ts = (self.ctx.scope_begin_ts[k] if k < len(self.ctx.scope_begin_ts)
                  else (begin_ts if k == index else 0))
            self.scopes.append(StepScope(self.ctx.runnum, k, int(ts)))
        return self.scopes[index]

    def refresh_constants_if_needed(self, generation):
        """Refresh if this task's wave was launched with a newer generation.

        ``generation`` arrives as a scalar argument of the launch, NOT read from
        the run context: launches are asynchronous, so the coordinator can be
        several waves ahead of the task that is running, and a task reading the
        live counter would pick up constants belonging to a later wave.
        """
        if generation != self._constants_generation:
            self.constants.refresh(getattr(self.ctx.dsparms, "calibconst", {}))
            self._constants_generation = generation

    def issue_ahead(self, gpu_view, files: BatchFiles):
        """Start the reads of the NEXT batch before the current one is processed.

        The read lands in the other reader slot, so it cannot overwrite the
        buffer the current batch is being parsed from.  run_batch() consumes
        it if called with the same gpu_view.
        """
        if self._ahead is not None:
            raise RuntimeError("legate executor: a read-ahead is already outstanding")
        self._read_slot = (self._read_slot + 1) % self._n_read_slots
        self._ahead = (gpu_view, self.reader.issue_batch(gpu_view, files, slot_id=self._read_slot))

    def _take_read(self, gpu_view, files):
        if self._ahead is not None and self._ahead[0] is gpu_view:
            pending, self._ahead = self._ahead[1], None
        else:
            if self._ahead is not None:
                raise RuntimeError("legate executor: read-ahead is for a different batch")
            self._read_slot = (self._read_slot + 1) % self._n_read_slots
            pending = self.reader.issue_batch(gpu_view, files, slot_id=self._read_slot)
        return self.reader.wait_batch(pending)

    def drain_ahead(self):
        """Wait out an unconsumed read-ahead (error / early exit)."""
        if self._ahead is not None:
            _gv, pending, self._ahead = self._ahead[0], self._ahead[1], None
            try:
                self.reader.wait_batch(pending)
            except BaseException:      # noqa: BLE001 - the original error wins
                pass

    def submit_batch(self, gpu_view, files: BatchFiles, envelopes, step=None,
                     next_read=None, bins=None):
        """Read, parse, prepare and run the user task for one batch, without
        waiting for its GPU work.  Returns the EventPool record.

        The caller keeps at most ``depth`` batches in flight: call
        retire_oldest() before submitting into a full pool, and drain() at the
        end.  ``next_read`` is issued as soon as this batch's reads land.
        """
        self._batch_id += 1
        index, begin_ts = step if step is not None else (0, 0)
        scope = self.scope_for(index, begin_ts) if self.workers is not None else None
        t = self.timer
        tl = self.timeline
        if tl is not None:
            import cupy as cp
            if self._ev0 is None:
                self._ev0 = cp.cuda.Event()
                self._ev0.record(cp.cuda.Stream.null)
                self._ev0.synchronize()
                self._t0 = time.perf_counter()
            h = dict(batch=self._batch_id, n=len(envelopes), t_read0=time.perf_counter() - self._t0)
        with _phase(t, "read_wait"):
            gpu_read = self._take_read(gpu_view, files)
        if tl is not None:
            h["t_read1"] = time.perf_counter() - self._t0
            h["read_bytes"] = int(getattr(gpu_read, "data_gpu", None).nbytes
                                  if getattr(gpu_read, "data_gpu", None) is not None else 0)
        with _phase(t, "issue_next"):
            if next_read is not None:
                self.issue_ahead(*next_read)
        if tl is not None:
            slot = self.pool.next_slot_id
            stream = self.pool.streams[slot]
            ev_a = cp.cuda.Event()
            ev_a.record(stream)
            h["t_submit0"] = time.perf_counter() - self._t0
            h["slot"] = int(slot)
        with _phase(t, "submit"):
            record = self.pool.submit(
                gpu_view, gpu_read, envelopes, self.preparers,
                xtc_parser=self.parser, batch_id=self._batch_id,
                task=self.task, detector_bindings=self.bindings,
                task_constants=self.constants, run=self.ctx.runnum,
                step_generation=int(index), step_scope=scope,
                run_instance=self.ctx.run_instance, task_workers=self.workers,
                sync_default_stream=_SYNC_DEFAULT_STREAM, bins=bins)
        if tl is not None:
            ev_b = cp.cuda.Event()
            ev_b.record(record.stream)
            h["t_submit1"] = time.perf_counter() - self._t0
            tl.append((h, ev_a, ev_b))
        return record

    def enqueue_copy(self, record, row, ts_to_index, out_tiles):
        """Copy a batch's publications into row ``row`` of the output tiles,
        on the batch's own stream (ordered after the kernels that produced
        them).  Completed by the stream sync in retire_oldest()/drain().

        The slot stream is not the Legate task stream, so what makes the copy
        visible to Legion is the drain before the body returns, backed by the
        end-of-task cuCtxSynchronize of ``elide_device_ctx_sync=False``.
        Returning without that drain would not be made safe by chaining the
        copy onto the body's current stream: that stream is not the task
        stream either.
        """
        with _phase(self.timer, "copy_enqueue"):
            with record.stream:
                for ts, outputs in record.publications_by_ts.items():
                    e = ts_to_index[int(ts)]
                    for name, prow in outputs.items():
                        dst = out_tiles.get(name)
                        if dst is None:
                            raise RuntimeError(
                                f"GpuTask published {name!r}, which the probe batch did "
                                f"not; LegateDataSource needs a fixed output set")
                        dst[row, e][...] = prow.array

    @property
    def pool_full(self):
        return self.pool.active_count >= self.depth

    def retire_oldest(self):
        """Wait for the oldest in-flight batch (its kernels and output copies)
        and release its slot."""
        with _phase(self.timer, "retire_wait"):
            if self.pool.begin_retire_next() is None:
                raise RuntimeError("legate executor: retire with no batch in the next slot")
            self.pool.finish_retire_next()

    def drain(self):
        """Wait for and release every in-flight batch, oldest first."""
        with _phase(self.timer, "drain_wait"):
            for _ in self.pool.flush():
                pass

    def run_batch(self, gpu_view, files: BatchFiles, envelopes, step=None,
                  next_read=None, bins=None):
        """Read, parse, prepare and run the user task for one batch.

        ``next_read`` is ``(gpu_view, files)`` of the batch that follows: its
        reads are issued as soon as THIS batch's reads have landed, before
        parse/prepare/process, so they overlap the GPU work (the BD rank's
        one-read-ahead).  ``step`` is ``(index, begin_ts)`` of the batch's
        StepScope.  Returns
        ``(record, publications_by_ts)``.  The caller must copy what it needs
        out of ``publications_by_ts`` and then call ``retire()``; the arrays
        are borrowed views valid only until then.
        """
        record = self.submit_batch(gpu_view, files, envelopes, step=step,
                                   next_read=next_read, bins=bins)
        self.stream = record.stream
        with _phase(self.timer, "sync"):
            self._drain = self.pool.flush()
            got = next(self._drain, None)
        # One batch in flight, retired before the next submit.  The pool's
        # retire cursor (begin_retire_next) targets the OLDEST slot, which is
        # only the one just submitted when n == 1; flush() drains whatever is
        # occupied, in order, for any n.  Its yield is the registration window
        # the caller copies publications in; retire() resumes it.
        if got is not record:
            raise RuntimeError("legate executor: EventPool drained an unexpected slot")
        return record, record.publications_by_ts

    def finish(self, status):
        """Finalize stateful workers once: end_step/end_run hooks, emits, sink.

        Runs on the coordinator thread after a blocking execution fence (see
        finish_executors), so no Legion task is touching this executor.
        Run-level emits of Aggregate-declared outputs land in self.agg (on
        this GPU) instead of the host reducer; bd_aggregate then merges them.
        """
        if self.workers is None or self.finished:
            return
        self.finished = True
        # Catch up every scope the run opened, including ones this device got
        # no batch of: TaskWorkers places begin/end pairs for them so every
        # stream reports completion.
        for k in range(len(self.scopes), len(self.ctx.scope_begin_ts)):
            self.scope_for(k, self.ctx.scope_begin_ts[k])
        if self.ctx.entered is not None:
            self.workers.note_step_entered(self.ctx.entered)
        if self.ctx.ended is not None:
            self.workers.note_step_ended(self.ctx.ended)
        if status != "complete" and self.ctx.cut:
            self.workers.note_cutoff()
        if self.agg is not None:
            self.agg.status = status
        self.workers.finish_run(status)

    def retire(self):
        with _phase(self.timer, "retire"):
            self._retire()

    def _retire(self):
        drain, self._drain = self._drain, None
        if drain is not None and next(drain, None) is not None:
            raise RuntimeError("legate executor: more than one batch was in flight")

    def _dump_timeline(self):
        if not self.timeline:
            return
        import cupy as cp
        import json
        rows = []
        for h, ev_a, ev_b in self.timeline:
            ev_b.synchronize()
            # GPU times relative to the same origin as the host clock
            h = dict(h)
            h["g_start"] = cp.cuda.get_elapsed_time(self._ev0, ev_a) / 1e3
            h["g_end"] = cp.cuda.get_elapsed_time(self._ev0, ev_b) / 1e3
            rows.append(h)
        rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
        path = os.path.join(_TIMELINE_DIR, f"timeline.rank{rank}.dev{self.device_id}.pid{os.getpid()}.json")
        os.makedirs(_TIMELINE_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(dict(rank=int(rank), device=self.device_id, pid=os.getpid(),
                           depth=self.depth, batches=rows), f)
        self.timeline = None

    def close(self):
        try:
            self._dump_timeline()
        except Exception as exc:          # noqa: BLE001 - diagnostics only
            print(f"[legate] timeline dump failed: {exc}", file=sys.stderr, flush=True)
        if self.timer is not None:
            self.timer.report(f"pid={os.getpid()} device={self.device_id}")
        # Reported before reader.close(), which drains any outstanding
        # read-ahead and would otherwise be able to raise first.  One trailing
        # read is negligible against a run's total.
        try:
            from psana.gpu.gpu_kvikio_read import format_io_stats, read_stats_enabled
            if read_stats_enabled():
                rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
                role = "probe" if self._probe else "worker"
                print(format_io_stats(self.reader.io_stats(),
                                      f"legate rank={rank} device={self.device_id} "
                                      f"role={role}"),
                      file=sys.stderr, flush=True)
        except Exception as exc:          # noqa: BLE001 - diagnostics only
            print(f"[legate] read stats failed: {exc}", file=sys.stderr, flush=True)
        errors = []
        if self.workers is not None and not self.finished:
            # Never finalized (error, early close): close the instances
            # without exporting a partial result.
            self.workers.mark_failed()
            self.finished = True
            try:
                self.workers.finish_run("failed")
            except BaseException as exc:     # noqa: BLE001
                errors.append(exc)
        for closer in (self.drain_ahead, lambda: [None for _ in self.pool.flush()],
                       self.reader.close, self.constants.close):
            try:
                closer()
            except BaseException as exc:     # noqa: BLE001
                errors.append(exc)
        if errors:
            raise errors[0]


_executors: dict = {}
_executors_lock = threading.Lock()


def get_executor(constants_generation=None) -> GpuTaskExecutor:
    """The per-GPU executor, refreshed for the CALLER's constants generation.

    A task body must pass the generation it was launched with; passing None
    (serial/MPI, probes, tests) leaves the cached constants alone.
    """
    import cupy as cp
    dev = cp.cuda.runtime.getDevice()
    ctx = get_run_context()
    ex = _executors.get(dev)
    if ex is None or ex.ctx is not ctx:
        with _executors_lock:
            ex = _executors.get(dev)
            if ex is None or ex.ctx is not ctx:
                if ex is not None:
                    ex.close()
                ex = GpuTaskExecutor(ctx)
                _executors[dev] = ex
    if constants_generation is not None:
        ex.refresh_constants_if_needed(int(constants_generation))
    return ex


# device -> DeviceAggregates handed over by finish_executors for bd_aggregate.
# Kept apart from the executors: the merge launch is asynchronous and may run
# after close_executors() has torn the executors down.
_pending_aggregates: dict = {}
_pending_lock = threading.Lock()


def take_pending_aggregates(dev):
    with _pending_lock:
        return _pending_aggregates.pop(dev, None)


def unmerged_scopes(acc):
    """Scopes still held by an accumulator, as ``name@scope`` labels.

    The merge pops every scope it consumes, so anything left means some GPU's
    contribution never reached the merged store and the delivered result is
    short.  Checked by the caller AFTER freeing, and only for a run that
    completed: a failed run legitimately leaves scopes whose merge was never
    launched.
    """
    return sorted(f"{n}@{'run' if b is None else b}"
                  for n, b in getattr(acc, "acc", {}) or ())


def finish_executors(status):
    """Finalize every stateful executor of this process (end hooks, emits).

    Call after a BLOCKING execution fence, so no Legion task is touching an
    executor.  Runs on the calling thread under the executor's device; the
    workers' streams are ordinary CUDA streams in the primary context.
    """
    import cupy as cp
    first = None
    for ex in list(_executors.values()):
        try:
            with cp.cuda.Device(ex.device_id):
                ex.finish(status)
                if ex.agg is not None:
                    # Needed: this runs on the COORDINATOR thread, not in a
                    # Legion task, so no end-of-task barrier covers it.  The
                    # end_run adds were issued on the workers' streams and must
                    # land before ex.agg is handed to a later task.
                    cp.cuda.Device().synchronize()
                    with _pending_lock:
                        _pending_aggregates[ex.device_id] = ex.agg
                    ex.agg = None
        except BaseException as exc:          # noqa: BLE001
            first = first or exc
    if first is not None:
        raise first


def report_task_totals():
    if _TASK_TOTAL:
        w = sum(x for x, _ in _TASK_TOTAL); c = sum(y for _, y in _TASK_TOTAL)
        print(f"[legate-task-timing] pid={os.getpid()} tasks={len(_TASK_TOTAL)} "
              f"body_wall={w:.2f}s body_cpu={c:.2f}s ({c / max(w, 1e-9) * 100:.0f}%) "
              f"mean_body={w / len(_TASK_TOTAL) * 1e3:.1f}ms", file=sys.stderr, flush=True)


def close_executors():
    report_task_totals()
    with _executors_lock:
        exs = list(_executors.values())
        _executors.clear()
    for ex in exs:
        try:
            ex.close()
        except BaseException as exc:          # noqa: BLE001
            print(f"[legate] executor close failed on device {ex.device_id}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Envelopes for task-side event selection
# ---------------------------------------------------------------------------

class _TsDgram:
    """Timestamp-only stand-in: EventPool.submit only needs envelope timestamps
    (select_task_events matches on utils.first_timestamp(envelope.dgrams))."""
    __slots__ = ('_ts',)

    def __init__(self, ts):
        self._ts = int(ts)

    def timestamp(self):
        return self._ts

    def __bool__(self):
        return True


class _TsEnvelope:
    __slots__ = ('dgrams',)

    def __init__(self, ts):
        self.dgrams = (_TsDgram(ts),)


def envelopes_for(timestamps):
    return [_TsEnvelope(ts) for ts in timestamps]


# ---------------------------------------------------------------------------
# Output schema probe (coordinator, once per run)
# ---------------------------------------------------------------------------

def probe_publications(gpu_view_bytes: bytes, files: BatchFiles, timestamps, step=(0, 0)):
    """Run the user task once on a real batch and record each output's
    per-event row shape and dtype.

    Runs on the coordinator's own GPU (outside Legion's task scheduler), with a
    throw-away executor, so it does not perturb the per-device executors.
    Returns ``{name: (row_shape, numpy dtype)}``.

    For a stateful task the throw-away executor builds its own worker
    instances (factory() + begin_run) and closes them as failed, so they run
    no end_step/end_run and emit nothing; a stateful task may publish no
    per-event outputs at all (empty schema).
    """
    from psana.gpu.gpu_batch import GpuBatchView
    ex = GpuTaskExecutor(get_run_context())
    ex._probe = True            # its read stats describe one batch, not the run
    try:
        gv = GpuBatchView(gpu_view_bytes, validate=True)
        _record, pubs = ex.run_batch(gv, files, envelopes_for(timestamps), step=step)
        schema = {}
        for _ts, outputs in pubs.items():
            for name, row in outputs.items():
                shape, dtype = tuple(row.shape), np.dtype(row.dtype)
                prev = schema.get(name)
                if prev is not None and prev != (shape, dtype):
                    raise ValueError(
                        f"GpuTask output {name!r} has varying per-event shape/dtype "
                        f"{prev} vs {(shape, dtype)}; LegateDataSource needs fixed rows")
                schema[name] = (shape, dtype)
        ex.retire()
        if not schema and not ex.task.stateful:
            raise RuntimeError("GpuTask published nothing on the probe batch")
        return schema
    finally:
        ex.close()
        del ex
        # The probe built a full executor (and, for a stateful task, its
        # worker banks) on this GPU.  close() drops the arrays, but CuPy's
        # pools keep the blocks, and the real executor sizes its budget from
        # cudaMemGetInfo free memory, which does not count cached blocks: a
        # bank that fits could then be refused.  Return them to the driver.
        try:
            import cupy as cp
            cp.cuda.Device().synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:                 # noqa: BLE001 - best effort
            pass


# ---------------------------------------------------------------------------
# Task body (shared by the GPU variant and CPU-only unit tests)
# ---------------------------------------------------------------------------

class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def run_tile(view_tile_np, global_base, out_tiles, wave, ex=None,
             constants_generation=None):
    """Process one tile: ``view_tile_np`` is (btpt, M) uint8 GPUBAT1 rows.

    ``wave`` is the WaveInfo of the launch (file identity, step and selected
    timestamps per row).  ``out_tiles`` maps output name -> device array
    (btpt, max_events, *row).  Rows not written by this call are left
    untouched; the coordinator only reads rows of events it knows were
    selected.

    Rows are decoded first, then processed in order with one batch of
    read-ahead: row j+1's reads are issued before row j is parsed, prepared
    and handed to the user task, so file I/O overlaps GPU work as it does on
    a BD rank.
    """
    from psana.gpu.gpu_batch import GpuBatchView, GPU_HEADER_FMT, GPU_HEADER_NBYTES
    import struct
    M = view_tile_np.shape[1]
    if M < GPU_HEADER_NBYTES:
        raise ValueError(f"GPUBAT1 slot of {M} bytes cannot hold a header")
    work = []                    # (row j, GpuBatchView, BatchFiles, {ts: index}, step)
    for j in range(view_tile_np.shape[0]):
        gs = global_base + j
        row = view_tile_np[j]
        # Padding rows are all zero: magic == 0.  total_nbytes is the last
        # header field (see GpuBatchHeader).
        header = struct.unpack_from(GPU_HEADER_FMT, row.tobytes(), 0)
        if header[0] == 0:
            continue
        nbytes = int(header[-1])
        if not 0 < nbytes <= M:
            raise ValueError(f"legate task: batch row {gs} claims {nbytes} bytes "
                             f"in a {M}-byte slot")
        gv = GpuBatchView(row[:nbytes].tobytes(), validate=True)
        if not gv.has_work:
            continue
        files = wave.files.get(gs)
        if files is None:
            raise RuntimeError(f"legate task: no file snapshot for batch row {gs}")
        ts_to_index = {int(e.timestamp): int(e.batch_event_index)
                       for e in gv.iter_events() if int(e.n_desc) > 0}
        wanted = wave.select.get(gs)
        if wanted is not None:
            ts_to_index = {ts: ts_to_index[ts] for ts in wanted if ts in ts_to_index}
        if not ts_to_index:
            continue
        work.append((j, gv, files, ts_to_index, wave.steps.get(gs, (0, 0)),
                     wave.bins.get(gs)))
    if not work:
        return                   # all-padding tile: build no executor
    if ex is None:
        ex = get_executor(constants_generation)
    if hasattr(ex, "submit_batch") and _PIPELINE:
        _run_pipelined(ex, work, out_tiles)
        return
    overlap = hasattr(ex, "issue_ahead")
    try:
        for k, (j, gv, files, ts_to_index, step, bins) in enumerate(work):
            nxt = None
            if overlap and k + 1 < len(work):
                nxt = (work[k + 1][1], work[k + 1][2])
            kw = dict(step=step, bins=bins)
            if nxt is not None:
                kw["next_read"] = nxt
            _record, pubs = ex.run_batch(gv, files, envelopes_for(ts_to_index), **kw)
            copy = _phase(getattr(ex, "timer", None), "copy_out")
            copy.__enter__()
            # The copy into the Legate output tile runs on the batch's own
            # stream (where its publications were produced) and is waited for
            # before the slot is released, so neither the slot's next use nor
            # Legion (which reads the tile once the task returns) can race it.
            stream = getattr(ex, "stream", None)
            try:
                with (stream if stream is not None else _null_ctx()):
                    for ts, outputs in pubs.items():
                        e = ts_to_index[int(ts)]
                        for name, prow in outputs.items():
                            dst = out_tiles.get(name)
                            if dst is None:
                                raise RuntimeError(
                                    f"GpuTask published {name!r}, which the probe batch "
                                    f"did not; LegateDataSource needs a fixed output set")
                            dst[j, e][...] = prow.array
                if stream is not None:
                    stream.synchronize()
            finally:
                copy.__exit__(None, None, None)
                ex.retire()
    except BaseException:
        drain = getattr(ex, "drain_ahead", None)
        if drain is not None:
            drain()
        raise


def _run_pipelined(ex, work, out_tiles):
    """Keep up to ex.depth batches in flight, as a BD rank's GpuEventManager does.

    For each batch: wait for its reads, issue the next batch's reads, submit
    (parse/prepare/user task, asynchronous on the slot's stream), enqueue the
    copy of its publications into the output tile on the same stream.  Only
    when the pool is full is the OLDEST batch waited for and released, so
    batch j's GPU work overlaps batch j+1's reads and submission.  Every
    in-flight batch is drained before the task returns: Legion reads the
    output tiles as soon as the task body ends.
    """
    try:
        for k, (j, gv, files, ts_to_index, step, bins) in enumerate(work):
            if ex.pool_full:
                ex.retire_oldest()
            nxt = (work[k + 1][1], work[k + 1][2]) if k + 1 < len(work) else None
            record = ex.submit_batch(gv, files, envelopes_for(ts_to_index),
                                     step=step, next_read=nxt, bins=bins)
            ex.enqueue_copy(record, j, ts_to_index, out_tiles)
        ex.drain()
    except BaseException:
        ex.drain_ahead()
        try:
            ex.drain()
        except BaseException:      # noqa: BLE001 - the original error wins
            pass
        raise


# ---------------------------------------------------------------------------
# Legate task registration
# ---------------------------------------------------------------------------

MAX_OUTPUTS = 4   # fixed task signature: up to 4 published names per GpuTask


if _LEGATE_AVAILABLE:
    from legate.core import VariantOptions as _VariantOptions
    from legate.core.task import PyTask as _PyTask

    # Output stores are 2-D (rows, max_events * row_elems) of the row dtype,
    # so one tiling works for every name; the task reshapes each tile to
    # (btpt, max_events, *row_shape).  Unused output slots are (rows, 1) uint8.
    #
    # `token` is a (n_tasks, 1) int64 store, one element per point, that the
    # coordinator creates ONCE per run and passes to every launch of the run
    # as input AND output (read-write) with the same (1, 1) tiling.  It holds
    # no data the task needs; its purpose is the dependency it creates: point
    # p of wave k+1 reads what point p of wave k wrote, so Legion runs them in
    # order.  With a fixed launch shape a point stays on one GPU, so every
    # GPU sees its batches -- and a stateful worker its step scopes -- in
    # dispatch order, without an execution fence.  The body bumps its
    # element, which also records how many waves that point ran.

    def _bd_gputask_cpu(view_store: InputArray, token_in: InputArray,
                        out0: OutputArray, out1: OutputArray, out2: OutputArray,
                        out3: OutputArray, token: OutputArray, wave_id: int,
                        constants_generation: int) -> None:
        """CPU stub; the work is GPU-only."""

    def _bd_gputask_gpu(view_store: InputArray, token_in: InputArray,
                        out0: OutputArray, out1: OutputArray, out2: OutputArray,
                        out3: OutputArray, token: OutputArray, wave_id: int,
                        constants_generation: int) -> None:
        import cupy as cp
        ctx = get_run_context()
        point = int(token.data().domain.lo[0])
        note_wave_started(ctx, point, int(wave_id), dev=cp.cuda.runtime.getDevice())
        wave, kept = lookup_wave(ctx, int(wave_id))
        if wave is None:
            raise RuntimeError(f"legate task: wave {wave_id} not registered "
                               f"(registered: {kept})")
        view_np = cp.asarray(view_store).get()          # (btpt, M) host
        global_base = int(view_store.data().domain.lo[0])
        btpt = view_np.shape[0]
        names = list(ctx.output_schema)
        stores = (out0, out1, out2, out3)
        tiles = {}
        for k, name in enumerate(names):
            row_shape, dtype = ctx.output_schema[name]
            flat = cp.asarray(stores[k])                # (btpt, max_ev*row_elems)
            if flat.dtype != dtype:
                raise TypeError(f"legate task: output store for {name!r} is "
                                f"{flat.dtype}, schema says {dtype}")
            elems = max(1, int(np.prod(row_shape, dtype=np.int64)))
            tiles[name] = flat.reshape((btpt, flat.shape[1] // elems) + tuple(row_shape))
        tt = _PhaseTimer() if _TASK_TIMING else None
        with _phase(tt, f"task_body wave={int(wave_id)}"):
            run_tile(view_np, global_base, tiles, wave,
                     constants_generation=int(constants_generation))
        # Token: read-write, so this write orders the next wave's point after
        # this one.  token_in and token may or may not share an instance.
        # NB this is a cupy op on the current (null) stream, which is NOT the
        # Legate task stream; it is covered only by the end-of-task
        # cuCtxSynchronize that `elide_device_ctx_sync=False` buys us (see the
        # registration below).  Do not read this as Legion tracking the write.
        t_in, t_out = cp.asarray(token_in), cp.asarray(token)
        t_out[...] = t_in + 1
        if tt is not None:
            k = next(iter(tt.wall))
            _TASK_TOTAL.append((tt.wall[k], tt.cpu[k]))

    from legate.core.task import ADD as _ADD, ReductionStore as _RedStore

    def _bd_aggregate_cpu(f0: _RedStore[_ADD], f1: _RedStore[_ADD], f2: _RedStore[_ADD],
                          f3: _RedStore[_ADD], touched: _RedStore[_ADD], token_in: InputArray,
                          token: OutputArray, tag: int, scope: int) -> None:
        """CPU stub; the accumulators live on the GPU."""

    def _bd_aggregate_gpu(f0: _RedStore[_ADD], f1: _RedStore[_ADD], f2: _RedStore[_ADD],
                          f3: _RedStore[_ADD], touched: _RedStore[_ADD], token_in: InputArray,
                          token: OutputArray, tag: int, scope: int) -> None:
        """Add this GPU's accumulator of one (declared output, scope) into the
        merged stores of that scope.

        ``f0..f3`` are the output's fields (unused slots are 1-element
        stores), each the whole (keys, *shape) store with ADD privilege, and
        ``touched`` is (keys,) int64 counting which GPUs emitted each key.
        Legion folds every point's contribution -- every GPU of every rank.
        ``tag`` indexes ctx.agg_names; ``scope`` is the step's begin_ts, or
        -1 for the run-level record.  The token is read-write, so this runs
        after the point's last bd_gputask.
        """
        import cupy as cp
        ctx = get_run_context()
        name = ctx.agg_names[int(tag)]
        begin_ts = None if int(scope) < 0 else int(scope)
        dev = cp.cuda.runtime.getDevice()
        # Keyed by device below, so a second merge point on this GPU would
        # find nothing to pop and silently drop another GPU's contribution.
        check_point_device(ctx, int(token.data().domain.lo[0]), dev)
        outs = (f0, f1, f2, f3)
        dbg = os.environ.get("PS_LEGATE_AGG_DEBUG")
        # Take this scope's accumulator rather than peeking at it: the adds
        # below are not idempotent, so if this GPU is ever handed a second
        # point of the launch the same contribution would be counted twice.
        # One point per GPU is what makes that impossible (asserted in
        # note_wave_started), and popping keeps it from being silent if that
        # ever stops holding.
        with _pending_lock:
            mine = _pending_aggregates.get(dev)
            have = None if mine is None else sorted(str(k[1]) for k in mine.acc if k[0] == name)
            acc = None if mine is None else mine.acc.pop((name, begin_ts), None)
            touched_keys = () if mine is None else mine.touched.pop((name, begin_ts), ())
        if dbg == "2":   # light: no D2H of the accumulators before the adds
            print(f"[agg-debug] merge dev={dev} name={name} scope={begin_ts} hit={acc is not None}",
                  file=sys.stderr, flush=True)
        elif dbg:
            print(f"[agg-debug] merge dev={dev} name={name} scope={begin_ts} "
                  f"have={have} "
                  f"hit={acc is not None} "
                  f"vals={None if acc is None else {f: cp.asnumpy(v).reshape(v.shape[0], -1)[:, 0].tolist() for f, v in acc.items()}}",
                  file=sys.stderr, flush=True)
        # No device sync here.  The accumulators were written on the workers'
        # streams by earlier tasks, and a task does not complete until the
        # end-of-task cuCtxSynchronize has drained the whole context, so by the
        # time Legion starts this task that work has landed.  The same barrier
        # covers the adds below before this task returns.
        if mine is not None and begin_ts is not None and mine.step_truncated.get(begin_ts):
            # flag slot: touched has keys+1 elements; the last counts GPUs that
            # reported this step truncated
            cp.asarray(touched)[-1] += 1
        if acc is not None:
            agg = mine.layouts[name]
            for k, fname in enumerate(agg.layout()):
                dst = cp.asarray(outs[k])
                # The merged store's key dimension is padded up to a whole
                # number of per-rank blocks (see _merge_aggregates), so it can
                # be longer than the accumulator.  Add into the real keys only;
                # the padding stays zero and is never delivered.
                src = acc[fname].astype(dst.dtype, copy=False)
                dst[:src.shape[0]] += src
            t = cp.asarray(touched)
            for key in touched_keys:
                t[key] += 1                      # t[-1] is the truncated flag
        t_in, t_out = cp.asarray(token_in), cp.asarray(token)
        t_out[...] = t_in + 1
        if dbg == "2" and acc is not None:
            print(f"[agg-debug] after  dev={dev} scope={begin_ts} "
                  f"acc={ {f: cp.asnumpy(v).reshape(v.shape[0], -1)[:, 0].tolist() for f, v in acc.items()} } "
                  f"dst={ [cp.asnumpy(cp.asarray(o)).reshape(-1)[:2].tolist() for o in outs[:len(acc)]] }",
                  file=sys.stderr, flush=True)

    # Both GPU variants do their real work on streams Legate does not know
    # about: every EventPool slot stream, plus the token write below, which
    # lands on cupy's current (null) stream.  What makes that safe is
    # `elide_device_ctx_sync=False`, under which Legate issues the equivalent
    # of cuCtxSynchronize() at the end of each GPU task -- a device-wide
    # barrier that covers every stream in the context, not just the task's.
    #
    # That is Legate's default today, but variant_options.h states the default
    # "may default to `true` in the future", and `true` is "in effect, a
    # promise that the user task does not perform work on a stream other than
    # the task's stream" -- which this task cannot make.  Were it to flip, the
    # output-tile copies and the token write would stop being covered and the
    # wave ordering would silently stop ordering anything.  So pin it rather
    # than inherit it.
    # ---------------------------------------------------------------- fold
    # PS_LEGATE_AGG_FOLD=1 replaces the broadcast ADD reduction with the
    # mailbox pattern the bin-owner prototype measured as both the safest and
    # the fastest routing (hand-tiled, no constraints):
    #
    #   publish  point p WRITES its accumulator into row p of a (P, P*W) store
    #   fold     point d reads src.transpose((1,0)).partition_by_tiling((W, P))
    #            -- its own key block from EVERY source -- and adds the P
    #            contributions into row d of a (P, W) merged store.
    #
    # What this buys is MOVEMENT, not footprint.  add_reduction on an
    # unpartitioned store is broadcast, so every point gets a reduction instance
    # the size of the whole declared output and Legion folds P of them; here
    # each point pulls only the off-GPU blocks, (P-1)/P of one copy, and nothing
    # is folded.  Peak memory is no better and currently worse: per GPU this
    # holds the DeviceAggregates bank, the publish row, and the (W, P) gather
    # tile -- and W*P == padded_keys*elems, so that tile is itself one full
    # output.  About 3x the output per GPU against about 2x for the reduction
    # path.  That is why the flag is off by default; chunking the key range
    # would cut the peak at the cost of C times the launches.
    #
    # The colour space of every tiling must equal the launch shape -- that is
    # what the transpose buys: (P, P*W) tiled (1, P*W) is (P, 1) for publish,
    # and transposed to (P*W, P) tiled (W, P) is (P, 1) again for the fold.
    _AGG_FOLD = os.environ.get("PS_LEGATE_AGG_FOLD", "0") == "1"

    def _bd_agg_publish_cpu(s0: OutputArray, s1: OutputArray, s2: OutputArray,
                            s3: OutputArray, touched: _RedStore[_ADD],
                            token_in: InputArray, token: OutputArray,
                            tag: int, scope: int) -> None:
        """CPU stub; the accumulators live on the GPU."""

    def _bd_agg_publish_gpu(s0: OutputArray, s1: OutputArray, s2: OutputArray,
                            s3: OutputArray, touched: _RedStore[_ADD],
                            token_in: InputArray, token: OutputArray,
                            tag: int, scope: int) -> None:
        """Write this GPU's accumulator for (output, scope) into its own tile.

        Same bookkeeping as _bd_aggregate_gpu -- pop the scope so a second
        point cannot publish it twice, bump `touched` so the coordinator knows
        which keys exist -- but a WRITE into one tile rather than an ADD into a
        broadcast instance.
        """
        import cupy as cp
        ctx = get_run_context()
        name = ctx.agg_names[int(tag)]
        begin_ts = None if int(scope) < 0 else int(scope)
        dev = cp.cuda.runtime.getDevice()
        check_point_device(ctx, int(token.data().domain.lo[0]), dev)
        outs = (s0, s1, s2, s3)
        with _pending_lock:
            mine = _pending_aggregates.get(dev)
            acc = None if mine is None else mine.acc.pop((name, begin_ts), None)
            touched_keys = () if mine is None else mine.touched.pop((name, begin_ts), ())
        # No device sync: see _bd_aggregate_gpu.  The end-of-task
        # cuCtxSynchronize of an earlier task already landed the accumulator,
        # and this task's own covers the writes below.
        if mine is not None and begin_ts is not None and mine.step_truncated.get(begin_ts):
            cp.asarray(touched)[-1] += 1
        # Write every element of every row, including the padded tail and the
        # rows of a GPU with nothing for this scope.  An output privilege may
        # be write-discard, in which case the coordinator's issue_fill is not
        # visible here and anything left unwritten is whatever the instance
        # held -- which the fold would then add into real keys.
        agg = ctx.agg_layouts.get(name)      # known on every point, even with no acc
        if agg is not None:
            for k, fname in enumerate(agg.layout()):
                dst = cp.asarray(outs[k]).reshape(-1)
                if acc is None:
                    dst[...] = 0
                    continue
                src = acc[fname].astype(dst.dtype, copy=False).reshape(-1)
                dst[:src.size] = src
                if src.size < dst.size:
                    dst[src.size:] = 0
        if acc is not None:
            t = cp.asarray(touched)
            for key in touched_keys:
                t[key] += 1
        t_in, t_out = cp.asarray(token_in), cp.asarray(token)
        t_out[...] = t_in + 1

    # Write-only destination: exactly one fold writes each merged block, so
    # there is nothing to accumulate onto.  That also avoids declaring the block
    # read-write, which would need it in the signature TWICE (once InputArray,
    # once OutputArray) to match add_input + add_output -- and a mismatch makes
    # Legate reject the launch ("Expected Nargs(2) input arguments, have 3").
    def _bd_agg_fold_cpu(src: InputArray, dst: OutputArray,
                         token_in: InputArray, token: OutputArray) -> None:
        """CPU stub; the fold is GPU-only."""

    def _bd_agg_fold_gpu(src: InputArray, dst: OutputArray,
                         token_in: InputArray, token: OutputArray) -> None:
        """Add this block's contribution from every source into the owner row.

        ``src`` is the transposed tile (W, P): W payload elements of THIS
        block, one column per source point.  Summing axis 1 in a fixed order
        keeps the result bit-identical run to run, which the parity test
        requires.
        """
        import cupy as cp
        # No device sync either side: the publish task that filled `src` did
        # not complete until its end-of-task cuCtxSynchronize returned, and
        # this task's own barrier lands the adds before it completes.
        s = cp.asarray(src)
        d = cp.asarray(dst).reshape(-1)
        d[...] = s.reshape(d.size, -1).sum(axis=1, dtype=d.dtype)
        t_in, t_out = cp.asarray(token_in), cp.asarray(token)
        t_out[...] = t_in + 1

    _CTX_SYNC = _VariantOptions(elide_device_ctx_sync=False)

    _agg_pytask = _PyTask(func=_bd_aggregate_cpu,
                          variants=(VariantCode.CPU, VariantCode.GPU),
                          constraints=[], options=_CTX_SYNC)
    _agg_pytask.gpu_variant(_bd_aggregate_gpu)
    _agg_pytask.complete_registration()
    bd_aggregate = _agg_pytask

    _bd_pytask = _PyTask(func=_bd_gputask_cpu,
                         variants=(VariantCode.CPU, VariantCode.GPU),
                         constraints=[], options=_CTX_SYNC)
    _bd_pytask.gpu_variant(_bd_gputask_gpu)
    _bd_pytask.complete_registration()
    bd_gputask = _bd_pytask

    _pub_pytask = _PyTask(func=_bd_agg_publish_cpu,
                          variants=(VariantCode.CPU, VariantCode.GPU),
                          constraints=[], options=_CTX_SYNC)
    _pub_pytask.gpu_variant(_bd_agg_publish_gpu)
    _pub_pytask.complete_registration()
    bd_agg_publish = _pub_pytask

    _fold_pytask = _PyTask(func=_bd_agg_fold_cpu,
                           variants=(VariantCode.CPU, VariantCode.GPU),
                           constraints=[], options=_CTX_SYNC)
    _fold_pytask.gpu_variant(_bd_agg_fold_gpu)
    _fold_pytask.complete_registration()
    bd_agg_fold = _fold_pytask
else:
    bd_aggregate = None
    bd_agg_publish = None
    bd_agg_fold = None
    _AGG_FOLD = False

    def bd_gputask(*args, **kwargs):
        raise RuntimeError(
            "bd_gputask requires the legate_env environment.\n"
            "Run: source setup_legate_env.sh  (from the lcls2 checkout root)")
