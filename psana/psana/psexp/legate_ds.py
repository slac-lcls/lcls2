"""
legate_ds.py — LegateDataSource / LegateRun: psana2 events through Legate GPU tasks.

User contract
-------------
Identical to the serial / MPI GPU path on this branch:

    ds = DataSource(exp=..., run=..., detectors=[det], gpu_det=det,
                    gpu_fn=GpuTask(fn, inputs=[...], calibconst=[...]),
                    batch_size=20)
    for run in ds.runs():
        for evt in run.events():
            evt.gpu.get("det.calib").on_cpu      # or .on_gpu / .on_gpu_view

Launch under Legate with PS_PARALLEL=legate, e.g.

    PS_PARALLEL=legate legate --gpus 1 --utility 4 --fbmem 16384 script.py
    PS_PARALLEL=legate PS_LEGATE_RANKS=2 legate --ranks-per-node 2 --gpus 1 \
        --launcher mpirun --gpu-bind 0/1 --utility 4 script.py

Pipeline
--------
Coordinator (control-replicated: every rank runs this identical code)
    SmdReaderManager -> EventBuilder -> (smd batch, GPUBAT1 batch) pairs
    CPU EventManager over the smd batch: transitions are applied in order
    (env store), L1 envelopes are kept for delivery.
    Batches accumulate into a wave of PS_LEGATE_WINDOW batches.

Wave dispatch
    One index launch of legate_tasks.bd_gputask over (n_tasks, 1) points;
    point t owns batches [t*btpt, (t+1)*btpt).  The task body reads, parses,
    prepares inputs and runs the user GpuTask through EventPool.submit — the
    same unit a BD rank's GpuEventManager uses — and copies each publication
    into that tile of the per-name output store.

Collection
    Each rank yields events of the tiles it owns (round robin over task
    points).  An event's results are the rows of its batch's tile, mapped by
    GPUBAT1 batch_event_index.  Materialisation is lazy: get_child_store()
    gives a device view of the owned tile (this is the Legion fence).  That
    fence only covers the task's copies because the task body drains them
    before returning and Legate issues a device-wide cuCtxSynchronize at the
    end of every GPU task -- see the elide_device_ctx_sync note in
    legate_tasks.py; the copies run on psana's slot streams, which Legate does
    not track.

Environment
-----------
  PS_PARALLEL=legate             route DataSource() here
  PS_LEGATE_WINDOW=N             batches per wave (default 4)
  PS_LEGATE_GPU_VIEW_BYTES=N     GPUBAT1 bytes per batch row (default 131072);
                                 checked against every batch, fails loudly
  PS_LEGATE_RANKS=N              Legate rank count, for the launcher sanity check
  PS_LEGATE_TIMING=1             per-wave [legate-timing] lines
  PS_LEGATE_PREFETCH_SMD=0       disable the SMD read-ahead thread (default on)
  PS_LEGATE_GPU_BUDGET_FRACTION  share of FREE device memory the per-GPU
                                 executor may use (default 0.85), when
                                 gpu_memory_budget_gb is not given
"""

import os
import queue as _queue
import sys
import threading as _threading
import time

import numpy as np

from psana import utils
from psana.dgrammanager import DgramManager
from psana.event import EventEnvelope
from psana.psexp import TransitionId
from psana.psexp.ds_base import DataSourceBase
from psana.psexp.run import RunSerial
from psana.psexp.smdreader_manager import SmdReaderManager
from psana.smalldata import SmallData

from psana.psexp.legate_tasks import (
    _LEGATE_AVAILABLE,
    MAX_OUTPUTS,
    PS_LEGATE_GPU_VIEW_BYTES,
    BatchFiles,
    RunContext,
    close_executors,
    probe_publications,
    set_run_context,
    WaveInfo,
    register_wave,
    release_waves_through,
    finish_executors,
)


def _timing_enabled():
    return os.environ.get("PS_LEGATE_TIMING", "0") == "1"


_PREFETCH_SMD = os.environ.get("PS_LEGATE_PREFETCH_SMD", "1") != "0"


# ---------------------------------------------------------------------------
# Wave layout
# ---------------------------------------------------------------------------

def tile_layout(window, n_gpu, n_ranks=1):
    """Return (n_tasks, btpt, padded_window) for a wave of *window* batches.

    * n_tasks * btpt covers every batch (ceiling division), so a partial final
      wave cannot drop batches.
    * n_tasks is a multiple of n_ranks, so range(rank, n_tasks, n_ranks) gives
      every rank the same number of tiles: under control replication every
      rank must issue the same Legate operations, and materialising a tile is
      one.  Padding rows are empty batches every side skips.
    """
    window = int(window)
    n_gpu = max(1, int(n_gpu))
    n_ranks = max(1, int(n_ranks))
    n_tasks = max(n_ranks, (n_gpu // n_ranks) * n_ranks)
    btpt = max(1, -(-window // n_tasks))
    return n_tasks, btpt, n_tasks * btpt


def owned_rows(window, n_tasks, btpt, rank, n_ranks):
    """Batch rows yielded by *rank*: the rows of its round-robin tiles."""
    rows = []
    for t in range(rank, n_tasks, n_ranks):
        rows.extend(range(t * btpt, min((t + 1) * btpt, window)))
    return rows


# ---------------------------------------------------------------------------
# One parsed batch, as the coordinator keeps it
# ---------------------------------------------------------------------------

class _Batch:
    """One EB batch as the coordinator keeps it.

    events       [(batch_event_index, timestamp, has_gpu)] in GPUBAT1 order —
                 every L1 of the batch, including ones with no GPU descriptor
                 (delivered with no GPU results, as GpuEventManager does)
    transitions  [(timestamp, dgrams)] non-L1 records of the batch, in order;
                 applied to the env store at DELIVERY, interleaved with the
                 events by timestamp, on every rank whether or not it owns
                 the batch's events
    step         StepScope index of this batch's events (0 before the first
                 BeginStep), and step_ts that scope's BeginStep timestamp
    """

    __slots__ = ("view_bytes", "envelopes", "files", "events", "transitions",
                 "step", "step_ts", "has_work", "bins")

    def __init__(self, view_bytes, envelopes, files, events, transitions, step,
                 has_work, step_ts=0, bins=None):
        self.view_bytes = view_bytes      # bytes, exact GPUBAT1 (may hold 0 events)
        self.envelopes = envelopes        # {timestamp: EventEnvelope} L1 only
        self.files = files                # BatchFiles snapshot
        self.events = events
        self.transitions = transitions
        self.step = step
        self.step_ts = step_ts
        self.has_work = has_work
        self.bins = bins                  # {timestamp: bin} or None


class _Wave:
    __slots__ = ("batches", "stores", "parts", "view_store", "n_tasks",
                 "btpt", "padded", "max_events", "row_of", "wave_id")

    def __init__(self, batches, stores, parts, view_store, n_tasks, btpt,
                 padded, max_events):
        self.batches = batches
        self.stores = stores
        self.parts = parts
        self.view_store = view_store
        self.n_tasks = n_tasks
        self.btpt = btpt
        self.padded = padded
        self.max_events = max_events
        self.row_of = {}          # id(batch) -> row in the launch, GPU batches only
        self.wave_id = None       # registry key; None for a wave with no launch


# ---------------------------------------------------------------------------
# SMD read-ahead
# ---------------------------------------------------------------------------

class _SmdPrefetcher:
    """Read the next batches on a thread while Legion dispatches the current wave.

    The producer issues no Legate operations (it reads files and builds numpy
    views), so per-rank operation streams stay identical, as control
    replication requires.  Legion releases the GIL during dispatch, which is
    what lets this thread make progress.  After an item that carries a
    BeginStep the thread parks until resume(), so it cannot apply the next
    step's transitions before the coordinator has switched constants.
    """

    _DONE = object()

    def __init__(self, gen, maxsize):
        self._gen = gen
        self._q = _queue.Queue(maxsize=max(1, maxsize))
        self._stop = _threading.Event()
        self._error = None
        self._thread = _threading.Thread(target=self._run, name="legate-smd-prefetch",
                                         daemon=True)
        self._thread.start()

    def _run(self):
        it = iter(self._gen)
        try:
            while not self._stop.is_set():
                try:
                    item = next(it)
                except StopIteration:
                    return
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.05)
                        break
                    except _queue.Full:
                        continue
        except BaseException as exc:      # noqa: BLE001 - re-raised on main thread
            self._error = exc
        finally:
            # Unbounded put: the consumer is routinely blocked for seconds in
            # collect() waiting on a wave, so a timed put drops the sentinel and
            # __iter__ then blocks on get() forever with _error never raised.
            # close() drains the queue, so this cannot deadlock the producer.
            self._q.put(self._DONE)

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is self._DONE:
                if self._error is not None:
                    raise self._error
                return
            yield item

    def close(self):
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except _queue.Empty:
                break
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# DataSource
# ---------------------------------------------------------------------------

class LegateDataSource(DataSourceBase):
    """psana2 DataSource whose BD work runs as Legate GPU tasks."""

    def __init__(self, *args, **kwargs):
        if not _LEGATE_AVAILABLE:
            raise RuntimeError(
                "LegateDataSource requires the legate_env environment.\n"
                "Activate it with:  source setup_legate_env.sh"
                "  (from the lcls2 checkout root)\n"
                "Then launch with:  PS_PARALLEL=legate legate --gpus 1 script.py")
        super().__init__(**kwargs)
        super()._setup_runnum_list()
        self.runnum_list_index = 0
        self.smd_fds = None
        self.smalldata_obj = self._setup_smalldata()
        self.setup_psplot_live()
        self._setup_run()
        super()._start_prometheus_client()
        self.logger = utils.get_logger(name=utils.get_class_name(self))

    def __del__(self):
        super()._close_opened_smd_files()
        super()._end_prometheus_client()

    def _setup_smalldata(self):
        # psana.smalldata only goes PARALLEL under PS_PARALLEL=mpi with a
        # multi-rank COMM_WORLD; with PS_PARALLEL=legate it is SERIAL, which is
        # what each Legate rank needs (SmallData needs psana's SRV ranks, which
        # Legate does not create).
        return SmallData(**self.smalldata_kwargs)

    def _get_configs(self):
        super()._close_opened_smd_files()
        self.smd_fds = np.array([os.open(f, os.O_RDONLY) for f in self.smd_files],
                                dtype=np.int32)
        self.smdr_man = SmdReaderManager(self.smd_fds, self.dsparms)
        return self.smdr_man.get_next_dgrams()

    def _setup_run(self):
        if self.runnum_list_index == len(self.runnum_list):
            return False
        runnum = self.runnum_list[self.runnum_list_index]
        self.runnum_list_index += 1
        super()._setup_run_files(runnum)
        super()._apply_detector_selection()
        configs = self._get_configs()
        self.dm = DgramManager(self.xtc_files, configs=configs,
                               config_consumers=[self.dsparms])
        self.dsparms.resolve_gpu_stream_ids()
        return True

    def _setup_beginruns(self):
        dgrams = self.smdr_man.get_next_dgrams()
        while dgrams is not None:
            if dgrams[0].service() == TransitionId.BeginRun:
                self.beginruns = dgrams
                return True
            dgrams = self.smdr_man.get_next_dgrams()
        return False

    def _start_run(self):
        if self._setup_beginruns():
            return True
        if self._setup_run():
            return self._setup_beginruns()
        return False

    def runs(self):
        while self._start_run():
            expt, runnum, ts = self._get_runinfo()
            yield LegateRun(expt, runnum, ts, self.dsparms, self.dm, self.smdr_man,
                            self._configs, self.beginruns)

    def is_mpi(self):
        return False


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

class LegateRun(RunSerial):
    """RunSerial whose GPU events come from Legate waves.

    Detector setup, calibration constants and the env store are RunSerial's.
    The GPU event iterator RunSerial would build (a GpuEventManager) is not
    created: the GPU work happens in Legate tasks instead.
    """

    def __init__(self, expt, runnum, ts, dsparms, dm, smdr_man, configs, beginrun_dgrams):
        self._retained = None
        if not dsparms.gpu_enabled:
            super().__init__(expt, runnum, ts, dsparms, dm, smdr_man, configs,
                             beginrun_dgrams)
            return
        # RunSerial.__init__ would build a GpuEventManager (reader, budget,
        # pinned D2H) on the coordinator's GPU for a pipeline that never runs
        # here.  Do RunSerial's setup without it.
        from psana.psexp.run import Run
        from psana.psexp.events import Events
        Run.__init__(self, expt, runnum, ts, dsparms, dm, smdr_man, beginrun_dgrams)
        self.configs = configs
        self._setup_envstore()
        self._setup_run_calibconst()
        self._evt_iter = Events(configs, dm, dsparms.max_retries, dsparms.use_smds,
                                self.shared_state, smdr_man=smdr_man)
        self._smd_iter = None
        self._ts_table = None

    def aggregate(self, name, begin_ts=None):
        """The GPU-merged result of an Aggregate-declared output, after the
        event loop: ``{field: LogicalStore (keys, *shape), "_touched":
        LogicalStore (keys + 1,)}``, every rank's contribution included.
        ``_touched[k]`` counts the GPUs that emitted key ``k``; the trailing
        element counts the GPUs that reported this step truncated.
        ``begin_ts`` selects a step (its BeginStep timestamp); None, the
        default, is the run-level record.  Wrap with
        ``cupynumeric.asarray(store)`` to stay on the device."""
        merged = getattr(self, "_aggregates", {})
        if (name, begin_ts) not in merged:
            raise KeyError(f"no GPU-merged aggregate {name!r} for scope {begin_ts}; "
                           f"declare it with psana.gpu.Aggregate and consume "
                           f"run.events() first")
        return merged[(name, begin_ts)]

    @staticmethod
    def _worker_emits_per_step(factory):
        """True when the worker class overrides end_step, so a per-step merged
        store set is worth allocating.  Conservative: unknown -> True."""
        from psana.gpu.gpu_task_worker import GpuTaskWorker
        own = getattr(factory, 'end_step', None)
        if own is None or not isinstance(factory, type):
            return True                      # not a plain class: assume it can
        return own is not GpuTaskWorker.end_step

    def _merge_aggregates(self, rt, lt, lg_types, ctx, n_points, token_part, status,
                          nid, n_ranks, step_emits=True):
        """Merge every GPU's DeviceAggregates into Legate stores, then deliver
        one final record per (output, scope, touched key) to the sink.

        Scopes: every step the run opened (``ctx.scope_begin_ts``, identical
        on every rank: it comes from the delivered transitions) plus the
        run-level scope.  Per (declared output, scope): one bd_aggregate
        launch over the fixed (P, 1) shape, each field and a (keys,) int64
        ``touched`` count as ADD reductions on the WHOLE store (broadcast to
        every point), the token read-write so the merge follows each point's
        last wave.  Every rank issues the same launches in the same order
        (control replication).

        Delivery: key k of every scope by rank k % n_ranks only, so each
        record reaches exactly one rank's sink, fully merged, final.  Flags
        mirror the host reducer: a step the run ended inside (at or after
        the cut) and the run-level record of a run that did not reach EndRun
        are truncated; everything else is complete.
        """
        from psana.gpu.gpu_aggregate import AggregateRecord
        self._aggregates = {}
        sink = self.dsparms.gpu_fn.aggregate_sink
        dtype_of = {np.dtype(n): getattr(lg_types, n) for n in
                    ("uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32",
                     "int64", "float32", "float64")}
        # Step scopes cost a full merged store set EACH -- for a detector-sized
        # declared output that is gigabytes per scope, zero-filled, and all of
        # it is wasted when the worker only emits at end_run (FlyBinCube does).
        # Only create them when the worker can emit per step, i.e. it overrides
        # end_step.  The gate must be STATIC: every rank has to issue the same
        # launches, and which scopes a given GPU actually emitted differs by
        # rank.  Undeterminable factory (a lambda, say) keeps the old
        # behaviour, so this can over-allocate but never under-allocate.
        step_ts = [int(b) for b in ctx.scope_begin_ts] if step_emits else []
        scopes = [(b, False) for b in step_ts] + [(None, True)]
        # Delivery is by key BLOCK, not by key: each rank maps one block of the
        # merged store and copies only that, instead of every rank copying the
        # whole cube to its host.  One block per rank, so every rank issues the
        # same number of inline mappings -- the same constraint tile_layout
        # obeys by making n_tasks a multiple of n_ranks.  The key dimension is
        # padded to n_ranks*key_block so the tiling is exact (ragged tilings are
        # avoided everywhere else here too); the padding keys are never touched
        # and stay zero.
        # PS_LEGATE_AGG_FOLD=1 selects the mailbox path (publish to own tile,
        # then fold by owner).  One block per POINT there, so the fold runs on
        # every GPU; the reduction path needs only as many blocks as there are
        # ranks to deliver.  Either way n_blocks is a multiple of n_ranks, so
        # every rank maps the same number of blocks.
        fold = bool(getattr(lt, "_AGG_FOLD", False)) and getattr(lt, "bd_agg_fold", None)
        n_blocks = n_points if fold else n_ranks
        self._agg_parts = {}
        for tag, name in enumerate(ctx.agg_names):
            agg = ctx.agg_layouts[name]
            layout = agg.layout()
            key_block = -(-agg.keys // n_blocks)        # ceil
            padded_keys = key_block * n_blocks
            for begin_ts, _run_level in scopes:
                stores, parts, pub, fold_in, shapes = {}, {}, {}, {}, {}
                for fname, (shape, dt) in layout.items():
                    lt_dt = dtype_of.get(np.dtype(dt))
                    if lt_dt is None:
                        raise TypeError(f"Aggregate {name!r}.{fname}: unsupported dtype {dt}")
                    shape = tuple(shape)
                    shapes[fname] = shape
                    if fold:
                        # Flattened 2-D so one tiling works for any row shape,
                        # as the wave output stores do.  W is one block's
                        # payload; see the mailbox comment in legate_tasks.
                        elems = max(1, int(np.prod(shape, dtype=np.int64)))
                        w = key_block * elems
                        src = rt.create_store(lt_dt, (n_points, padded_keys * elems))
                        rt.issue_fill(src, 0)
                        st = rt.create_store(lt_dt, (n_blocks, w))
                        rt.issue_fill(st, 0)
                        pub[fname] = src.partition_by_tiling(
                            tile_shape=(1, padded_keys * elems))
                        # Transposed, so the colour space is (n_blocks, 1) and
                        # point d gets its own block from every source.
                        fold_in[fname] = src.transpose((1, 0)).partition_by_tiling(
                            tile_shape=(w, n_points))
                        parts[fname] = st.partition_by_tiling(tile_shape=(1, w))
                    else:
                        st = rt.create_store(lt_dt, (padded_keys,) + shape)
                        rt.issue_fill(st, 0)
                        parts[fname] = st.partition_by_tiling(
                            tile_shape=(key_block,) + shape)
                    stores[fname] = st
                owned = list(range(nid, n_blocks, n_ranks))
                self._agg_parts[(name, begin_ts)] = (parts, key_block, agg.keys,
                                                     shapes, owned, bool(fold))
                # keys counters + one trailing "GPUs that reported this step
                # truncated" counter
                touched = rt.create_store(lg_types.int64, (agg.keys + 1,))
                rt.issue_fill(touched, 0)
                which = lt.bd_agg_publish if fold else lt.bd_aggregate
                task = rt.create_manual_task(which.library, which.task_id,
                                             launch_shape=(n_points, 1))
                fields = list(layout)
                for k in range(4):
                    if k < len(fields) and fold:
                        task.add_output(pub[fields[k]])
                    elif k < len(fields):
                        task.add_reduction(stores[fields[k]], lg_types.ReductionOpKind.ADD)
                    elif fold:
                        # Unused output slot of the fixed task signature.  It
                        # must still be a PARTITION whose colour shape has the
                        # same rank as the launch domain: a 1-D (1,) store
                        # tiled (1,) gives a 1-D colour against a 2-D launch
                        # and Legate rejects the whole launch with "the launch
                        # domain must be 1D if the color shape has a different
                        # number of dimensions".
                        dummy = rt.create_store(lg_types.int64, (n_points, 1))
                        rt.issue_fill(dummy, 0)
                        task.add_output(dummy.partition_by_tiling(tile_shape=(1, 1)))
                    else:
                        dummy = rt.create_store(lg_types.int64, (1,))
                        rt.issue_fill(dummy, 0)
                        task.add_reduction(dummy, lg_types.ReductionOpKind.ADD)
                task.add_reduction(touched, lg_types.ReductionOpKind.ADD)
                task.add_input(token_part)
                task.add_output(token_part)
                task.add_scalar_arg(tag, lg_types.int64)
                task.add_scalar_arg(-1 if begin_ts is None else begin_ts, lg_types.int64)
                task.execute()
                if fold:
                    # One fold launch per field: the fields have different
                    # dtypes, so they cannot share a store, and a per-field
                    # signature avoids four dummy stores per launch.
                    for fname in fields:
                        ft = rt.create_manual_task(lt.bd_agg_fold.library,
                                                   lt.bd_agg_fold.task_id,
                                                   launch_shape=(n_blocks, 1))
                        # Write-only destination: one fold writes each block,
                        # so it is an output only (see _bd_agg_fold_cpu).
                        ft.add_input(fold_in[fname])
                        ft.add_output(parts[fname])
                        ft.add_input(token_part)
                        ft.add_output(token_part)
                        ft.execute()
                self._aggregates[(name, begin_ts)] = dict(stores, _touched=touched)

        run_truncated = status != "complete"
        # Control replication still requires every rank to issue the same
        # NUMBER of inline mappings in the same order, but not the same ones:
        # collect() already maps only the tiles a rank owns (see the `if not
        # owns: continue` before tile() below), and that is a child of a
        # partition every rank built identically.  What diverged before was
        # st.slice(), which builds a fresh transform per rank -- so this maps
        # through the shared partition instead, one block per rank.  Each rank
        # now copies keys/n_ranks of the cube to its host rather than all of it.
        for name in ctx.agg_names:
            for begin_ts, run_level in scopes:
                merged = self._aggregates[(name, begin_ts)]
                (parts, key_block, n_keys, shapes,
                 owned, is_fold) = self._agg_parts[(name, begin_ts)]
                phys = merged["_touched"].get_physical_store()
                counts = np.asarray(phys.get_inline_allocation()).copy()
                del phys
                hit, trunc_gpus = counts[:-1], int(counts[-1])
                # Same rule as the host reducer: a step is truncated if any
                # stream (here: any GPU, OR-ed over its streams) said so; the
                # run-level record if the run did not reach EndRun.
                truncated = run_truncated if run_level else trunc_gpus > 0
                # This rank's blocks, mapped unconditionally so the count of
                # mappings matches on every rank even when a block is empty.
                for blk in owned:
                    block = {}
                    for fname, part in parts.items():
                        shape = shapes[fname]
                        # fold: merged is 2-D (n_blocks, W) -> colour (blk, 0).
                        # reduction: (padded_keys,)+shape -> colour (blk, 0...).
                        color = (blk, 0) if is_fold else (blk,) + (0,) * len(shape)
                        child = part.get_child_store(*color)
                        block[fname] = np.asarray(
                            child.get_physical_store().get_inline_allocation()
                        ).reshape((key_block,) + shape)
                    lo = blk * key_block
                    for local in range(key_block):
                        key = lo + local
                        if key >= n_keys or not hit[key]:
                            continue             # padding key, or never emitted
                        fields = {f: block[f][local].copy() for f in parts}
                        sink(AggregateRecord(name, ctx.run_instance, begin_ts, key,
                                             fields, complete=not truncated, seq=0,
                                             streams=("gpu-merged",), final=True,
                                             truncated=truncated))
                    del block

    def retain_outputs(self):
        """Keep every wave's output stores for whole-run analysis.

        Call before ``events()``.  Afterwards ``outputs()`` gives, per wave,
        the output stores the Legate tasks wrote plus which rows hold events,
        ready for ``cupynumeric.asarray(store)`` (wraps, no copy).

        Costs device memory for the whole run (stores are released with the
        run object).  Every rank holds the same logical stores; a whole-run
        cuPyNumeric reduction over them is one distributed operation, not a
        per-rank one.
        """
        self._retained = []

    def outputs(self):
        """List of per-wave records, run order::

            dict(stores={name: LogicalStore (padded, max_events*row_elems)},
                 row_shape={name: tuple}, valid=np.ndarray bool (padded, max_events),
                 timestamps=np.ndarray uint64 (padded, max_events), 0 where invalid)

        ``store.reshape``-free use: ``cn.asarray(store)[valid]`` -> (n, row_elems).
        """
        if self._retained is None:
            raise RuntimeError("call run.retain_outputs() before run.events()")
        return list(self._retained)

    def events(self):
        if not self.dsparms.gpu_enabled:
            yield from super().events()
            return
        it = self._events_gpu()
        try:
            yield from it
        finally:
            it.close()
            # Stateful workers were finalized inside _events_gpu on a normal
            # end; anything left (error, early close) is closed as failed.
            close_executors()

    # ------------------------------------------------------------------

    def _rank_identity(self):
        from legate.core import get_legate_runtime
        rt = get_legate_runtime()
        nid, n = int(rt.node_id), int(rt.node_count)
        want = os.environ.get("PS_LEGATE_RANKS")
        expect = int(want) if want else int(os.environ.get("SLURM_NTASKS", 1))
        if n == 1 and expect > 1:
            raise RuntimeError(
                f"LegateDataSource: expected {expect} Legate ranks "
                f"({'PS_LEGATE_RANKS' if want else 'SLURM_NTASKS'}) but Legion reports "
                "node_count=1, so every rank would yield every event.  Launch with "
                "--launcher mpirun (srun cannot bootstrap legate_env's OpenMPI), or "
                "set PS_LEGATE_RANKS=1 for a deliberate single-rank run.")
        return nid, n

    def _run_context(self):
        ds = self.dsparms
        ids_table = getattr(ds, "det_stream_ids_table", {})
        segments_table = getattr(ds, "det_stream_segments_table", {})
        streams = {name: sorted(ids_table.get(name) or segments_table.get(name, {}).keys())
                   for name in ds.gpu_detector_names}
        missing = [n for n, s in streams.items() if not s]
        if missing:
            raise RuntimeError(f"GPU detectors did not resolve to any stream ids: {missing}")
        from psana.gpu.gpu_task_worker import mint_run_instance
        return RunContext(configs=self.configs, dsparms=ds, runnum=self.runnum,
                          run_instance=mint_run_instance(self),
                          gpu_det_names=ds.gpu_detector_names,
                          streams_by_detector=streams, segments_table=segments_table)

    def _batches(self):
        """Yield one _Batch per EB batch, in order.

        Nothing is applied here (the SMD read-ahead thread runs this): each
        batch carries its own transitions, applied at delivery.  Step
        generations follow the branch's rule (gpu_plan.plan_packet): the
        EventBuilder ends a batch at BeginStep/EndRun, so a BeginStep trails
        every event of its batch and opens the NEXT batch's step.
        """
        from psana.gpu.gpu_batch import GpuBatchView
        from psana.psexp.event_manager import EventManager
        step, step_ts = 0, 0
        while True:
            try:
                batch_iter = next(self.smdr_man)
            except StopIteration:
                return
            while True:
                try:
                    batch_dict, gpu_batch_dict, _step = batch_iter.next_with_gpu()
                except StopIteration:
                    break
                smd_batch = batch_dict[0][0] if batch_dict and 0 in batch_dict else None
                envelopes, transitions, endrun = {}, [], False
                if smd_batch:
                    em = EventManager(smd_batch, self.configs, self.dm,
                                      self.dsparms.max_retries, self.dsparms.use_smds)
                    for envelope in em:
                        dgrams = envelope.dgrams
                        if not any(dgrams):
                            continue
                        svc = utils.first_service(dgrams)
                        ts = int(utils.first_timestamp(dgrams))
                        if not TransitionId.isEvent(svc):
                            transitions.append((ts, svc, dgrams))
                            endrun = endrun or svc == TransitionId.EndRun
                            continue
                        envelopes[ts] = envelope
                    if em.exit_id:
                        raise RuntimeError(f"EventManager exit {em.exit_id}")
                # Snapshot AFTER the CPU EventManager: it is what advances
                # dm's chunk ids at a chunk boundary.
                files = BatchFiles.snapshot(self.dm)
                views = [bytes(p) for p, _ in (gpu_batch_dict or {}).values()]
                if len(views) > 1:
                    raise RuntimeError("legate: expected one GPUBAT1 packet per EB batch, "
                                       f"got {len(views)}")
                vb = views[0] if views else b""
                events, has_work = [], False
                if vb:
                    gv = GpuBatchView(vb, validate=True)
                    has_work = gv.has_work
                    if has_work and len(vb) > PS_LEGATE_GPU_VIEW_BYTES:
                        raise ValueError(
                            f"GPUBAT1 batch is {len(vb)} bytes but "
                            f"PS_LEGATE_GPU_VIEW_BYTES={PS_LEGATE_GPU_VIEW_BYTES}; "
                            f"raise it to at least {len(vb)} (batch has "
                            f"{gv.header.n_events} events, {gv.header.n_desc} descriptors)")
                    events = [(int(e.batch_event_index), int(e.timestamp), int(e.n_desc) > 0)
                              for e in gv.iter_events()]
                gpu_ts = {ts for _i, ts, _g in events}
                # CPU-only L1s (in the smd batch but not in GPUBAT1) still
                # belong to this batch; deliver them with no GPU results.
                for ts in envelopes:
                    if ts not in gpu_ts:
                        events.append((None, ts, False))
                events.sort(key=lambda e: e[1])
                yield _Batch(vb if has_work else b"", envelopes, files, events,
                             transitions, step, has_work, step_ts)
                for ts, svc, _d in transitions:
                    if svc == TransitionId.BeginStep and ts > step_ts:
                        step, step_ts = step + 1, ts
                if endrun:
                    return

    def _binning_reader(self):
        """Per-event accessor for GpuTask(binning=...), resolved once.

        Called from dispatch() on the main thread, NOT from the read-ahead
        thread: an EnvStore-backed scan value is only correct once this wave's
        preceding transitions have been applied.
        """
        binning = getattr(self.dsparms.gpu_fn, "binning", None)
        if binning is None:
            return None
        if getattr(self, "_bin_reader", None) is None:
            from psana.gpu.gpu_binning import resolve_field
            self._bin_reader = resolve_field(self.Detector(binning.detector),
                                             binning.field)
        return self._bin_reader

    def _bins_for_batch(self, envelopes):
        """``{timestamp: bin}`` for one EB batch, or None when undeclared."""
        reader = self._binning_reader()
        if reader is None:
            return None
        from psana.gpu.gpu_binning import BinStats, bins_for_events
        events = [(ts, self._materialize_event(env)) for ts, env in envelopes.items()]
        bins, stats = bins_for_events(self.dsparms.gpu_fn.binning, reader, events)
        if getattr(self, "_bin_stats", None) is None:
            self._bin_stats = BinStats()
        self._bin_stats.add(stats)
        return bins

    def _envelope(self, batch, ts):
        from psana.gpu.gpu_events import _GpuOnlyDgram
        env = batch.envelopes.get(ts)
        if env is not None:
            return env
        # Exclusive GPU streams are absent from the CPU batch: synthesise the
        # L1 metadata from GPUBAT1, exactly as GpuEventManager does.  Such an
        # event never reached the binning reader and takes NO_BIN; it is
        # counted in dispatch (where every rank sees every batch), not here,
        # which runs only for the batches this rank owns.
        dgrams = [None] * len(self.configs)
        dgrams[0] = _GpuOnlyDgram(ts)
        return EventEnvelope(dgrams=dgrams)

    def _events_gpu(self):
        import cupy as cp
        import legate.core as lg_types
        from legate.core import get_legate_runtime, get_machine, uint8 as lg_uint8
        from legate.core._lib.mapping.mapping import TaskTarget
        from psana.gpu.context import GpuEventState
        from psana.psexp import legate_tasks as lt

        nid, n_ranks = self._rank_identity()
        rt = get_legate_runtime()
        n_gpu = max(1, get_machine().count(TaskTarget.GPU))
        window = int(os.environ.get("PS_LEGATE_WINDOW", "4"))
        timing = _timing_enabled()
        max_events_total = int(self.dsparms.max_events or 0)
        max_events = max(1, int(self.dsparms.batch_size or 1))

        ctx = self._run_context()
        set_run_context(ctx)
        self._endrun_seen = False
        M = PS_LEGATE_GPU_VIEW_BYTES

        def lg_type(dt):
            dt = np.dtype(dt)
            name = {"float32": "float32", "float64": "float64", "uint8": "uint8",
                    "uint16": "uint16", "uint32": "uint32", "uint64": "uint64",
                    "int8": "int8", "int16": "int16", "int32": "int32",
                    "int64": "int64", "bool": "bool_"}.get(dt.name)
            if name is None:
                raise TypeError(f"LegateDataSource: unsupported output dtype {dt}")
            return getattr(lg_types, name)

        schema = None
        stats = {"batches": 0, "waves": 0, "yielded": 0}
        stateful = bool(getattr(self.dsparms.gpu_fn, "stateful", False))
        # One fixed launch shape for the whole run: n_tasks points, each
        # always the same point index, so (with Legate's sharding of a fixed
        # launch domain) point p runs on the same GPU every wave.  A partial
        # final wave pads with empty rows rather than launching fewer points.
        n_tasks_run = tile_layout(window, n_gpu, n_ranks)[0]
        # The token (see legate_tasks._bd_gputask_gpu): (n_tasks, 1) int64,
        # read-write in every launch, tiled one element per point.  It chains
        # wave k+1's point p after wave k's point p, so every GPU processes
        # its waves in dispatch order -- what stateful step scopes need --
        # with no execution fence, and it bounds the wave registry.
        token = rt.create_store(lg_types.int64, (n_tasks_run, 1))
        rt.issue_fill(token, 0)
        token_part = token.partition_by_tiling(tile_shape=(1, 1))
        # Points of the fixed launch that run in THIS process: n_tasks is a
        # multiple of the rank count and each rank has the same number of
        # GPUs, so n_tasks / n_ranks.  Lets the wave registry release entries
        # once every local point has moved past them.
        ctx.points_here = max(1, n_tasks_run // n_ranks)
        # Aggregate-declared outputs (GpuTask(aggregate_outputs={name:
        # Aggregate(...)})): run-level records are merged on the GPUs.
        layouts = dict(getattr(self.dsparms.gpu_fn, "aggregate_layouts", None) or ())
        if layouts and stateful:
            ctx.agg_layouts = layouts
            ctx.agg_names = tuple(sorted(layouts))
            if any(len(a.fields) > 4 for a in layouts.values()):
                raise NotImplementedError("LegateDataSource: an Aggregate may declare at "
                                          "most 4 fields")
        wt = {"idx": 0, "dispatch_ms": 0.0, "smd_ms": 0.0, "t0": time.perf_counter()}

        def dispatch(batches):
            """One index launch over the GPU-bearing batches of a wave."""
            work = [b for b in batches if b.has_work]
            # Bins are computed HERE, not in _batches(): a scan value read
            # through the EnvStore (a delay stage, an encoder) reflects the
            # transitions applied so far, and _batches() runs on the SMD
            # read-ahead thread, up to 2*window batches before this wave's
            # transitions reach the env store -- which would bin against a
            # stale value AND race the main thread's _handle_transition.
            # By this point collect(pending) has delivered every transition
            # through the previous wave, and a wave never spans a step change
            # (see the flush below), so the env state is the one this wave's
            # events belong to -- matching what the MPI path computes after
            # _handle_steps.
            for b in work:
                b.bins = self._bins_for_batch(b.envelopes)
                # Count GPU-only events HERE, not in _envelope: dispatch runs
                # on every rank for every batch, so all four BinStats counts
                # are then global and comparable.  _envelope runs only for the
                # batches a rank owns, which made n_no_dgram per-rank and the
                # summary line a mix of the two scopes.
                if b.bins is not None:
                    stats_obj = getattr(self, "_bin_stats", None)
                    if stats_obj is not None:
                        stats_obj.n_no_dgram += sum(
                            1 for _e_idx, ts, _hg in b.events
                            if int(ts) not in b.envelopes)
            if not work:
                return _Wave(batches, {}, {}, None, 0, 1, 0, max_events)
            n_tasks = n_tasks_run
            btpt = max(1, -(-len(work) // n_tasks))
            padded = n_tasks * btpt
            t0 = time.perf_counter()
            wave_id = stats["waves"]
            register_wave(ctx, wave_id, WaveInfo(
                files={i: b.files for i, b in enumerate(work)},
                steps={i: (b.step, b.step_ts) for i, b in enumerate(work)},
                select={i: tuple(ts for _e, ts, g in b.events if g)
                        for i, b in enumerate(work)},
                # `is not None`, not truthiness: an empty map means "declared, but
                # this batch had no CPU events", which must stay distinguishable
                # from "no binning declared" or a worker falls back to its test
                # bins and accumulates real data into arbitrary ones.
                bins={i: b.bins for i, b in enumerate(work)
                      if b.bins is not None}))
            # No step fence: the token chain orders every point's waves.
            view_store = rt.create_store(lg_uint8, (padded, M))
            phys = view_store.get_physical_store()
            alloc = phys.get_inline_allocation()
            view_np = np.asarray(alloc).reshape(padded, M)
            view_np[:] = 0
            for i, b in enumerate(work):
                v = np.frombuffer(b.view_bytes, dtype=np.uint8)
                view_np[i, :len(v)] = v
            del view_np, alloc, phys
            names = list(schema)
            stores, parts = {}, {}
            task = rt.create_manual_task(lt.bd_gputask.library, lt.bd_gputask.task_id,
                                         launch_shape=(n_tasks, 1))
            # No set_concurrent(True) here, deliberately.  Concurrent launch
            # asks Legion to co-schedule every point; it is required only when
            # points block on one another, and these never do -- no NCCL, no
            # IPC, no barrier, and RequestedConstants is per-executor.  Index
            # launch points already run in parallel without it, an A/B measured
            # no effect either way, and it is slated for removal in Legion.
            # Do not add it back.
            task.add_input(view_store.partition_by_tiling(tile_shape=(btpt, M)))
            task.add_input(token_part)
            for k in range(MAX_OUTPUTS):
                if k < len(names):
                    row_shape, dt = schema[names[k]]
                    elems = int(np.prod(row_shape, dtype=np.int64)) or 1
                    st = rt.create_store(lg_type(dt), (padded, max_events * elems))
                    stores[names[k]] = st
                else:
                    st = rt.create_store(lg_uint8, (padded, 1))   # unused slot
                part = st.partition_by_tiling(tile_shape=(btpt, st.extents[1]))
                if k < len(names):
                    parts[names[k]] = part
                task.add_output(part)
            task.add_output(token_part)
            task.add_scalar_arg(wave_id, lg_types.int64)
            # Passed, not read from the run context inside the task: launches
            # are asynchronous, so by the time this wave's task runs the
            # coordinator may have bumped the counter for a later wave, and the
            # task would then refresh to constants its own events never used.
            task.add_scalar_arg(int(ctx.constants_generation), lg_types.int64)
            task.execute()
            if timing:
                wt["dispatch_ms"] = (time.perf_counter() - t0) * 1000
            stats["waves"] += 1
            # map batch -> its row in the work list
            wave = _Wave(batches, stores, parts, view_store, n_tasks, btpt, padded,
                         max_events)
            wave.row_of = {id(b): i for i, b in enumerate(work)}
            wave.wave_id = wave_id
            if self._retained is not None:
                valid = np.zeros((padded, max_events), dtype=bool)
                tss = np.zeros((padded, max_events), dtype=np.uint64)
                for i, b in enumerate(work):
                    for e_idx, ts, g in b.events:
                        if g and e_idx is not None:
                            valid[i, e_idx] = True
                            tss[i, e_idx] = ts
                self._retained.append(dict(
                    stores=dict(stores), valid=valid, timestamps=tss,
                    row_shape={n: tuple(schema[n][0]) for n in names}))
            return wave

        def collect(wave):
            """Deliver a dispatched wave in batch order.

            Every rank applies every batch's transitions (they mutate the env
            store, which control replication keeps identical across ranks), but
            yields only the L1 events of the batches whose tile it owns.
            Transitions are interleaved with events by timestamp, as
            GpuEventManager orders them.
            """
            if wave is None:
                return
            # Drop registry entries no task in this process can still need
            # (see legate_tasks.release_started_waves).
            lt.release_started_waves(ctx)
            names = list(schema) if schema else []
            tiles = {}
            mat = [0.0]
            row_of = getattr(wave, "row_of", {})
            mine = set()
            if wave.n_tasks:
                n_work = len(row_of)
                mine = set(owned_rows(n_work, wave.n_tasks, wave.btpt, nid, n_ranks))
            # Rows of batches with no GPU work go to a rank by the same
            # round-robin rule over their position in the wave, so CPU-only
            # events are delivered exactly once too.
            cpu_only_rank = {}
            k = 0
            for b in wave.batches:
                if id(b) not in row_of:
                    cpu_only_rank[id(b)] = k % n_ranks
                    k += 1

            def tile(name, t):
                key = (name, t)
                if key not in tiles:
                    t0 = time.perf_counter()
                    row_shape, _dt = schema[name]
                    flat = cp.asarray(wave.parts[name].get_child_store(t, 0))
                    tiles[key] = flat.reshape((flat.shape[0], wave.max_events)
                                              + tuple(row_shape))
                    mat[0] += time.perf_counter() - t0
                return tiles[key]

            n_here = 0
            for b in wave.batches:
                row = row_of.get(id(b))
                owns = (row in mine) if row is not None else (cpu_only_rank[id(b)] == nid)
                trans = list(b.transitions)
                ti = 0
                for e_idx, ts, has_gpu in b.events:
                    while ti < len(trans) and trans[ti][0] < ts:
                        yield ("transition", trans[ti][2])
                        ti += 1
                    if not owns:
                        continue
                    results = {}
                    if has_gpu and row is not None:
                        t, local = divmod(row, wave.btpt)
                        results = {name: tile(name, t)[local, e_idx] for name in names}
                    state = GpuEventState(gpu_results=results,
                                          detector_names=ctx.gpu_det_names)
                    env = self._envelope(b, ts)
                    n_here += 1
                    yield ("event", EventEnvelope(dgrams=env.dgrams, gpu_state=state))
                while ti < len(trans):
                    yield ("transition", trans[ti][2])
                    ti += 1
            stats["yielded"] += n_here
            if timing:
                print(f"[legate-timing] wave={wt['idx']:3d}"
                      f"  smd={wt['smd_ms']:7.1f}ms"
                      f"  dispatch={wt['dispatch_ms']:7.1f}ms"
                      f"  materialise={mat[0] * 1000:7.1f}ms"
                      f"  n_evts={n_here:4d}  n_batches={len(wave.batches):2d}",
                      file=sys.stderr, flush=True)
                wt["idx"] += 1

        prefetch = []

        def stream():
            src = self._batches()
            if not _PREFETCH_SMD:
                yield from src
                return
            pf = _SmdPrefetcher(src, maxsize=2 * window)
            prefetch.append(pf)
            try:
                yield from pf
            finally:
                pf.close()

        pending, current = None, []
        n_taken = 0
        try:
            for b in stream():
                stats["batches"] += 1
                if max_events_total:
                    room = max_events_total - n_taken
                    if room <= 0:
                        ctx.cut = True
                        break
                    if len(b.events) > room:
                        b.events = b.events[:room]
                        ctx.cut = True
                    n_taken += len(b.events)
                # The coordinator's ordered scope list (index == position),
                # grown from delivered batches, not from read-ahead.
                while len(ctx.scope_begin_ts) <= b.step:
                    ctx.scope_begin_ts.append(int(b.step_ts))
                if b.has_work and schema is None:
                    schema = probe_publications(
                        b.view_bytes, b.files, [ts for _i, ts, g in b.events if g],
                        step=(b.step, b.step_ts))
                    if len(schema) > MAX_OUTPUTS:
                        raise NotImplementedError(
                            f"LegateDataSource supports up to {MAX_OUTPUTS} GpuTask "
                            f"outputs; this task publishes {len(schema)}: {sorted(schema)}")
                    ctx.output_schema = schema
                if b.has_work:
                    from psana.gpu.gpu_batch import GpuBatchView
                    n_ev = GpuBatchView(b.view_bytes, validate=False).header.n_events
                    if n_ev > max_events:
                        raise RuntimeError(
                            f"legate: batch has {n_ev} events > batch_size={max_events}")
                # A wave never spans a step change: flush before the new step.
                if current and b.step != current[-1].step:
                    yield from self._deliver(collect(pending))
                    pending = dispatch(current)
                    current = []
                current.append(b)
                if sum(1 for x in current if x.has_work) >= window:
                    if timing:
                        wt["smd_ms"] = (time.perf_counter() - wt["t0"]) * 1000
                    yield from self._deliver(collect(pending))
                    pending = dispatch(current)
                    current = []
                    if timing:
                        wt["t0"] = time.perf_counter()
                if max_events_total and n_taken >= max_events_total:
                    break
        finally:
            if prefetch:
                prefetch[0].close()
        yield from self._deliver(collect(pending))
        if current:
            yield from self._deliver(collect(dispatch(current)))
        # Every task of every wave must finish before the executors are
        # finalized or closed on this thread (stateful end hooks), and before
        # the wave registry is cleared.
        rt.issue_execution_fence(block=True)
        release_waves_through(ctx, stats["waves"])
        if stateful:
            status = "complete" if (self._endrun_seen and not ctx.cut) else "incomplete"
            finish_executors(status)
            if ctx.agg_layouts:
                try:
                    self._merge_aggregates(
                        rt, lt, lg_types, ctx, n_tasks_run, token_part, status,
                        nid, n_ranks,
                        step_emits=self._worker_emits_per_step(
                            self.dsparms.gpu_fn.factory))
                finally:
                    # The merge launches are asynchronous: wait for them
                    # before dropping the accumulators they read.
                    rt.issue_execution_fence(block=True)
                    unmerged = []
                    for dev in list(lt._pending_aggregates):
                        acc = lt.take_pending_aggregates(dev)
                        if acc is not None:
                            # Free first: this is a finally, and a leftover must
                            # not turn cleanup into a leak.
                            left = lt.unmerged_scopes(acc)
                            acc.free()
                            unmerged += [f"dev{dev}:{s}" for s in left]
                    # Every scope the merge consumed was popped, so a leftover
                    # means a GPU's contribution never reached the merged store
                    # -- a short result, which must not pass quietly.  Only an
                    # error for a run that completed: a failed run legitimately
                    # leaves scopes whose merge was never launched.
                    if unmerged and status == "complete":
                        raise RuntimeError(
                            "declared aggregate scopes were never merged: "
                            + ", ".join(unmerged)
                            + "; the delivered result is missing their contribution")
        bstats = getattr(self, "_bin_stats", None)
        # Every count comes from dispatch, which runs identically on every
        # rank, so these are global totals and the same on all of them: print
        # once rather than n_ranks identical lines that must not be summed.
        if bstats is not None and bstats.n_no_bin and nid == 0:
            print(f"[gpu-binning] {bstats}", file=sys.stderr, flush=True)
        print(f"[legate] rank {nid}/{n_ranks} summary: batches_seen={stats['batches']}"
              f"  waves={stats['waves']}  events_yielded={stats['yielded']}",
              file=sys.stderr, flush=True)

    def _deliver(self, items):
        """Apply transitions to the env store; materialise events.

        Delivered step controls are recorded for stateful finalization, as
        GpuEventManager does (TaskWorkers.note_step_entered/ended): a step
        whose BeginStep reached the user is eligible even with no events.
        """
        from psana.psexp import legate_tasks as lt
        for kind, payload in items:
            if kind == "transition":
                self._handle_transition(payload)
                svc = utils.first_service(payload)
                ts = int(utils.first_timestamp(payload))
                ctx = lt._run_ctx
                if svc == TransitionId.EndRun:
                    self._endrun_seen = True
                elif ctx is not None and svc in (TransitionId.BeginStep, TransitionId.EndStep):
                    scopes = ctx.scope_begin_ts
                    if svc == TransitionId.BeginStep:
                        hit = [k for k, b in enumerate(scopes) if b == ts]
                        if hit:
                            ctx.entered = max(ctx.entered or 0, hit[-1])
                    else:
                        hit = [k for k, b in enumerate(scopes) if b <= ts]
                        if hit:
                            ctx.ended = max(ctx.ended or 0, hit[-1])
            else:
                yield self._materialize_event(payload)
