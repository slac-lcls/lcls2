"""CPU tests for declared aggregates (psana.gpu.Aggregate) and the Legate
device-emit routing; no GPU, no Legate."""
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

from psana.gpu import Aggregate, GpuTask, GpuTaskWorker
from psana.gpu.gpu_aggregate import declared_layouts, normalise_aggregate_outputs
from psana.gpu.gpu_task_worker import WorkerContext


class _W(GpuTaskWorker):
    def process(self, batch, stream):
        pass


def test_aggregate_normalises_shape_and_dtype():
    a = Aggregate(keys=8, fields={'sums': ((2, 3), 'u8', 'sum'), 'counts': (1, np.uint64, 'sum')})
    assert a.keys == 8
    lay = a.layout()
    assert lay['sums'] == ((2, 3), np.dtype(np.uint64))
    assert lay['counts'] == ((1,), np.dtype(np.uint64))
    assert a.ops() == {'sums': 'sum', 'counts': 'sum'}


@pytest.mark.parametrize("bad", [dict(keys=0, fields={'x': ((1,), 'u8', 'sum')}),
                                 dict(keys=2, fields={}),
                                 dict(keys=2, fields={'x': ((0,), 'u8', 'sum')}),
                                 dict(keys=2, fields={'x': ('u8', 'sum')}),
                                 dict(keys=True, fields={'x': ((1,), 'u8', 'sum')})])
def test_aggregate_rejects_bad_declarations(bad):
    with pytest.raises(ValueError):
        Aggregate(**bad)


def test_normalise_reduces_declared_to_ops_and_keeps_plain_form():
    outs = {'cube': Aggregate(keys=4, fields={'s': ((2,), 'u8', 'sum')}), 'plain': {'x': 'sum'}}
    assert normalise_aggregate_outputs(outs) == (('cube', (('s', 'sum'),)), ('plain', (('x', 'sum'),)))
    assert set(declared_layouts(outs)) == {'cube'}


def test_unsupported_op_in_declared_output_rejected():
    with pytest.raises(ValueError, match="unsupported op"):
        normalise_aggregate_outputs({'c': Aggregate(keys=2, fields={'s': ((1,), 'u8', 'max')})})


def test_gputask_keeps_layouts_and_ops():
    t = GpuTask(factory=_W, inputs=['j.raw'], aggregate_sink=lambda r: None,
                aggregate_outputs={'cube': Aggregate(keys=3, fields={'s': ((2,), 'u8', 'sum')})})
    assert t.aggregate_outputs == (('cube', (('s', 'sum'),)),)
    assert dict(t.aggregate_layouts)['cube'].keys == 3
    t2 = GpuTask(factory=_W, inputs=['j.raw'], aggregate_sink=lambda r: None,
                 aggregate_outputs={'cube': {'s': 'sum'}})
    assert t2.aggregate_layouts == ()


class _Reducer:
    def __init__(self):
        self.added = []

    def add(self, name, ri, begin_ts, key, host, stream):
        self.added.append((name, begin_ts, key))


def _ctx():
    return WorkerContext("ri", 0, None, {}, reducer=_Reducer())


def test_emit_without_device_hook_goes_to_host_reducer():
    ctx = _ctx()
    ctx._hook = 'end_run'
    ctx.emit('cube', key=1, s=np.zeros(2))
    assert ctx._reducer.added == [('cube', None, 1)]


def test_device_hook_sees_run_and_step_records_with_scope():
    ctx = _ctx()
    took = []

    def hook(name, key, fields, stream_index, begin_ts):
        took.append((name, key, begin_ts))
        return name == 'cube'
    ctx._device_emit = hook
    ctx._hook = 'end_run'
    ctx.emit('cube', key=1, s=np.zeros(2))          # taken, run level
    ctx.emit('other', key=2, s=np.zeros(2))         # declined -> host
    ctx._hook = 'end_step'
    ctx.step_scope = types.SimpleNamespace(begin_ts=77)
    ctx.emit('cube', key=3, s=np.zeros(2))          # taken, step level
    assert took == [('cube', 1, None), ('other', 2, None), ('cube', 3, 77)]
    assert ctx._reducer.added == [('other', None, 2)]


def test_step_completion_reaches_device_backend():
    from psana.gpu.gpu_task_worker import TaskWorkers

    class W(GpuTaskWorker):
        def process(self, batch, stream):
            pass

        def end_step(self, ctx, stream):
            pass
    seen = []
    ctx = WorkerContext("ri", 0, None, {}, reducer=None)
    ctx._device_scope_done = lambda b, t: seen.append((b, t))
    tw = TaskWorkers.__new__(TaskWorkers)
    tw._contexts, tw._instances, tw._reducer = [ctx], [W()], None
    scope = types.SimpleNamespace(begin_ts=5, index=1)
    tw._step(0, 'begin_step', scope, None)
    tw._step(0, 'end_step', scope, None, truncated=True)
    assert seen == [(5, True)]


def _fake_cupy(monkeypatch):
    """numpy standing in for cupy, including the stream sync DeviceAggregates.emit
    does after queueing its add (legate_tasks: a later end_step that reuses the
    worker's bank must not race it)."""
    fake = types.ModuleType("cupy")
    fake.zeros = np.zeros
    fake.asarray = np.asarray
    fake.asnumpy = np.asarray
    stream = types.SimpleNamespace(synchronize=lambda: None)
    fake.cuda = types.SimpleNamespace(
        get_current_stream=lambda: stream,
        Device=lambda *a: types.SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)


def test_device_aggregates_accumulate_per_scope_and_validate(monkeypatch):
    _fake_cupy(monkeypatch)
    from psana.psexp.legate_tasks import DeviceAggregates
    agg = DeviceAggregates({'cube': Aggregate(keys=3, fields={'s': ((2,), 'u8', 'sum')})})
    assert agg.emit('cube', 1, {'s': np.array([1, 2], np.uint64)}, 0, None)
    assert agg.emit('cube', 1, {'s': np.array([10, 20], np.uint64)}, 1, None)
    assert agg.emit('cube', 2, {'s': np.array([5, 5], np.uint64)}, 0, 77)
    assert not agg.emit('other', 0, {'s': np.zeros(2)}, 0, None)
    np.testing.assert_array_equal(agg.acc[('cube', None)]['s'][1], [11, 22])
    np.testing.assert_array_equal(agg.acc[('cube', 77)]['s'][2], [5, 5])
    assert agg.touched[('cube', None)] == {1} and agg.touched[('cube', 77)] == {2}
    assert sorted(agg.scopes('cube'), key=lambda b: -1 if b is None else b) == [None, 77]
    agg.scope_done(77, False); agg.scope_done(77, True); agg.scope_done(88, False)
    assert agg.step_truncated == {77: True, 88: False}
    with pytest.raises(ValueError, match="outside"):
        agg.emit('cube', 3, {'s': np.zeros(2)}, 0, None)
    with pytest.raises(ValueError, match="differ"):
        agg.emit('cube', 0, {'t': np.zeros(2)}, 0, None)
    with pytest.raises(ValueError, match="shape"):
        agg.emit('cube', 0, {'s': np.zeros(3)}, 0, None)


def test_pending_aggregates_are_handed_over_once(monkeypatch):
    """take_pending_aggregates is the end-of-run cleanup handover.

    NB this covers the helper only.  bd_aggregate does NOT call it -- it takes
    its own scope out of DeviceAggregates.acc, which
    test_bd_aggregate_consumes_each_scope_once covers.
    """
    _fake_cupy(monkeypatch)
    from psana.psexp import legate_tasks as lt
    monkeypatch.setitem(lt._pending_aggregates, 0, "acc-dev0")
    assert lt.take_pending_aggregates(0) == "acc-dev0"
    assert lt.take_pending_aggregates(0) is None


def test_bd_aggregate_consumes_each_scope_once(monkeypatch):
    """The adds are not idempotent, so a scope must be taken, not peeked at.

    Before the fix bd_aggregate used acc.get(), so a second point landing on
    the same GPU added that GPU's contribution twice.
    """
    _fake_cupy(monkeypatch)
    from psana.psexp import legate_tasks as lt

    agg = lt.DeviceAggregates({'cube': Aggregate(
        keys=4, fields={'s': ((2,), np.uint64, 'sum')})})
    agg.emit('cube', 1, {'s': np.ones(2, dtype=np.uint64)}, 0, None)
    assert ('cube', None) in agg.acc

    # What _bd_aggregate_gpu now does to claim a scope.
    with lt._pending_lock:
        first_acc = agg.acc.pop(('cube', None), None)
        first_keys = agg.touched.pop(('cube', None), ())
    assert first_acc is not None and set(first_keys) == {1}

    # A second consumer of the same (output, scope) finds nothing to add.
    with lt._pending_lock:
        second_acc = agg.acc.pop(('cube', None), None)
        second_keys = agg.touched.pop(('cube', None), ())
    assert second_acc is None and tuple(second_keys) == ()


def test_one_point_per_gpu_is_enforced():
    """Two points on one device breaks the per-GPU wave ordering, the
    per-device aggregate merge and owned_rows, so it must raise rather than
    quietly produce wrong sums."""
    from psana.psexp import legate_tasks as lt

    ctx = SimpleNamespace(waves={}, started={}, point_device={},
                          _waves_lock=threading.Lock())
    lt.note_wave_started(ctx, 0, 0, dev=0)
    lt.note_wave_started(ctx, 1, 0, dev=1)
    lt.note_wave_started(ctx, 0, 1, dev=0)          # same point, same device: fine
    assert ctx.started == {0: 1, 1: 0}

    with pytest.raises(RuntimeError, match="one point per GPU"):
        lt.note_wave_started(ctx, 2, 0, dev=0)      # second point on device 0

    ctx2 = SimpleNamespace(waves={}, started={}, point_device={},
                           _waves_lock=threading.Lock())
    lt.note_wave_started(ctx2, 0, 0, dev=0)
    with pytest.raises(RuntimeError, match="one point per GPU"):
        lt.note_wave_started(ctx2, 0, 1, dev=1)     # same point, moved device


def test_note_wave_started_without_device_still_tracks_waves():
    """dev is optional: the CPU variant and the tests call it without one."""
    from psana.psexp import legate_tasks as lt

    ctx = SimpleNamespace(waves={}, started={}, point_device={},
                          _waves_lock=threading.Lock())
    lt.note_wave_started(ctx, 0, 3)
    lt.note_wave_started(ctx, 0, 1)                 # not a regression
    assert ctx.started == {0: 3} and ctx.point_device == {}


# ---------------------------------------------------------------------------
# LegateRun._merge_aggregates: the launches it issues and the records it
# delivers.  Legate is faked: the real ADD happens in bd_aggregate's GPU body,
# so the fake runtime lets a test seed the merged `touched` counts the GPUs
# would have deposited and then checks the delivery rules around them.
# ---------------------------------------------------------------------------

class _FakeTiling:
    """Tiling of a store along key blocks, as partition_by_tiling gives.

    get_child_store(b, 0...) returns block b -- the point of the delivery
    change is that each rank maps ONLY its own block, so the test has to be
    able to tell which block was asked for.
    """

    def __init__(self, store, tile_shape):
        self.store, self.tile_shape = store, tuple(tile_shape)
        self.requested = []

    def get_child_store(self, *color):
        blk = int(color[0])
        assert all(c == 0 for c in color[1:]), f"unexpected color {color}"
        self.requested.append(blk)
        n = self.tile_shape[0]
        sub = self.store.array[blk * n:(blk + 1) * n]
        return _FakeStore(self.store.dtype, sub.shape, sub)


class _FakeStore:
    def __init__(self, dtype, shape, array):
        self.dtype, self.extents, self.array = dtype, tuple(shape), array
        self.tilings = []

    def get_physical_store(self):
        return types.SimpleNamespace(get_inline_allocation=lambda: self.array)

    def partition_by_tiling(self, tile_shape):
        part = _FakeTiling(self, tile_shape)
        self.tilings.append(part)
        # Colour space must equal the launch shape of the task that uses it;
        # record it so a test can check that rather than trust the arithmetic.
        part.colors = tuple(e // t for e, t in zip(self.extents, part.tile_shape))
        return part

    def transpose(self, axes):
        t = _FakeStore(self.dtype, tuple(self.extents[a] for a in axes),
                       self.array.transpose(axes))
        t.transposed_from = self
        return t

    def slice(self, dim, sl):
        assert dim == 0
        sub = self.array[sl]
        return _FakeStore(self.dtype, sub.shape, sub)


class _FakeTask:
    def __init__(self, launch_shape):
        self.launch_shape = launch_shape
        self.reductions, self.inputs, self.outputs, self.scalars = [], [], [], []
        self.executed = False

    def add_reduction(self, store, op):
        self.reductions.append((store, op))

    def add_input(self, part):
        self.inputs.append(part)

    def add_output(self, part):
        self.outputs.append(part)

    def add_scalar_arg(self, value, dtype):
        self.scalars.append(value)

    def execute(self):
        self.executed = True


class _FakeRuntime:
    """``seed(array, shape)`` stands in for what the GPU points ADD into a
    store; issue_fill is a no-op here so seeded values survive."""

    def __init__(self, seed=None):
        self.tasks, self.fills, self._seed = [], [], seed

    def create_store(self, dtype, shape):
        arr = np.zeros(shape, dtype=np.dtype(dtype))
        if self._seed is not None:
            self._seed(arr, tuple(shape))
        return _FakeStore(np.dtype(dtype), shape, arr)

    def issue_fill(self, store, value):
        self.fills.append(value)

    def create_manual_task(self, library, task_id, launch_shape):
        task = _FakeTask(launch_shape)
        task.task_id = task_id          # which task was launched, for the fold tests
        self.tasks.append(task)
        return task


_LG = types.SimpleNamespace(
    ReductionOpKind=types.SimpleNamespace(ADD="ADD"),
    **{n: np.dtype(n) for n in ("uint8", "uint16", "uint32", "uint64", "int8",
                                "int16", "int32", "int64", "float32", "float64")})
_LT = types.SimpleNamespace(bd_aggregate=types.SimpleNamespace(library="lib", task_id=7))

_CUBE = Aggregate(keys=4, fields={'sums': ((2,), 'u8', 'sum'),
                                  'counts': ((1,), 'u8', 'sum')})


def _merge(seed, status="complete", nid=0, n_ranks=1, scope_begin_ts=(0, 100, 200),
           step_emits=True):
    """Run LegateRun._merge_aggregates against the fakes; return (run, rt, records)."""
    from psana.psexp.legate_ds import LegateRun
    run = LegateRun.__new__(LegateRun)
    records = []
    run.dsparms = types.SimpleNamespace(
        gpu_fn=types.SimpleNamespace(aggregate_sink=records.append))
    ctx = types.SimpleNamespace(scope_begin_ts=list(scope_begin_ts), agg_names=('cube',),
                                agg_layouts={'cube': _CUBE}, run_instance="ri")
    rt = _FakeRuntime(seed)
    run._merge_aggregates(rt, _LT, _LG, ctx, 2, "token-part", status, nid, n_ranks,
                          step_emits=step_emits)
    return run, rt, records


def test_merge_launches_one_task_per_output_and_scope():
    _run, rt, _records = _merge(seed=None)
    # 3 step scopes (scope_begin_ts) + the run-level scope
    assert len(rt.tasks) == 4
    assert [t.scalars for t in rt.tasks] == [[0, 0], [0, 100], [0, 200], [0, -1]]
    for task in rt.tasks:
        assert task.executed and task.launch_shape == (2, 1)
        # 2 declared fields + 2 unused slots + touched, all ADD
        assert len(task.reductions) == 5
        assert {op for _st, op in task.reductions} == {"ADD"}
        # the token, read-write, so the merge follows each point's last wave
        assert task.inputs == ["token-part"] and task.outputs == ["token-part"]


def test_merge_exposes_every_scope_through_run_aggregate():
    run, _rt, _records = _merge(seed=None)
    for begin_ts in (0, 100, 200, None):
        merged = run.aggregate('cube', begin_ts)
        assert set(merged) == {'sums', 'counts', '_touched'}
        assert merged['sums'].extents == (4, 2)
        # keys + 1: the trailing element counts GPUs reporting the step truncated
        assert merged['_touched'].extents == (5,)
    with pytest.raises(KeyError, match="no GPU-merged aggregate"):
        run.aggregate('cube', 999)
    with pytest.raises(KeyError):
        run.aggregate('nosuch', None)


def _seed_touched(hit_keys, trunc_gpus=0):
    """Seed the (keys+1,) touched store as the GPU points would have."""
    def seed(arr, shape):
        if shape == (_CUBE.keys + 1,):
            for k in hit_keys:
                arr[k] = 1
            arr[-1] = trunc_gpus
    return seed


def test_merge_delivers_each_touched_key_to_exactly_one_rank():
    """The invariant: every touched key reaches exactly one rank's sink, once
    per scope.  Delivery is by contiguous key BLOCK (rank nid owns block nid),
    not round-robin, so that a rank can map just its own block of the merged
    store instead of the whole cube."""
    hit = (0, 1, 2)
    seen = {}
    for nid in (0, 1):
        _run, _rt, records = _merge(_seed_touched(hit), nid=nid, n_ranks=2)
        seen[nid] = [(r.begin_ts, r.key) for r in records]
    # keys=4, n_ranks=2 -> block 0 is keys {0,1}, block 1 is keys {2,3}
    assert seen[0] == [(0, 0), (0, 1), (100, 0), (100, 1), (200, 0), (200, 1),
                       (None, 0), (None, 1)]
    assert seen[1] == [(0, 2), (100, 2), (200, 2), (None, 2)]
    both = seen[0] + seen[1]
    assert len(both) == len(set(both)) == 4 * len(hit)      # no key twice, none lost


def test_merge_maps_only_this_ranks_block_of_the_cube():
    """The point of the change: a rank inline-maps one block, not every touched
    row of the whole store.  Before, every rank copied the entire cube to its
    host and then dropped the keys it did not deliver."""
    for nid in (0, 1):
        run, rt, _records = _merge(_seed_touched((0, 1, 2)), nid=nid, n_ranks=2)
        asked = []
        for (_name, _scope), entry in run._agg_parts.items():
            parts = entry[0]
            for part in parts.values():
                asked.extend(part.requested)
        assert asked, "no block was mapped"
        # Only this rank's block, and one mapping per field per (output, scope)
        # -- the same count on every rank, which control replication needs.
        assert set(asked) == {nid}


def _merge_fold(seed, nid=0, n_ranks=1, n_points=2):
    """_merge_aggregates with PS_LEGATE_AGG_FOLD selected (mailbox path)."""
    from psana.psexp.legate_ds import LegateRun
    lt = types.SimpleNamespace(
        bd_aggregate=types.SimpleNamespace(library="lib", task_id=7),
        bd_agg_publish=types.SimpleNamespace(library="lib", task_id=8),
        bd_agg_fold=types.SimpleNamespace(library="lib", task_id=9),
        _AGG_FOLD=True)
    run = LegateRun.__new__(LegateRun)
    records = []
    run.dsparms = types.SimpleNamespace(
        gpu_fn=types.SimpleNamespace(aggregate_sink=records.append))
    ctx = types.SimpleNamespace(scope_begin_ts=[0], agg_names=('cube',),
                                agg_layouts={'cube': _CUBE}, run_instance="ri")
    rt = _FakeRuntime(seed)
    run._merge_aggregates(rt, lt, _LG, ctx, n_points, "token-part", "complete",
                          nid, n_ranks, step_emits=False)
    return run, rt, records


def test_fold_path_issues_publish_then_one_fold_per_field():
    """The mailbox path: one publish launch per (output, scope), then one fold
    launch per field, because fields differ in dtype and cannot share a store."""
    _run, rt, _records = _merge_fold(_seed_touched(()), n_points=2)
    ids = [t.task_id if hasattr(t, "task_id") else None for t in rt.tasks]
    # run-level scope only (step_emits=False): publish(8) then fold(9) x 2 fields
    assert [t.launch_shape for t in rt.tasks] == [(2, 1), (2, 1), (2, 1)]
    assert ids == [8, 9, 9]
    pub = rt.tasks[0]
    assert pub.reductions and not any(r[0] is None for r in pub.reductions)
    # publish WRITES its tile; nothing is reduced except `touched`
    assert len(pub.reductions) == 1, "only touched should be an ADD reduction"
    assert len(pub.outputs) >= 4


def test_fold_input_is_a_transposed_tiling_matching_the_launch_shape():
    """The transpose is what makes point d see its own key block from every
    source while keeping the colour space equal to the launch shape -- the
    constraint that the wave launches obey too."""
    _run, rt, _records = _merge_fold(_seed_touched(()), n_points=2)
    fold = rt.tasks[1]
    src_part = fold.inputs[0]
    assert getattr(src_part.store, "transposed_from", None) is not None, \
        "fold must read the transposed mailbox"
    assert src_part.colors == fold.launch_shape, \
        f"colour space {src_part.colors} != launch shape {fold.launch_shape}"
    # destination is passed read-write so each owner accumulates in place
    assert fold.inputs[1] is fold.outputs[0]
    # ...and a read-write store counts in BOTH directions, so the launch must
    # pass exactly as many of each as _bd_agg_fold_cpu declares: 3 InputArray
    # (src, dst_in, token_in) and 2 OutputArray (dst, token).  Legate rejects
    # the launch outright when these disagree.
    assert (len(fold.inputs), len(fold.outputs)) == (3, 2)


def test_every_partition_has_the_same_rank_as_its_launch_domain():
    """Legate rejects a launch whose partition colour shape has a different
    number of dimensions from the launch domain:

        "The launch domain must be 1D if the color shape has a different
         number of dimensions from the launch domain"

    An unused output slot is the easy way to get this wrong: a 1-D (1,) store
    tiled (1,) against a 2-D (n_points, 1) launch.  It aborts the launch, so
    only the Legate arms notice and serial/mpi still pass.
    """
    _run, rt, _records = _merge_fold(_seed_touched(()), n_points=2)
    for task in rt.tasks:
        for part in list(task.inputs) + list(task.outputs):
            colors = getattr(part, "colors", None)
            if colors is None:
                continue                      # token stand-in, not a tiling
            assert len(colors) == len(task.launch_shape), (
                f"task {task.task_id}: colour shape {colors} has rank "
                f"{len(colors)}, launch domain {task.launch_shape} has rank "
                f"{len(task.launch_shape)}")


def test_fold_path_delivers_each_key_once_across_ranks():
    """Same delivery invariant as the reduction path, with blocks per POINT."""
    seen = []
    for nid in (0, 1):
        _run, _rt, records = _merge_fold(_seed_touched((0, 1, 2)), nid=nid,
                                         n_ranks=2, n_points=2)
        seen.extend((r.begin_ts, r.key) for r in records)
    assert sorted(seen) == [(None, 0), (None, 1), (None, 2)]
    assert len(seen) == len(set(seen))


def test_merge_pads_the_key_dimension_so_the_tiling_is_exact():
    """keys need not divide by n_ranks; the store is padded up so every block
    is the same size, and the padding keys are never delivered."""
    run, _rt, records = _merge(_seed_touched((0, 2)), nid=0, n_ranks=3)
    parts, key_block, n_keys = next(iter(run._agg_parts.values()))[:3]
    assert n_keys == 4 and key_block == 2          # ceil(4/3) == 2
    store = next(iter(parts.values())).store
    assert store.extents[0] == key_block * 3 == 6  # padded beyond n_keys
    # rank 0 owns keys {0,1}; key 2 belongs to rank 1, padding keys 4,5 to nobody
    assert [r.key for r in records] == [0, 0, 0, 0]


def test_merge_skips_keys_no_gpu_contributed():
    _run, _rt, records = _merge(_seed_touched((3,)))
    assert [r.key for r in records] == [3, 3, 3, 3]         # only key 3, once per scope
    assert all(r.final and r.streams == ("gpu-merged",) for r in records)
    assert all(set(r.fields) == {'sums', 'counts'} for r in records)
    assert records[0].fields['sums'].shape == (2,)          # the key's row, not the store
    assert records[0].fields['counts'].shape == (1,)
    assert records[0].run_instance == "ri"


def test_merge_flags_mirror_the_host_reducer():
    # a step is truncated if any GPU said so; the run-level record if the run
    # did not reach EndRun
    # the trailing flag describes STEPS only: a truncated step in a run that
    # still reached EndRun leaves the run-level record complete
    _run, _rt, records = _merge(_seed_touched((0,), trunc_gpus=1), status="complete")
    by_scope = {r.begin_ts: r for r in records}
    assert all(by_scope[b].truncated and not by_scope[b].complete for b in (0, 100, 200))
    assert by_scope[None].complete and not by_scope[None].truncated

    _run, _rt, records = _merge(_seed_touched((0,)), status="complete")
    assert all(not r.truncated and r.complete for r in records)

    _run, _rt, records = _merge(_seed_touched((0,)), status="incomplete")
    by_scope = {r.begin_ts: r for r in records}
    assert not by_scope[None].complete and by_scope[None].truncated
    assert all(by_scope[b].complete for b in (0, 100, 200))


def test_merge_rejects_a_dtype_legate_cannot_store():
    agg = Aggregate(keys=2, fields={'s': ((1,), 'float16', 'sum')})
    from psana.psexp.legate_ds import LegateRun
    run = LegateRun.__new__(LegateRun)
    run.dsparms = types.SimpleNamespace(gpu_fn=types.SimpleNamespace(aggregate_sink=None))
    ctx = types.SimpleNamespace(scope_begin_ts=[0], agg_names=('c',),
                                agg_layouts={'c': agg}, run_instance="ri")
    with pytest.raises(TypeError, match="unsupported dtype"):
        run._merge_aggregates(_FakeRuntime(), _LT, _LG, ctx, 1, "tp", "complete", 0, 1)


def test_step_scopes_are_skipped_for_a_worker_that_only_emits_at_end_run():
    """A declared output's merged store set is allocated per scope and is
    gigabytes at detector size; a worker with no end_step emits nothing per
    step, so those scopes must not be created (review finding)."""
    from psana.gpu import GpuTaskWorker
    from psana.psexp.legate_ds import LegateRun

    class RunOnly(GpuTaskWorker):
        def process(self, batch, stream):
            pass

    class PerStep(GpuTaskWorker):
        def process(self, batch, stream):
            pass

        def end_step(self, ctx, stream):
            pass

    assert not LegateRun._worker_emits_per_step(RunOnly)
    assert LegateRun._worker_emits_per_step(PerStep)
    # not a plain class: cannot tell, so keep the old (over-allocating) path
    assert LegateRun._worker_emits_per_step(lambda: RunOnly())


def test_only_the_run_level_scope_is_built_without_end_step():
    _run, rt, _records = _merge(seed=None, step_emits=False)
    assert len(rt.tasks) == 1                      # run level only
    assert rt.tasks[0].scalars == [0, -1]          # tag 0, scope -1 == run level
