"""CPU-only tests for the LegateDataSource coordinator/task plumbing.

Legate itself cannot load without a GPU (liblegate needs libcuda), so these
test the pure logic the Legate path depends on: wave tiling and ownership,
per-batch file identity, row mapping inside a tile, and the envelope stand-ins
EventPool.submit selects on.
"""
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest

from psana import utils
from psana.gpu.gpu_batch import (
    GPU_BATCH_MAGIC, GPU_BATCH_VERSION, GPU_DESC_FLAG_VALID, GPU_DESC_NBYTES,
    GPU_EVENT_NBYTES, GPU_HEADER_FMT, GPU_HEADER_NBYTES, GpuBatchView,
)
from psana.gpu.gpu_task_batch import select_task_events
from psana.psexp import legate_tasks as lt
from psana.psexp.legate_ds import owned_rows, tile_layout


# ---------------------------------------------------------------------------
# GPUBAT1 builder (same wire format the EventBuilder emits)
# ---------------------------------------------------------------------------

def gpubat1(events):
    """events: [(batch_event_index, timestamp, n_desc)] -> bytes."""
    n_events = len(events)
    n_desc = sum(n for _, _, n in events)
    ev_off = GPU_HEADER_NBYTES
    desc_off = ev_off + n_events * GPU_EVENT_NBYTES
    total = desc_off + n_desc * GPU_DESC_NBYTES
    out = bytearray(struct.pack(GPU_HEADER_FMT, GPU_BATCH_MAGIC, GPU_BATCH_VERSION,
                                GPU_HEADER_NBYTES, GPU_EVENT_NBYTES, GPU_DESC_NBYTES,
                                n_events, n_desc, 0b1, ev_off, desc_off, total))
    first = 0
    for idx, ts, n in events:
        out += struct.pack("<5Q", idx, ts, first, n, 0b1 if n else 0)
        first += n
    off = 0
    for idx, _ts, n in events:
        for _ in range(n):
            out += struct.pack("<7Q", idx, 0, off, 100, 0, GPU_DESC_FLAG_VALID, 0)
            off += 100
    assert len(out) == total
    return bytes(out)


# ---------------------------------------------------------------------------
# Tiling and ownership
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window", range(1, 12))
@pytest.mark.parametrize("n_gpu,n_ranks", [(1, 1), (2, 1), (1, 2), (2, 2), (4, 2), (3, 2)])
def test_every_batch_owned_exactly_once(window, n_gpu, n_ranks):
    n_tasks, btpt, padded = tile_layout(window, n_gpu, n_ranks)
    assert n_tasks % n_ranks == 0, "control replication needs equal tiles per rank"
    assert n_tasks * btpt == padded >= window
    rows = [owned_rows(window, n_tasks, btpt, r, n_ranks) for r in range(n_ranks)]
    flat = sorted(x for rs in rows for x in rs)
    assert flat == list(range(window))
    # every rank materialises the same number of tiles
    assert len({len(range(r, n_tasks, n_ranks)) for r in range(n_ranks)}) == 1


def test_rows_of_a_rank_are_its_tiles():
    n_tasks, btpt, _ = tile_layout(4, 1, 2)          # 2 tasks x 2 rows
    assert owned_rows(4, n_tasks, btpt, 0, 2) == [0, 1]
    assert owned_rows(4, n_tasks, btpt, 1, 2) == [2, 3]
    # partial final wave: rank 1's tile is padding only
    assert owned_rows(2, n_tasks, btpt, 1, 2) == []


# ---------------------------------------------------------------------------
# File identity snapshot
# ---------------------------------------------------------------------------

def test_batch_files_snapshot_is_independent_of_later_chunk_switch():
    dm = NS(xtc_files=["/d/r-s000-c000.xtc2", "/d/r-s001-c000.xtc2"], chunk_ids=[0, 0])
    snap = lt.BatchFiles.snapshot(dm)
    dm.xtc_files[1] = "/d/r-s001-c001.xtc2"           # EventManager._open_new_bd_file
    dm.chunk_ids[1] = 1
    assert snap.xtc_files[1].endswith("c000.xtc2") and snap.get_chunk_id(1) == 0
    assert len(snap.fds) == 2                         # iter_read_descs bounds check


def test_batch_files_iter_read_descs_bounds_check():
    gv = GpuBatchView(gpubat1([(0, 10, 1)]), validate=True)
    files = lt.BatchFiles(["/a"], [0])
    assert [d.stream_id for d in gv.iter_read_descs(files)] == [0]


# ---------------------------------------------------------------------------
# Envelope stand-ins feed EventPool's real selector
# ---------------------------------------------------------------------------

def test_envelopes_select_exactly_the_listed_timestamps():
    envs = lt.envelopes_for([11, 13])
    assert [utils.first_timestamp(e.dgrams) for e in envs] == [11, 13]
    events = [NS(timestamp=t, __len__=None) for t in (10, 11, 12, 13)]
    sized = [type("E", (), {"timestamp": t, "__len__": lambda s: 1})() for t in (10, 11, 12, 13)]
    picked = select_task_events(sized, envs)
    assert [e.timestamp for e in picked] == [11, 13]


# ---------------------------------------------------------------------------
# run_tile: rows land at (batch row, batch_event_index)
# ---------------------------------------------------------------------------

class FakeExecutor:
    """Publishes, for each selected event, a row equal to its timestamp."""

    def __init__(self):
        self.calls, self.retired, self.bins = [], 0, []

    def run_batch(self, gv, files, envelopes, step=(0, 0), bins=None):
        self.bins.append(bins)
        ts = [utils.first_timestamp(e.dgrams) for e in envelopes]
        self.calls.append((files.xtc_files, ts, step))
        rows = {t: {"out": NS(array=np.full((2,), t, np.float32), shape=(2,),
                              dtype=np.dtype(np.float32))} for t in ts}
        return None, rows

    def retire(self):
        self.retired += 1


def tile_of(views, M=4096):
    a = np.zeros((len(views), M), np.uint8)
    for i, v in enumerate(views):
        if v is not None:
            a[i, :len(v)] = np.frombuffer(v, np.uint8)
    return a


def test_run_tile_maps_by_batch_event_index_and_skips_descless_events():
    # batch 0: event idx 2 has no descriptors (absent detector) -> not selected
    b0 = gpubat1([(0, 100, 1), (1, 101, 1), (2, 102, 0)])
    b1 = gpubat1([(0, 200, 2), (1, 201, 1)])
    wave = lt.WaveInfo(files={4: lt.BatchFiles(["/a"], [0]), 5: lt.BatchFiles(["/b"], [3])},
                       steps={4: (1, 50), 5: (2, 150)})
    out = {"out": np.full((2, 3, 2), -1, np.float32)}
    ex = FakeExecutor()
    lt.run_tile(tile_of([b0, b1]), 4, out, wave, ex=ex)
    assert [c[1] for c in ex.calls] == [[100, 101], [200, 201]]
    assert [c[2] for c in ex.calls] == [(1, 50), (2, 150)]      # per-row step
    assert ex.calls[1][0] == ("/b",)                  # per-batch file snapshot used
    assert ex.retired == 2
    np.testing.assert_array_equal(out["out"][0, :, 0], [100, 101, -1])
    np.testing.assert_array_equal(out["out"][1, :, 0], [200, 201, -1])


def test_run_tile_skips_padding_rows_without_an_executor():
    out = {"out": np.zeros((2, 1, 2), np.float32)}
    lt.run_tile(tile_of([None, None]), 0, out, lt.WaveInfo({}, {}), ex=None)  # must not build one


def test_run_tile_rejects_oversized_header_and_unknown_output():
    b0 = gpubat1([(0, 1, 1)])
    small = tile_of([b0], M=len(b0))
    bad = small.copy()
    struct.pack_into("<Q", bad[0], GPU_HEADER_NBYTES - 8, len(b0) + 1)
    with pytest.raises(ValueError, match="claims"):
        lt.run_tile(bad, 0, {"out": np.zeros((1, 1, 2), np.float32)},
                    lt.WaveInfo({0: lt.BatchFiles(["/a"], [0])}, {}), ex=FakeExecutor())
    with pytest.raises(RuntimeError, match="did not"):
        lt.run_tile(small, 0, {}, lt.WaveInfo({0: lt.BatchFiles(["/a"], [0])}, {}),
                    ex=FakeExecutor())


def test_run_tile_requires_file_snapshot():
    with pytest.raises(RuntimeError, match="no file snapshot"):
        lt.run_tile(tile_of([gpubat1([(0, 1, 1)])]), 7, {"out": np.zeros((1, 1, 2))},
                    lt.WaveInfo({}, {}), ex=FakeExecutor())


def test_view_size_formula_matches_builder():
    for n_ev, n_desc in [(1, 1), (5, 25), (40, 200)]:
        evs = [(i, i, n_desc // n_ev) for i in range(n_ev)]
        assert lt.gpubat1_view_bytes(n_ev, n_desc) == len(gpubat1(evs))


def test_run_tile_submits_only_selected_timestamps():
    """Events past the max_events cutoff are not submitted (a stateful worker
    must not count them); a row with nothing selected is skipped."""
    b0 = gpubat1([(0, 100, 1), (1, 101, 1), (2, 102, 1)])
    b1 = gpubat1([(0, 200, 1)])
    wave = lt.WaveInfo(files={0: lt.BatchFiles(["/a"], [0]), 1: lt.BatchFiles(["/a"], [0])},
                       steps={}, select={0: (100, 101), 1: ()})
    ex = FakeExecutor()
    out = {"out": np.full((2, 3, 2), -1, np.float32)}
    lt.run_tile(tile_of([b0, b1]), 0, out, wave, ex=ex)
    assert [c[1] for c in ex.calls] == [[100, 101]]
    np.testing.assert_array_equal(out["out"][0, :, 0], [100, 101, -1])


def _ctx(points_here):
    import threading
    return NS(waves={}, _waves_lock=threading.Lock(), started={}, points_here=points_here)


def test_wave_registry_has_no_age_limit():
    """The old fixed 16-wave window dropped waves a lagging rank still needed."""
    ctx = _ctx(points_here=2)
    for w in range(100):
        lt.register_wave(ctx, w, lt.WaveInfo({}, {}))
    lt.release_started_waves(ctx)                 # no point has started: keep all
    assert len(ctx.waves) == 100
    assert lt.lookup_wave(ctx, 3)[0] is not None


def test_wave_registry_releases_only_below_every_local_point():
    ctx = _ctx(points_here=2)
    for w in range(10):
        lt.register_wave(ctx, w, lt.WaveInfo({}, {}))
    lt.note_wave_started(ctx, 0, 7)
    lt.release_started_waves(ctx)                 # point 1 has not reported
    assert sorted(ctx.waves) == list(range(10))
    lt.note_wave_started(ctx, 1, 4)
    lt.note_wave_started(ctx, 0, 6)               # out-of-order report: keep max
    lt.release_started_waves(ctx)
    assert sorted(ctx.waves) == list(range(4, 10))   # min started = 4; 4 still readable
    lt.release_waves_through(ctx, 9)              # after the final fence
    assert ctx.waves == {}


def test_wave_registry_unknown_points_releases_nothing():
    ctx = _ctx(points_here=0)
    lt.register_wave(ctx, 0, lt.WaveInfo({}, {}))
    lt.note_wave_started(ctx, 0, 5)
    lt.release_started_waves(ctx)
    assert list(ctx.waves) == [0]


class AheadExecutor(FakeExecutor):
    """Records the order of reads vs processing."""

    def __init__(self):
        super().__init__()
        self.log = []

    def issue_ahead(self, gv, files):
        self.log.append(("ahead", gv.header.n_events))

    def drain_ahead(self):
        self.log.append(("drain",))

    def run_batch(self, gv, files, envelopes, step=(0, 0), next_read=None,
                  bins=None):
        self.bins.append(bins)
        self.log.append(("run", gv.header.n_events,
                         None if next_read is None else next_read[0].header.n_events))
        return super().run_batch(gv, files, envelopes, step)


def test_run_tile_reads_next_batch_ahead_and_drains_on_error():
    b = [gpubat1([(i, 10 * n + i, 1) for i in range(n)]) for n in (1, 2, 3)]
    files = {i: lt.BatchFiles(["/a"], [0]) for i in range(3)}
    ex = AheadExecutor()
    lt.run_tile(tile_of(b), 0, {"out": np.zeros((3, 3, 2), np.float32)},
                lt.WaveInfo(files, {}), ex=ex)
    # each run names the batch whose reads it should start: 2 after 1, 3 after 2
    assert ex.log == [("run", 1, 2), ("run", 2, 3), ("run", 3, None)]
    bad = AheadExecutor()
    with pytest.raises(RuntimeError, match="did not"):
        lt.run_tile(tile_of(b), 0, {}, lt.WaveInfo(files, {}), ex=bad)
    assert bad.log[-1] == ("drain",)


class PipeExecutor:
    """Pool of `depth` slots: records submit/copy/retire order."""

    def __init__(self, depth=2):
        self.depth, self.active, self.log = depth, 0, []
        self.bins = []

    @property
    def pool_full(self):
        return self.active >= self.depth

    def submit_batch(self, gv, files, envelopes, step=(0, 0), next_read=None,
                     bins=None):
        self.bins.append(bins)
        ts = [utils.first_timestamp(e.dgrams) for e in envelopes]
        self.active += 1
        assert self.active <= self.depth, "submitted into a full pool"
        self.log.append(("submit", ts[0], None if next_read is None else next_read[0].header.n_events))
        return NS(publications_by_ts={t: {"out": NS(array=np.full((2,), t, np.float32))} for t in ts})

    def enqueue_copy(self, record, row, ts_to_index, out):
        for t, o in record.publications_by_ts.items():
            out["out"][row, ts_to_index[t]][...] = o["out"].array
        self.log.append(("copy", row))

    def retire_oldest(self):
        self.active -= 1
        self.log.append(("retire",))

    def drain(self):
        self.log.append(("drain", self.active))
        self.active = 0

    def drain_ahead(self):
        self.log.append(("drain_ahead",))


def test_pipelined_tile_keeps_depth_in_flight_and_drains_before_return():
    b = [gpubat1([(0, 100 * (n + 1), 1)]) for n in range(4)]
    files = {i: lt.BatchFiles(["/a"], [0]) for i in range(4)}
    out = {"out": np.full((4, 1, 2), -1, np.float32)}
    ex = PipeExecutor(depth=2)
    lt.run_tile(tile_of(b), 0, out, lt.WaveInfo(files, {}), ex=ex)
    kinds = [x[0] for x in ex.log]
    # two submits before the first retire; one retire per further submit; drain at end
    assert kinds == ["submit", "copy", "submit", "copy", "retire", "submit", "copy",
                     "retire", "submit", "copy", "drain"]
    assert ex.log[-1] == ("drain", 2)
    np.testing.assert_array_equal(out["out"][:, 0, 0], [100, 200, 300, 400])


def test_pipelined_tile_drains_on_error():
    b = [gpubat1([(0, 1, 1)]), gpubat1([(0, 2, 1)])]
    files = {0: lt.BatchFiles(["/a"], [0]), 1: lt.BatchFiles(["/a"], [0])}
    ex = PipeExecutor()
    with pytest.raises(KeyError):
        lt.run_tile(tile_of(b), 0, {}, lt.WaveInfo(files, {}), ex=ex)
    assert ("drain_ahead",) in ex.log and ex.log[-1][0] == "drain"


def test_run_tile_hands_each_row_its_own_bin_map():
    """WaveInfo carries {row: {ts: bin}} and run_tile gives each batch its own.

    The bins are host data on the same path as files/steps/select -- no Legate
    store and no change to the bd_gputask signature.
    """
    b0 = gpubat1([(0, 11, 1), (1, 12, 1)])
    b1 = gpubat1([(0, 21, 1), (1, 22, 1)])
    files = {0: lt.BatchFiles(["/a"], [0]), 1: lt.BatchFiles(["/a"], [0])}
    wave = lt.WaveInfo(files=files, steps={}, select={0: (11, 12), 1: (21, 22)},
                       bins={0: {11: 3, 12: 4}, 1: {21: 5, 22: -1}})
    ex = FakeExecutor()
    lt.run_tile(tile_of([b0, b1]), 0, {"out": np.zeros((2, 3, 2), np.float32)},
                wave, ex=ex)
    assert ex.bins == [{11: 3, 12: 4}, {21: 5, 22: -1}]


def test_run_tile_passes_none_when_no_binning_is_declared():
    b0 = gpubat1([(0, 11, 1)])
    wave = lt.WaveInfo(files={0: lt.BatchFiles(["/a"], [0])}, steps={},
                       select={0: (11,)})
    ex = FakeExecutor()
    lt.run_tile(tile_of([b0]), 0, {"out": np.zeros((1, 3, 2), np.float32)},
                wave, ex=ex)
    assert ex.bins == [None]


# ------------------------------------------------- constants generation (E3)

def test_constants_refresh_uses_the_launched_generation_not_the_live_counter():
    """Launches are asynchronous: by the time a wave's task runs, the
    coordinator may already have bumped the counter for a later wave.  A task
    that read the live value would refresh to constants its own events never
    used, so the generation travels as a scalar argument of the launch.
    """
    refreshed = []
    ex = NS(_constants_generation=0,
            ctx=NS(constants_generation=7,          # coordinator is ahead
                   dsparms=NS(calibconst={"jungfrau": "v7"})),
            constants=NS(refresh=lambda src, **kw: refreshed.append(src)))

    # A task launched at generation 0 must ignore the live counter.
    lt.GpuTaskExecutor.refresh_constants_if_needed(ex, 0)
    assert refreshed == [] and ex._constants_generation == 0

    # A task launched at 7 refreshes, once.
    lt.GpuTaskExecutor.refresh_constants_if_needed(ex, 7)
    assert refreshed == [{"jungfrau": "v7"}] and ex._constants_generation == 7
    lt.GpuTaskExecutor.refresh_constants_if_needed(ex, 7)
    assert len(refreshed) == 1


def test_get_executor_without_a_generation_leaves_constants_alone():
    """Serial/MPI, probes and tests pass no generation; they must not trigger a
    refresh against whatever the context happens to hold."""
    import inspect
    sig = inspect.signature(lt.get_executor)
    assert sig.parameters["constants_generation"].default is None
