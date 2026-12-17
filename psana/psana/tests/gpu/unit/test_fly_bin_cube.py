"""CPU tests for examples/fly_bin_cube.py: bursty bins, segmented runs and the
k-slot resident-bin cache, driven with numpy stand-ins for the device arrays.
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "gpu", "examples"))
import fly_bin_cube as fbc                                         # noqa: E402


class _Arr(np.ndarray):
    """numpy array with the two cupy methods the worker uses."""

    def get(self, stream=None):
        return np.asarray(self).copy()


def _wrap(a):
    return np.asarray(a).view(_Arr)


class _CP(types.SimpleNamespace):
    """Minimal cupy facade over numpy for process()."""
    uint64 = np.uint64

    @staticmethod
    def asnumpy(x):
        return np.asarray(x)


class _State:
    def zeros(self, shape, dtype):
        return _wrap(np.zeros(shape, dtype))

    def empty(self, shape, dtype):
        return _wrap(np.zeros(shape, dtype))


class _Ctx:
    def __init__(self, shape):
        self.state = _State()
        self.emitted = []
        self._shape = shape

    def input_spec(self, name):
        return types.SimpleNamespace(event_shape=self._shape)

    def emit(self, name, key, sums, counts):
        self.emitted.append((key, np.asarray(sums).copy(), int(np.asarray(counts).reshape(-1)[0])))


class _Batch:
    def __init__(self, images, bins):
        self._images, self._bins = images, bins

    def input(self, name):
        return self._images

    def segment_ids(self, det):
        return (0,)


def _run(worker, batches, shape):
    ctx = _Ctx(shape)
    worker.begin_run(ctx, None)
    for images, bins in batches:
        worker._bins = lambda batch, cp, _b=np.asarray(bins, np.int64): _b
        worker.process(_Batch(_wrap(images), bins), None)
    worker.end_run(ctx, None)
    return ctx.emitted


@pytest.fixture(autouse=True)
def fake_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _CP())


def _reference(batches, n_bins, shape):
    s = {b: np.zeros(shape, np.uint64) for b in range(n_bins)}
    c = {b: 0 for b in range(n_bins)}
    for images, bins in batches:
        for img, b in zip(images, bins):
            s[b] += img.astype(np.uint64)
            c[b] += 1
    return s, c


def test_bin_runs_groups_contiguous_equal_bins():
    assert fbc.bin_runs([3, 3, 1, 1, 1, 3]) == [(3, 0, 2), (1, 2, 5), (3, 5, 6)]
    assert fbc.bin_runs([]) == []


def test_bursty_bins_share_a_bin_within_a_window():
    ts = np.array([100, 150, 199, 200, 250, 301], np.uint64)
    b = fbc.bin_of_timestamp(ts, 1000, burst_ns=100)
    assert b[0] == b[1] == b[2] and b[3] == b[4]


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_cache_matches_dense_and_reference(k):
    rng = np.random.default_rng(1)
    shape, n_bins = (2, 3), 6
    # bursty sequence: runs of one bin, some bins recurring later
    seq = [4] * 7 + [1] * 5 + [4] * 3 + [0] * 9 + [5] * 2 + [1] * 4
    batches = []
    for i in range(0, len(seq), 5):
        bins = seq[i:i + 5]
        batches.append((rng.integers(0, 50, (len(bins),) + shape).astype(np.uint16), bins))
    w = fbc.FlyBinCube("det", n_bins=n_bins, cache_slots=k)
    got = _run(w, batches, shape)
    ref_s, ref_c = _reference(batches, n_bins, shape)
    by_key = {}
    for key, s, c in got:
        assert key not in by_key, "a bin was emitted twice by one worker"
        by_key[key] = (s, c)
    assert set(by_key) == {b for b in range(n_bins) if ref_c[b]}      # untouched bins skipped
    for b, (s, c) in by_key.items():
        assert c == ref_c[b]
        np.testing.assert_array_equal(s, ref_s[b])
    if k:
        assert w.stats["evictions"] >= len(by_key)                     # every bin left via spill
        assert w.sums.shape[0] == k                                     # memory is k slots


def test_cache_evicts_least_recently_used():
    shape = (1, 1)
    w = fbc.FlyBinCube("det", n_bins=5, cache_slots=2)
    ctx = _Ctx(shape)
    w.begin_run(ctx, None)
    for bins in ([0], [1], [0], [2]):               # 1 is LRU when 2 arrives
        w._bins = lambda batch, cp, _b=np.asarray(bins, np.int64): _b
        w.process(_Batch(_wrap(np.ones((1,) + shape, np.uint16)), bins), None)
    assert set(w._slot_of) == {0, 2} and 1 in w._host
    w.end_run(ctx, None)
    assert sorted(k for k, _s, _c in ctx.emitted) == [0, 1, 2]


def test_segmented_runs_per_batch_stat():
    shape = (1, 1)
    w = fbc.FlyBinCube("det", n_bins=4)
    _run(w, [(np.ones((6,) + shape, np.uint16), [2, 2, 2, 3, 3, 2])], shape)
    assert w.stats["runs"] == 3 and w.stats["batches"] == 1


def test_cache_slots_validated():
    with pytest.raises(ValueError):
        fbc.FlyBinCube("det", n_bins=4, cache_slots=5)


# ----------------------------------------- declared bins (GpuTask(binning=))

class _DeclaredBatch(_Batch):
    """A batch carrying bins the backend already computed, as batch.bins."""

    def __init__(self, images, bins):
        super().__init__(images, bins)
        self.bins = np.asarray(bins, np.int64)


def test_bins_uses_the_declared_host_array_when_present():
    # The real _bins(), not the stub the other tests install: with binning
    # declared the backend's host array is returned unchanged, so there is no
    # D2H and no device kernel.
    w = fbc.FlyBinCube("det", n_bins=4)
    batch = _DeclaredBatch(_wrap(np.zeros((3, 2, 3), np.uint16)), [2, 0, -1])
    got = w._bins(batch, sys.modules["cupy"])
    np.testing.assert_array_equal(got, [2, 0, -1])


def test_bins_falls_back_to_the_test_hash_without_binning(monkeypatch):
    # No batch.bins -> the pseudo-random bin.  The device kernel is stood in
    # for by its own numpy twin (bin_of_timestamp), so this checks the fallback
    # is taken and the result comes back on the HOST, not that CUDA works.
    ts = np.array([10, 20, 30], np.uint64)
    monkeypatch.setattr(fbc, "_bin_kernel", lambda: (
        lambda t, n, b: _wrap(np.array(
            [fbc.bin_of_timestamp(int(x), int(n), int(b)) for x in t], np.int64))))
    w = fbc.FlyBinCube("det", n_bins=4)
    batch = _Batch(_wrap(np.zeros((3, 2, 3), np.uint16)), None)
    batch.timestamps_gpu = _wrap(ts)
    got = w._bins(batch, sys.modules["cupy"])
    assert type(got) is np.ndarray and got.shape == (3,)     # host, not _Arr
    np.testing.assert_array_equal(
        got, [fbc.bin_of_timestamp(int(t), 4, 0) for t in ts])


def test_events_with_no_bin_are_not_accumulated():
    """-1 rows (missing or out-of-range scan value) contribute to nothing."""
    shape, n_bins = (2, 3), 4
    rng = np.random.default_rng(3)
    images = rng.integers(0, 50, size=(4,) + shape, dtype=np.uint16)
    bins = [1, -1, 1, -1]
    w = fbc.FlyBinCube("det", n_bins=n_bins)
    ctx = _Ctx(shape)
    w.begin_run(ctx, None)
    w.process(_DeclaredBatch(_wrap(images), bins), None)
    w.end_run(ctx, None)
    by_key = {k: (s, c) for k, s, c in ctx.emitted}
    # only the two bin-1 events landed, and only in bin 1
    assert set(by_key) == {1}
    assert by_key[1][1] == 2
    np.testing.assert_array_equal(by_key[1][0], images[[0, 2]].sum(axis=0))
    assert w.stats["no_bin"] == 2
