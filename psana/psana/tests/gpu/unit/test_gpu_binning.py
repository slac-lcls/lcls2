"""CPU tests for declarative binning (psana.gpu.Binning); no GPU, no Legate.

These pin the semantics the backends depend on: which bin a value on an edge
lands in, and that a missing or out-of-range value becomes NO_BIN rather than
an exception or a silently clamped end bin.
"""
import types

import numpy as np
import pytest

from psana.gpu.gpu_binning import (NO_BIN, BinStats, Binning, bins_for_events,
                                   bins_in_event_order, resolve_field)

EDGES = (0.0, 1.0, 2.0, 3.0)          # 3 bins


# ------------------------------------------------------------- declaration

def test_binning_normalises_edges_and_counts_bins():
    b = Binning(detector='gasdet', field='raw.f11ENRC',
                edges=np.linspace(0.75, 1.75, 9))
    assert b.n_bins == 8
    assert isinstance(b.edges, tuple) and len(b.edges) == 9
    assert b.edges[0] == 0.75 and b.edges[-1] == 1.75


@pytest.mark.parametrize("bad", [
    dict(detector='', field='raw.x', edges=EDGES),
    dict(detector='gasdet', field='', edges=EDGES),
    dict(detector='gasdet', field='raw.x', edges=(1.0,)),              # 1 edge
    dict(detector='gasdet', field='raw.x', edges=(1.0, 1.0)),          # flat
    dict(detector='gasdet', field='raw.x', edges=(2.0, 1.0)),          # falling
    dict(detector='gasdet', field='raw.x', edges=(0.0, np.inf)),       # nonfinite
])
def test_binning_rejects_bad_declarations(bad):
    with pytest.raises(ValueError):
        Binning(**bad)


def test_binning_rejects_a_nonstring_detector():
    with pytest.raises(ValueError):
        Binning(detector=7, field='raw.x', edges=EDGES)


# ---------------------------------------------------------------- digitize

def _b():
    return Binning(detector='d', field='raw.v', edges=EDGES)


def test_digitize_places_values_inside_their_bin():
    got = _b().digitize([0.5, 1.5, 2.5])
    np.testing.assert_array_equal(got, [0, 1, 2])
    assert got.dtype == np.int64


def test_a_value_on_an_edge_belongs_to_the_bin_above():
    # 1.0 is the boundary between bin 0 and bin 1: it must land in bin 1, and
    # the choice must be consistent so a host reference can reproduce it.
    np.testing.assert_array_equal(_b().digitize([0.0, 1.0, 2.0]), [0, 1, 2])


def test_the_top_edge_stays_in_the_last_bin():
    # 3.0 is edges[-1]; searchsorted alone would put it in a bin that does not
    # exist, so it is clipped back rather than lost.
    np.testing.assert_array_equal(_b().digitize([3.0]), [2])


def test_values_outside_the_edges_are_no_bin():
    np.testing.assert_array_equal(
        _b().digitize([-0.01, 3.01, -100.0, 100.0]), [NO_BIN] * 4)


def test_nan_is_no_bin_not_a_bin():
    np.testing.assert_array_equal(_b().digitize([np.nan, np.inf, -np.inf]),
                                  [NO_BIN] * 3)


def test_digitize_accepts_an_empty_sequence():
    assert _b().digitize([]).shape == (0,)


# ----------------------------------------------------------- field access

def test_resolve_field_walks_a_dotted_path():
    det = types.SimpleNamespace(raw=types.SimpleNamespace(v=lambda evt: 1.25))
    assert resolve_field(det, 'raw.v')(None) == 1.25


def test_resolve_field_reports_a_missing_attribute():
    det = types.SimpleNamespace(raw=types.SimpleNamespace())
    with pytest.raises(AttributeError, match="no attribute 'v'"):
        resolve_field(det, 'raw.v')


def test_resolve_field_rejects_a_non_callable():
    det = types.SimpleNamespace(raw=types.SimpleNamespace(v=1.25))
    with pytest.raises(TypeError, match='not callable'):
        resolve_field(det, 'raw.v')


# -------------------------------------------------------- bins_for_events

def _events(values):
    """[(ts, evt)] where the reader returns values[i] for event i."""
    return [(100 + i, i) for i in range(len(values))]


def _reader(values):
    return lambda evt: values[evt]


def test_bins_for_events_maps_timestamps_and_counts_binned():
    vals = [0.5, 1.5, 2.5]
    bins, stats = bins_for_events(_b(), _reader(vals), _events(vals))
    assert bins == {100: 0, 101: 1, 102: 2}
    assert (stats.n_binned, stats.n_out_of_range, stats.n_missing) == (3, 0, 0)


def test_out_of_range_and_missing_are_counted_separately():
    # None -> missing; 9.0 -> out of range.  Keeping these apart is the point:
    # one means a damaged detector, the other means the edges are wrong.
    vals = [0.5, None, 9.0, None]
    bins, stats = bins_for_events(_b(), _reader(vals), _events(vals))
    assert bins == {100: 0, 101: NO_BIN, 102: NO_BIN, 103: NO_BIN}
    assert (stats.n_binned, stats.n_out_of_range, stats.n_missing) == (1, 1, 2)
    assert stats.n_no_bin == 3


def test_a_reader_that_raises_is_missing_not_fatal():
    def boom(evt):
        raise RuntimeError('damaged')
    bins, stats = bins_for_events(_b(), boom, _events([1, 2]))
    assert set(bins.values()) == {NO_BIN}
    assert stats.n_missing == 2


def test_a_non_numeric_or_empty_value_is_missing():
    vals = ['text', np.array([]), np.array([1.5])]
    bins, stats = bins_for_events(_b(), _reader(vals), _events(vals))
    assert stats.n_missing == 2
    assert bins[102] == 1          # the array's first element is used


def test_bins_for_events_handles_no_events():
    bins, stats = bins_for_events(_b(), _reader([]), [])
    assert bins == {} and stats.n_binned == 0


# ------------------------------------------------- re-keying to event order

def test_bins_are_rekeyed_to_the_batch_event_order():
    # The batch a kernel sees is the subbatch AFTER select_task_events has
    # filtered and reordered, so the map must be re-keyed, not assumed aligned.
    bin_map = {100: 0, 101: 1, 102: 2, 103: 1}
    got = bins_in_event_order(bin_map, [102, 100, 103])
    np.testing.assert_array_equal(got, [2, 0, 1])
    assert got.dtype == np.int64


def test_a_timestamp_absent_from_the_map_is_no_bin():
    np.testing.assert_array_equal(
        bins_in_event_order({100: 0}, [100, 999]), [0, NO_BIN])


def test_no_binning_declared_yields_no_array():
    assert bins_in_event_order(None, [1, 2, 3]) is None


# ------------------------------------------------------------------ stats

def test_binstats_accumulate_over_batches():
    total = BinStats()
    total.add(BinStats(n_binned=3, n_out_of_range=1))
    total.add(BinStats(n_binned=2, n_missing=4))
    assert (total.n_binned, total.n_out_of_range, total.n_missing) == (5, 1, 4)
    assert 'binned=5' in str(total) and 'missing=4' in str(total)


def test_binstats_counts_events_with_no_cpu_dgram():
    """Exclusive gpu_det events never reach bins_for_events -- they are
    synthesised from GPUBAT1 afterwards -- so they need their own counter or
    the summary under-reports why events got no bin."""
    total = BinStats()
    total.add(BinStats(n_binned=10, n_missing=1))
    total.add(BinStats(n_no_dgram=3))
    assert total.n_no_dgram == 3
    # all three causes roll up into n_no_bin
    assert total.n_no_bin == 1 + 3
    assert 'no_dgram=3' in str(total)


# ------------------------------------------- BatchInputContext integration

class _Ev:
    def __init__(self, ts, idx):
        self.timestamp, self.batch_event_index = ts, idx


def _ctx(bins, order):
    """A BatchInputContext over `order` timestamps, given a {ts: bin} map."""
    from psana.gpu.gpu_task_batch import BatchInputContext
    task = types.SimpleNamespace(inputs=(), calibconst=(), binning=object())
    events = [_Ev(ts, i) for i, ts in enumerate(order)]
    return BatchInputContext(events, task, {}, {},
                             types.SimpleNamespace(get=lambda *a: None),
                             None, [], bins=bins)


def test_batch_context_rekeys_bins_to_its_own_event_order():
    # The decisive case: the map's insertion order differs from the batch's
    # event order, so a zip() would silently mismatch bins to events.
    ctx = _ctx({100: 7, 101: 8, 102: 9}, order=[102, 100, 101])
    np.testing.assert_array_equal(ctx.bins, [9, 7, 8])


def test_batch_context_fills_no_bin_for_an_unmapped_timestamp():
    ctx = _ctx({100: 7}, order=[100, 555])
    np.testing.assert_array_equal(ctx.bins, [7, NO_BIN])


def test_batch_context_without_binning_has_no_bins():
    from psana.gpu.gpu_task_batch import BatchInputContext
    task = types.SimpleNamespace(inputs=(), calibconst=(), binning=None)
    ctx = BatchInputContext([_Ev(100, 0)], task, {}, {},
                            types.SimpleNamespace(get=lambda *a: None),
                            None, [], bins=None)
    assert ctx.bins is None and ctx.bins_gpu is None


def test_gputask_rejects_more_bins_than_the_aggregate_declares():
    """A bin IS the aggregate key, so bins beyond `keys` could never be merged.

    DeviceAggregates.emit raises on key >= keys, but only once a run actually
    reaches a high bin -- possibly far into an acquisition, or never on a short
    test.  Reject at declaration instead.
    """
    import numpy as np
    from psana.gpu import Aggregate, GpuTask

    def factory(*a, **k):
        pass

    def sink(record):
        pass

    def make(n_bins, keys, keyed_by='bin'):
        edges = tuple(float(i) for i in range(n_bins + 1))
        return GpuTask(factory=factory, aggregate_sink=sink,
                       aggregate_outputs={'cube': Aggregate(
                           keys=keys, keyed_by=keyed_by,
                           fields={'s': ((1,), np.uint64, 'sum')})},
                       binning=Binning('feespec', 'raw.f11ENRC', edges))

    make(4, 4)       # exactly enough
    make(3, 4)       # fewer bins than keys is fine
    with pytest.raises(ValueError, match="only 4 keys"):
        make(5, 4)
    # Only outputs that say they are keyed by bin are checked: an output keyed
    # by something else may legitimately have fewer keys than there are bins.
    make(5, 4, keyed_by=None)


def test_gputask_does_not_reject_an_aggregate_keyed_by_something_else():
    """A task may declare a bin-keyed cube alongside a small output keyed by
    anything it likes (a per-step summary, say).  Checking every aggregate
    against the bin count would reject that."""
    import numpy as np
    from psana.gpu import Aggregate, GpuTask

    def factory(*a, **k):
        pass

    def sink(record):
        pass

    GpuTask(factory=factory, aggregate_sink=sink,
            aggregate_outputs={
                'cube': Aggregate(keys=8, keyed_by='bin',
                                  fields={'s': ((1,), np.uint64, 'sum')}),
                'summary': Aggregate(keys=4,            # keyed by step, not bin
                                     fields={'n': ((1,), np.uint64, 'sum')})},
            binning=Binning('feespec', 'raw.f11ENRC',
                            tuple(float(i) for i in range(9))))


def test_aggregate_rejects_an_unknown_keyed_by():
    import numpy as np
    from psana.gpu import Aggregate
    with pytest.raises(ValueError, match="keyed_by"):
        Aggregate(keys=4, keyed_by='timestamp',
                  fields={'s': ((1,), np.uint64, 'sum')})


def test_metadata_extent_reserves_a_column_only_when_binning_is_declared():
    from psana.gpu.gpu_task_batch import metadata_bytes
    plain = types.SimpleNamespace(inputs=(), binning=None)
    binned = types.SimpleNamespace(inputs=(), binning=object())
    assert metadata_bytes(plain, {}, 10) == 10 * 2 * 8
    assert metadata_bytes(binned, {}, 10) == 10 * 3 * 8


# ------------------------------------------------- regressions from review

def test_an_empty_bin_map_is_not_mistaken_for_no_binning():
    """A batch with no CPU events yields {}, which must stay distinguishable
    from 'no binning declared' -- otherwise a worker falls back to its test
    bins and accumulates real data into arbitrary ones."""
    assert bins_in_event_order({}, [100, 101]).tolist() == [NO_BIN, NO_BIN]
    assert bins_in_event_order(None, [100, 101]) is None


def test_metadata_reserve_and_write_share_one_predicate():
    """metadata_bytes must reserve the bin column exactly when
    _ensure_metadata writes it; reserving fewer words overruns the buffer."""
    from psana.gpu.gpu_task_batch import has_bin_column, metadata_bytes
    plain = types.SimpleNamespace(inputs=(), binning=None)
    binned = types.SimpleNamespace(inputs=(), binning=object())
    assert not has_bin_column(plain) and has_bin_column(binned)
    assert metadata_bytes(plain, {}, 4) == 4 * 2 * 8
    assert metadata_bytes(binned, {}, 4) == 4 * 3 * 8
