"""Declarative per-event binning for a GpuTask: a CPU detector field plus
fixed edges, computed per batch by every backend and delivered as ``batch.bins``.

A fly scan needs each event's bin before the GPU accumulates it, and the bin
comes from a scan value -- an encoder, a delay stage, a gas-detector reading --
that lives in the CPU dgrams, not in the GPU-routed detector data. Those dgrams
are already present where every backend assembles a batch (the CPU EventManager
pass); they were simply discarded. Declaring the binning on the task lets each
backend compute the same bins the same way, so a worker is portable across
serial, MPI and Legate rather than Legate-only (which is why the earlier
``run.fly_bins()`` API was removed).

    GpuTask(factory=FlyBinCube,
            binning=Binning(detector='gasdet', field='raw.f11ENRC',
                            edges=np.linspace(0.75, 1.75, 9)),
            ...)

An event whose value is missing or falls outside the edges gets bin ``-1`` and
is counted, never dropped silently and never fatal: one stray shot must not
abort an acquisition. ``BinStats`` keeps the two causes apart so a run summary
can distinguish "the detector was damaged" from "the edges are wrong".

Host-only: NumPy in, NumPy out. No CUDA, no MPI. The device copy, when a
kernel wants one, is one extra column in the task metadata upload
(``gpu_task_batch._ensure_metadata``); ``batch.bins`` itself is a host array,
which is what a segmented accumulation needs anyway.
"""
from dataclasses import dataclass

import numpy as np

#: Bin assigned to an event with no usable scan value.
NO_BIN = -1


@dataclass(frozen=True)
class Binning:
    """Per-event bin from a CPU detector field and fixed edges.

    ``detector``  a CPU / small-data detector name, e.g. ``'gasdet'``.  It must
                  NOT be an exclusive ``gpu_det``: that routing removes the
                  stream from the CPU batch, so the value would be missing for
                  every event.  Checked by ``GpuTask.validate_detectors``.
    ``field``     dotted accessor path under the detector, e.g.
                  ``'raw.f11ENRC'``.  Resolved by getattr and called with the
                  event, as ``det.raw.f11ENRC(evt)``.
    ``edges``     ``n_bins + 1`` strictly increasing edges.  Bin ``b`` covers
                  ``[edges[b], edges[b+1])``; the last bin includes its upper
                  edge so a value exactly at the top is not lost.
    """
    detector: str
    field: str
    edges: tuple

    def __post_init__(self):
        for name in ('detector', 'field'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f'Binning.{name} must be a nonempty string, '
                                 f'got {value!r}')
        edges = np.asarray(self.edges, dtype=np.float64).reshape(-1)
        if edges.size < 2:
            raise ValueError('Binning.edges needs at least 2 entries '
                             f'(1 bin), got {edges.size}')
        if not np.all(np.isfinite(edges)):
            raise ValueError('Binning.edges must all be finite')
        if not np.all(np.diff(edges) > 0):
            raise ValueError('Binning.edges must be strictly increasing, got '
                             f'{edges.tolist()}')
        object.__setattr__(self, 'edges', tuple(float(x) for x in edges))

    @property
    def n_bins(self):
        return len(self.edges) - 1

    def digitize(self, values):
        """``values`` (array-like of float) -> int64 bins, NO_BIN out of range.

        NaN is out of range by the same rule, so a damaged reading that still
        produced a number does not land in a bin.
        """
        v = np.asarray(values, dtype=np.float64).reshape(-1)
        edges = np.asarray(self.edges, dtype=np.float64)
        # side='right' so a value ON an edge belongs to the bin above it;
        # clip the top edge back into the last bin.
        bins = np.searchsorted(edges, v, side='right') - 1
        bins = np.where(v == edges[-1], self.n_bins - 1, bins)
        bins[~np.isfinite(v)] = NO_BIN
        bins[(v < edges[0]) | (v > edges[-1])] = NO_BIN
        return bins.astype(np.int64)


@dataclass
class BinStats:
    """Why events did not get a bin, so a run summary can say which."""
    n_binned: int = 0
    n_out_of_range: int = 0
    n_missing: int = 0
    # Events of an exclusive gpu_det stream, which have no CPU dgram at all.
    # They are synthesised from GPUBAT1 after the bins for their batch were
    # computed, so bins_for_events never sees them: they take NO_BIN through
    # bins_in_event_order without ever being counted above.  Kept separate
    # because the cause is different -- not a bad scan value, but an event the
    # binning detector could not be read for in the first place.
    n_no_dgram: int = 0

    def add(self, other):
        self.n_binned += other.n_binned
        self.n_out_of_range += other.n_out_of_range
        self.n_missing += other.n_missing
        self.n_no_dgram += other.n_no_dgram
        return self

    @property
    def n_no_bin(self):
        return self.n_out_of_range + self.n_missing + self.n_no_dgram

    def __str__(self):
        return (f'binned={self.n_binned} out_of_range={self.n_out_of_range} '
                f'missing={self.n_missing} no_dgram={self.n_no_dgram}')


def resolve_field(det, field):
    """``det`` and ``'raw.f11ENRC'`` -> the callable that reads it per event."""
    obj = det
    for part in field.split('.'):
        obj = getattr(obj, part, None)
        if obj is None:
            raise AttributeError(f'Binning.field {field!r}: no attribute '
                                 f'{part!r} on the detector')
    if not callable(obj):
        raise TypeError(f'Binning.field {field!r} is not callable')
    return obj


def bins_for_events(binning, reader, events):
    """``{timestamp: bin}`` for ``events`` = [(timestamp, evt), ...].

    ``reader`` is what ``resolve_field`` returned.  A value that is None, not a
    number, or an empty array counts as missing; the first element of a
    non-scalar value is used, so an encoder array binning on its first channel
    works without a special case.  Never raises for a single bad event -- that
    is the point of NO_BIN.
    """
    stats = BinStats()
    if not events:
        return {}, stats
    ts_list, values = [], []
    for ts, evt in events:
        try:
            raw = reader(evt)
        except Exception:               # noqa: BLE001 - a bad event is NO_BIN
            raw = None
        value = np.nan
        if raw is not None:
            arr = np.asarray(raw).reshape(-1)
            if arr.size and np.issubdtype(arr.dtype, np.number):
                value = float(arr[0])
        if not np.isfinite(value):
            stats.n_missing += 1
        ts_list.append(int(ts))
        values.append(value)
    bins = binning.digitize(values)
    # Separate the two NO_BIN causes: anything not already counted as missing
    # but still unbinned fell outside the edges.
    finite = np.isfinite(np.asarray(values, dtype=np.float64))
    stats.n_out_of_range = int(np.count_nonzero((bins == NO_BIN) & finite))
    stats.n_binned = int(np.count_nonzero(bins != NO_BIN))
    return dict(zip(ts_list, (int(b) for b in bins))), stats


def bins_in_event_order(bin_map, timestamps):
    """``{ts: bin}`` -> int64 array aligned to ``timestamps``.

    The batch a kernel sees is the subbatch AFTER select_task_events has
    filtered and reordered events, so the map must be re-keyed to that order
    rather than assumed to match it.  A timestamp with no entry is NO_BIN.
    """
    if bin_map is None:
        return None
    return np.fromiter((bin_map.get(int(ts), NO_BIN) for ts in timestamps),
                       dtype=np.int64, count=len(timestamps))
