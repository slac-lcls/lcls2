"""A fly-scan cube as a stateful GPU task: per-bin per-pixel sums and per-bin
event counts over the WHOLE run, exported once at end_run.

Unlike a step scan (examples/step_cube.py), any event anywhere in the run can
belong to any bin, and the bank is never cleared at a step change.

Bins come from ``batch.bins`` when the task declares
``GpuTask(binning=Binning(detector=..., field=..., edges=...))`` -- a real scan
value, computed by whichever backend assembled the batch.  Without a
declaration the bin is a pseudo-random SplitMix64 hash of the event timestamp,
which a CPU reference reproduces exactly.  An event with bin -1 (scan value
missing or outside the edges) is accumulated into nothing and counted in
``stats['no_bin']``.  Runs unchanged under serial, MPI and Legate.

Two bin patterns (``burst_ns``):

  0       uniform: every event gets an independent random bin
  > 0     bursty, like a real fly scan: bin = hash(ts // burst_ns) % n_bins,
          so all events within a burst_ns time window share a bin and the
          next window jumps to another (``bin_of_timestamp``)

Two bank layouts (``cache_slots``):

  0       dense: n_bins x image uint64 per stream.  Simple; memory grows with
          n_bins (256 bins of a 32-segment Jungfrau is 32 GiB per stream).
  k > 0   resident-bin cache: k device slots per stream, LRU.  A batch whose
          bin is not resident evicts the least recently used slot: its sums
          are copied to a host accumulator for that bin (D2H + add) and the
          slot is reused.  end_run emits every bin the stream touched, once,
          from the host accumulators plus the still-resident slots.  Memory
          per stream is k x image, independent of n_bins.  With bursty bins
          evictions happen only at burst boundaries.  (ctx.emit is only
          allowed in end_step/end_run, so an eviction spills to host instead
          of emitting.)

Accumulation is segmented: the events of a batch are grouped into runs of
equal bin and each run is summed with one reduction, then added once to its
slot -- one add per distinct bin per batch, instead of an atomic scatter-add
of every event (all 20 events of a bursty batch hitting the same row).

    from functools import partial
    task = GpuTask(factory=partial(FlyBinCube, 'jungfrau', n_bins=16,
                                   burst_ns=..., cache_slots=2),
                   inputs=['jungfrau.raw'],
                   state_bytes_per_stream=FlyBinCube.state_bytes(16, 32, cache_slots=2),
                   aggregate_outputs=FlyBinCube.OUTPUTS, aggregate_sink=sink.append)

Sink records (per BD/rank, merged over that BD's streams): key = bin index;
begin_ts = None (run level); fields sums (segments, rows, cols) uint64 and
counts (1,) uint64.  Only bins a stream touched are emitted.  Several
BDs/ranks may emit a partial for the same bin: ADD records with the same key.
Integer arithmetic on raw ADC words, so a CPU reference matches exactly.
"""
from collections import OrderedDict

import numpy as np

from psana.gpu import Aggregate, GpuTaskWorker
from psana.gpu import state_bytes as _state_bytes

# SplitMix64 finalizer: a cheap, well-mixed hash.  The same constants are used
# on the GPU (cupy elementwise) and in the CPU reference.
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def bin_of_timestamp(ts, n_bins, burst_ns=0):
    """Deterministic pseudo-random bin in [0, n_bins) for numpy uint64 input.

    burst_ns > 0: events in the same burst_ns window of the timestamp's
    nanosecond field share a bin (bursty fly scan)."""
    x = np.asarray(ts, dtype=np.uint64)
    if burst_ns:
        x = x // np.uint64(burst_ns)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(30))
        x = x * np.uint64(_M1)
        x = x ^ (x >> np.uint64(27))
        x = x * np.uint64(_M2)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_bins)).astype(np.int64)


_BIN_KERNEL = None


def _bin_kernel():
    global _BIN_KERNEL
    if _BIN_KERNEL is None:
        import cupy as cp
        _BIN_KERNEL = cp.ElementwiseKernel(
            "uint64 ts, uint64 n_bins, uint64 burst", "int64 b",
            f"""
            unsigned long long x = burst ? ts / burst : ts;
            x ^= x >> 30; x *= {_M1}ULL;
            x ^= x >> 27; x *= {_M2}ULL;
            x ^= x >> 31;
            b = (long long)(x % n_bins);
            """, "fly_bin_of_timestamp")
    return _BIN_KERNEL


def bin_runs(bins):
    """Contiguous runs of equal bin in a host int array: [(bin, start, stop)]."""
    bins = np.asarray(bins)
    if bins.size == 0:
        return []
    cut = np.flatnonzero(bins[1:] != bins[:-1]) + 1
    starts = np.r_[0, cut]
    stops = np.r_[cut, bins.size]
    return [(int(bins[a]), int(a), int(b)) for a, b in zip(starts, stops)]


class FlyBinCube(GpuTaskWorker):
    OUTPUTS = {'cube': {'sums': 'sum', 'counts': 'sum'}}

    @staticmethod
    def declared_outputs(n_bins, n_segments, rows=512, cols=1024):
        """OUTPUTS with the full layout, for backends that merge on the GPUs
        (LegateDataSource): bounded keys (bins) and fixed field shapes."""
        return {'cube': Aggregate(keys=int(n_bins), keyed_by='bin', fields={
            'sums': ((n_segments, rows, cols), np.uint64, 'sum'),
            'counts': ((1,), np.uint64, 'sum')})}

    @staticmethod
    def state_bytes(n_bins, n_segments, rows=512, cols=1024, cache_slots=0):
        """Bank for state_bytes_per_stream: (dense) n_bins or (cache) k slots of
        (segments, rows, cols) uint64 sums, plus one same-sized uint64 scratch
        for a run's reduction, plus counts."""
        slots = int(cache_slots) or int(n_bins)
        return _state_bytes(((slots, n_segments, rows, cols), np.uint64),
                            ((n_segments, rows, cols), np.uint64),
                            ((slots,), np.uint64))

    def __init__(self, detector, n_bins, output='cube', burst_ns=0, cache_slots=0):
        self.detector, self.input, self.output = detector, detector + '.raw', output
        self.n_bins = int(n_bins)
        self.burst_ns = int(burst_ns)
        self.k = int(cache_slots)
        if self.k < 0 or self.k > self.n_bins:
            raise ValueError(f"cache_slots={cache_slots} must be in [0, n_bins]")
        self.sums = self.counts = self._run = None
        self.segment_ids = None
        # cache bookkeeping (k > 0)
        self._slot_of = OrderedDict()   # bin -> slot, LRU order (oldest first)
        self._free = []
        self._host = {}                 # bin -> [sums uint64, count] spilled to host
        self._touched = set()           # bins this stream accumulated
        self.stats = dict(batches=0, runs=0, evictions=0, spill_bytes=0)

    def begin_run(self, ctx, stream):
        shape = tuple(ctx.input_spec(self.input).event_shape)
        slots = self.k or self.n_bins
        self.sums = ctx.state.zeros((slots,) + shape, np.uint64)
        self._run = ctx.state.empty(shape, np.uint64)
        self.counts = ctx.state.zeros((slots,), np.uint64)
        self._free = list(range(self.k))[::-1]

    # No begin_step/end_step: a fly scan's bank lives for the whole run.

    def process(self, batch, stream):
        import cupy as cp
        images = batch.input(self.input)            # (N, segments, rows, cols) uint16
        if images is None:
            return
        bins = self._bins(batch, cp)                # host int64, NO_BIN == -1
        # Runs of equal bin, in event order.  The image data never leaves the
        # device; only the bins are host-side, to plan the runs.
        runs = bin_runs(bins)
        self.stats["batches"] += 1
        self.stats["runs"] += len(runs)
        for b, a, z in runs:
            if b < 0:
                # No usable scan value (missing, or outside the declared
                # edges): the event belongs to no bin and is not accumulated.
                self.stats["no_bin"] = self.stats.get("no_bin", 0) + (z - a)
                continue
            if b >= self.n_bins:
                # A declared Binning with more bins than this worker's bank.
                # GpuTask rejects that at declaration when an Aggregate is also
                # declared; without one there is nothing to compare against, so
                # say what is wrong rather than let self.sums[b] raise an
                # IndexError with no context partway through a run.
                raise ValueError(
                    f"FlyBinCube built for n_bins={self.n_bins} got bin {b}: "
                    f"the declared Binning has more bins than the bank")
            slot = self._slot(b, stream) if self.k else b
            # One reduction per run into scratch, then one add into the slot.
            images[a:z].sum(axis=0, dtype=cp.uint64, out=self._run)
            self.sums[slot] += self._run
            self.counts[slot:slot + 1] += cp.uint64(z - a)
            self._touched.add(b)
        if self.segment_ids is None:
            self.segment_ids = tuple(int(s) for s in batch.segment_ids(self.detector))

    def _bins(self, batch, cp):
        """Bin per batch row (int64), on the HOST.

        With ``GpuTask(binning=...)`` the backend computed it from the declared
        CPU detector field at batch assembly and it is already a host array --
        which is what ``bin_runs`` wants, so there is no D2H to pay.  Without
        it, fall back to the pseudo-random test bin computed on the device.
        """
        bins = getattr(batch, 'bins', None)
        if bins is not None:
            return bins
        return cp.asnumpy(
            _bin_kernel()(batch.timestamps_gpu.astype(cp.uint64, copy=False),
                          np.uint64(self.n_bins), np.uint64(self.burst_ns)))

    # -- resident-bin cache -------------------------------------------------
    def _slot(self, b, stream):
        slot = self._slot_of.get(b)
        if slot is not None:
            self._slot_of.move_to_end(b)
            return slot
        if self._free:
            slot = self._free.pop()
        else:
            old, slot = self._slot_of.popitem(last=False)     # least recently used
            self._spill(old, slot, stream)
        self._slot_of[b] = slot
        return slot

    def _spill(self, b, slot, stream):
        """Move a slot's contents to the host accumulator of bin b; zero it."""
        sums = self.sums[slot].get(stream=stream)          # waits for this stream only
        count = int(self.counts[slot:slot + 1].get(stream=stream)[0])
        acc = self._host.get(b)
        if acc is None:
            self._host[b] = [sums.astype(np.uint64, copy=False), count]
        else:
            acc[0] += sums
            acc[1] += count
        # Slices, not element indexing: counts[slot] is a scalar copy under
        # numpy (fill would be a no-op), a 0-d view under cupy.
        self.sums[slot:slot + 1].fill(0)
        self.counts[slot:slot + 1].fill(0)
        self.stats["evictions"] += 1
        self.stats["spill_bytes"] += sums.nbytes

    # -- export ---------------------------------------------------------------
    def end_run(self, ctx, stream):
        if self.segment_ids is None:
            return        # this stream saw no data; completion is the framework's
        if not self.k:
            for b in sorted(self._touched):
                ctx.emit(self.output, key=b, sums=self.sums[b], counts=self.counts[b:b + 1])
            return
        # cache: fold the resident slots into the host accumulators, emit each
        # touched bin once
        for b, slot in list(self._slot_of.items()):
            self._spill(b, slot, stream)
        self._slot_of.clear()
        for b in sorted(self._host):
            sums, count = self._host[b]
            ctx.emit(self.output, key=b, sums=sums, counts=np.array([count], np.uint64))
        self._host.clear()

    def close(self):
        self.sums = self.counts = self._run = None
        self._host.clear()
