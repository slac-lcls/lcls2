"""One producer callback per selected execution subbatch; no host delivery.

Borrowed inputs are read-only. All work uses the supplied stream. Register
scratch/output owners before launching work; methods expire on callback return.
"""
from dataclasses import dataclass
from math import prod
from numbers import Integral

import numpy as np

from .gpu_task import _name


@dataclass(frozen=True)
class PublicationBatch:
    """One contiguous allocation/view and its event-row mapping.

    shape includes the result-row axis. event_indices address the selected
    batch context, not original EB event indices. Stage 4 copies this group
    under its byte cap and exposes shape[1:] for each mapped event.
    """
    name: str
    array: object
    shape: tuple
    dtype: object
    nbytes: int
    lease: object
    event_indices: tuple
    timestamps: tuple


@dataclass(frozen=True)
class _PublicationRow:
    """Host row bookkeeping; constructing it performs no CUDA operations."""
    batch: PublicationBatch
    row: int

    @property
    def array(self):
        # A slice/reshape is a borrowed view, including scalar and empty rows.
        return self.batch.array[self.row:self.row+1].reshape(self.shape)

    @property
    def shape(self):
        return self.batch.shape[1:]

    @property
    def dtype(self):
        return self.batch.dtype

    @property
    def nbytes(self):
        return prod(self.shape) * self.dtype.itemsize

    @property
    def lease(self):
        return self.batch.lease


class ProducerContext:
    """Callback-scoped access to aligned inputs and batched publication.

    publish(name, array) maps array's leading axis to all selected events.
    event_indices supplies host integer row indices for sparse/mixed-shape
    publication groups. Multiple groups may use a name only on disjoint events.
    Per-event scalars use shape (N,); aggregate output uses (1, ...) with an
    explicit single event index. Return values are ignored.
    """
    def __init__(self, inputs, owners, publications, batches, lease, reserved, device):
        self._inputs = inputs
        self._owners, self._publications, self._batches = owners, publications, batches
        self._lease, self._reserved, self._device = lease, reserved, device
        self._active = True

    def _require_active(self):
        if not self._active:
            raise RuntimeError('producer context is only valid during its callback')

    @property
    def size(self):
        self._require_active()
        return self._inputs.size

    @property
    def timestamps(self):
        self._require_active()
        return self._inputs.timestamps

    @property
    def batch_event_indices(self):
        self._require_active()
        return self._inputs.batch_event_indices

    @property
    def timestamps_gpu(self):
        self._require_active()
        return self._inputs.timestamps_gpu

    @property
    def batch_event_indices_gpu(self):
        self._require_active()
        return self._inputs.batch_event_indices_gpu

    @property
    def bins(self):
        """Per-event bin (host int64) from GpuTask(binning=...), or None.

        -1 marks an event whose scan value was missing or outside the declared
        edges; it belongs to no bin and must not be accumulated.
        """
        self._inputs._require_active()
        return self._inputs.bins

    @property
    def bins_gpu(self):
        """Device int64 copy of ``bins``, or None."""
        return self._inputs.bins_gpu

    @property
    def batch_id(self):
        self._require_active()
        return self._inputs.batch_id

    @property
    def run(self):
        self._require_active()
        return self._inputs.run

    @property
    def step_generation(self):
        self._require_active()
        return self._inputs.step_generation

    @property
    def run_instance(self):
        """RunInstance(expt, runnum, begin_run_ts, ordinal): the opening of the
        run these events belong to, identical on every BD (PR #270)."""
        self._require_active()
        return getattr(self._inputs, 'run_instance', None)

    @property
    def step_scope(self):
        """The step these events were recorded in: run, index, begin_ts.

        step_generation is this scope's index; this exposes the run and the
        triggering BeginStep's timestamp alongside it (issue #153). None when
        no scope was planned for the submission.
        """
        self._require_active()
        return getattr(self._inputs, 'step_scope', None)

    def input(self, name):
        self._require_active()
        return self._inputs.input(name)

    def present(self, name):
        self._require_active()
        return self._inputs.present(name)

    def field(self, detector, algorithm, field):
        self._require_active()
        return self._inputs.field(detector, algorithm, field)

    def calibconst(self, detector, key):
        """Device array for a declared calibration constant.

        The array is the run's snapshot. psana uploads every requested
        constant once, at run setup, and does not replace or refresh it
        during the run -- including at BeginStep, which drains prior work and
        applies the host transition but does not fetch the calibration DB.
        Mutating the host-side calibration dictionary after setup does not
        update this array. One constant set per run is the supported model;
        dynamic mid-run updates are deferred (#168).

        Treat it as read-only. Write results into separate outputs -- see
        ``keepalive`` and ``publish``. This is an API contract, not enforced
        immutability: CuPy arrays carry no NumPy-style WRITEABLE flag and
        psana cannot intercept native writes. A kernel that writes here
        corrupts the values every later batch reads and, when constants are
        shared over CUDA IPC, the values every peer rank on the GPU reads.

        Raises KeyError if ``(detector, key)`` was not declared in the task's
        ``calibconst``.
        """
        self._require_active()
        return self._inputs.calibconst(detector, key)

    def segment_ids(self, detector):
        self._require_active()
        return self._inputs.segment_ids(detector)

    def keepalive(self, *owners):
        self._require_active()
        self._owners.extend(owners)

    def publish(self, name, array, event_indices=None):
        self._require_active()
        import cupy as cp
        _name(name)
        if name in self._reserved:
            raise ValueError(f'publication name {name!r} is reserved for inputs')
        if not isinstance(array, cp.ndarray):
            raise TypeError('publish requires a CuPy device array')
        if array.device.id != self._device:
            raise ValueError('publication is on a different device from the producer')
        dtype, shape = np.dtype(array.dtype), tuple(array.shape)
        if not dtype.isnative or dtype.char not in '?bBhHiIlLqQefdFD':
            raise TypeError('publication requires a native numeric dtype')
        if not shape:
            raise ValueError('publication requires a leading event-row axis; use (N,) for scalars')
        if not array.flags.c_contiguous:
            raise ValueError('publication must be C-contiguous')
        nbytes = int(array.nbytes)
        if any(n < 0 for n in shape) or nbytes != prod(shape) * dtype.itemsize:
            raise ValueError('publication byte extent disagrees with shape and dtype')
        if event_indices is None:
            indices = tuple(range(self.size))
        else:
            if isinstance(event_indices, cp.ndarray):
                raise TypeError('event_indices must be host integer indices')
            indices = tuple(event_indices)
            if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in indices):
                raise TypeError('event_indices must be host integer indices')
            indices = tuple(int(i) for i in indices)
        if shape[0] != len(indices):
            raise ValueError('publication leading axis must match event_indices or batch size')
        if any(i < 0 or i >= self.size for i in indices):
            raise ValueError('publication event index is outside the selected batch')
        if len(set(indices)) != len(indices):
            raise ValueError('duplicate publication event index')
        timestamps = tuple(self.timestamps[i] for i in indices)
        if any(name in self._publications.get(ts, {}) for ts in timestamps):
            raise ValueError(f'duplicate publication {name!r} for an event')
        batch = PublicationBatch(name, array, shape, dtype, nbytes, self._lease, indices, timestamps)
        self._owners.append(array)
        self._batches.append(batch)
        for row, ts in enumerate(timestamps):
            self._publications.setdefault(ts, {})[name] = _PublicationRow(batch, row)

    def _close(self):
        self._active = False
        self._inputs = self._owners = self._publications = self._batches = None
        self._lease = self._reserved = None


def dispatch_task(task, inputs, bindings, stream, owners, publications, batches, lease,
                  *, worker=None):
    """Invoke once for N>0; completion is recorded by EventPool after return.

    A ``function`` task is called directly. A ``factory`` task is dispatched to
    ``worker``, the instance bound to this execution stream, whose ``process``
    receives exactly the context a function would.
    """
    if not inputs.size:
        return
    if task.function is None and worker is None:
        # Loud, so a stateful declaration cannot run silently as a no-op.
        raise RuntimeError('GpuTask(factory=...) was submitted without its '
                           'per-stream worker instance')
    import cupy as cp
    reserved = set(bindings)
    for name, binding in bindings.items():
        reserved.add(name + '.raw')
        reserved.update(f'{name}.{alg}.{field}' for alg, field in binding.fields)
    context = ProducerContext(inputs, owners, publications, batches, lease,
                              reserved, cp.cuda.Device().id)
    try:
        with stream:
            if worker is not None:
                worker.process(context, stream)
            else:
                task.function(context, stream)
    finally:
        context._close()
