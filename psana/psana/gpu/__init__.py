"""GPU input routing and parsed-field access; no automatic calibration.

Use evt.gpu.detector(name).field(algorithm, field) for leased input access.
GpuTask callbacks process execution subbatches and publish named host results.
"""

from psana.gpu.context import GPUResult, GpuEventState
from psana.gpu.gpu_input import GpuFieldData, GpuFieldResult
from psana.gpu.gpu_task import GpuTask, GpuTaskWorker
from psana.gpu.gpu_aggregate import Aggregate, AggregateRecord
from psana.gpu.gpu_binning import Binning
from psana.gpu.gpu_task_worker import InputSpec, RunInstance, state_bytes

# Re-exported from psexp.run so an external framework can type-check
# `run.gpu_device` without importing from psana.psexp, which is internal.
from psana.psexp.run import GpuDevice


__all__ = [
    "GpuTask",
    "GpuTaskWorker",
    "RunInstance",
    "InputSpec",
    "Aggregate",
    "AggregateRecord",
    "Binning",
    "state_bytes",
    "GPUResult",
    "GpuFieldData",
    "GpuFieldResult",
    "GpuEventState",
    "GpuDevice",
]
