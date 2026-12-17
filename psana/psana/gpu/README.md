# psana2 GPU pipeline

Psana reads selected detector streams into GPU memory, parses XTC on the device,
and runs user algorithms inside the pipeline. A host-only `GpuTask` declares
inputs and calibration constants. Psana invokes it once per selected execution
subbatch and delivers its named outputs through ordinary `psana.Event` objects.
The algorithm can live in your driver script or an external module.

## Quick start: a batched user kernel

This example reduces each Jungfrau raw frame to a uint64 pixel sum. It sums raw
ADC words, including gain bits; it is a scheduling example, not calibration.

```python
from contextlib import closing
from psana import DataSource
from psana.gpu import GpuTask


def pixel_sum(batch, stream):
    import cupy as cp  # CUDA is initialized only on the worker
    result = cp.empty(batch.size, dtype=cp.uint64)
    batch.publish("pixel_sum", result)  # retain before submitting work
    cp.sum(batch.input("jungfrau.raw"), axis=(1, 2, 3),
           dtype=cp.uint64, out=result)


ds = DataSource(
    exp="mfx100848724", run=51, dir="/sdf/data/lcls/ds/prj/public01/xtc",
    detectors=["jungfrau"], gpu_det="jungfrau",
    gpu_fn=GpuTask(pixel_sum, inputs=["jungfrau.raw"]),
    # GPU default is 20. Tune for your kernel work and memory needs;
    # good scaling requires investigating batch size on your GPU/BD layout.
    batch_size=20,
    max_events=100,
)
for run in ds.runs():
    with closing(run.events()) as events:
        for evt in events:
            print(evt.timestamp, evt.gpu.get("pixel_sum").on_cpu)
```

The callback runs with the supplied CUDA stream already current, before public
event delivery. Ordinary CuPy operations in `process()` or a function callback
do not need an additional `with stream:`. Keep task declarations, factories and
constructors host-only (no CUDA allocations or launches); allocate persistent
worker device state in `begin_run` through `ctx.state`. Execution submission has
no explicit default-stream join. Stock KvikIO's CPU-fallback copies can still
wait for legacy default-stream work. Helpers that explicitly use another stream
must manage dependencies and storage lifetimes.

Automatic result copies use `gpu_d2h_pinned_bytes` (64 MiB per BD by default).
Allow enough reusable pinned capacity for outstanding publication groups to avoid
a blocking copy that delays the next subbatch. Retained events and cached block
sizes also affect capacity; see [output staging](docs/user_kernels.md#publish-and-consume-results).

`batch_size` defaults to **20 with GPU routing** (`gpu_det` or `hybrid_det`),
with or without a `GpuTask`, and **1000 for CPU-only runs**. An explicit value
overrides the default. This setting applies to the entire DataSource, including
CPU detectors in mixed runs; memory admission and tails can produce smaller GPU
execution subbatches. The latest JF staging and user-kernel scaling campaigns
used 20 explicitly. The best batch size depends on the kernel work, scratch/output
memory and GPU/BD layout; good scaling requires investigating these together.
Other values still need workload-specific validation; 20 is a starting point,
not a universal optimum. `gpu_bulk_read` controls file-read grouping
independently. Omitting `gpu_fn` stages/parses inputs without automatic
calibration or output copies.

The same experiment/run interface supports serial and MPI execution. MPI GPU
initialization belongs to BD workers; keep CUDA imports/allocation out of module
initialization. Use the site's built psana/CuPy/KvikIO environment.

BD worker count is a residual of the launch, not a setting:
`bd = ranks - PS_SRV_NODES - 1 - PS_EB_NODES`, so ask for more by launching
more ranks.

```bash
export PS_EB_NODES=1
srun -n 6 --gres=gpu:a100:2 python my_analysis.py   # 1 smd0 + 1 eb + 4 bd
```

Those 4 BD workers split 2-and-2 across the visible GPUs, each pair claiming
half its card. Workers sharing a GPU are discovered by device identity rather
than EB-group arithmetic, so
[multi-EB accounting](docs/limitations.md#multi-eb-device-accounting) is
supported. Confirm placement
from the per-rank log line (`peers=` is the figure that has to match the
device's real membership); see
[device placement and shared constants](docs/device_placement_and_shared_constants.md)
for the worked examples.

## Read next

| Document | Purpose |
| --- | --- |
| [Current design](docs/design.md) | Serial/MPI flow, read groups, batching, ownership, budgets and cleanup |
| [User kernels](docs/user_kernels.md) | Inputs, constants, scratch, publication, results and external science examples |
| [GPU XTC parser](docs/gpu_xtc_parser.md) | Configure tables, device locators and segment-preserving field access |
| [Alignment callpaths and lifetime](docs/issue159_callpath_and_lifetime_walkthrough.md) | Worked buffer/lease examples and historical alignment implementation |
| [Limits and open work](docs/limitations.md) | Supported scope, configuration restrictions and unresolved issues |
| [Read/staging performance](docs/performance/read_staging.md) | Latest full JF and partial JF+feespec cold/warm, bulk off/on matrices |
| [User-kernel performance](docs/performance/user_kernels.md) | Matched scheduling comparison and calibration/integration scaling |
| [CPU/GPU complexity](docs/complexity.md) | Measured code size and responsibility comparison |
| [Device placement and shared constants](docs/device_placement_and_shared_constants.md) | Peer discovery by device identity, per-device budgets and CUDA-IPC constant sharing |

For calibrated images use [calibrate_jungfrau.py](examples/calibrate_jungfrau.py).
For state that survives the run -- a per-step sum bank -- see
[step_cube.py](examples/step_cube.py) and [stateful tasks](docs/user_kernels.md#stateful-tasks).
For calibration followed by radial integration in one callback use
[integrate_jungfrau.py](examples/integrate_jungfrau.py). Their user-owned algorithm
modules have no psana imports. See the [example requirements](docs/user_kernels.md#science-examples)
before choosing calibration policy or bin geometry.

## Validation and documentation policy

The accepted runtime and science examples are recorded at `6ba5fa586`; acceptance
and documentation were completed through `fa40ec52a`. The suites passed 608 main
CPU tests, 5 longer MPI tests, 173 A100 tests, and 18 public MPI cases, including
four expected callback-error aborts. Details and job IDs are in
[design validation](docs/design.md#validation) and the
[acceptance manifest](docs/performance/evidence/acceptance.json).

Current design and API pages describe the source, not development stages. The
performance pages identify their measured revisions and workloads; those rates
are not universal guarantees. Completed stage plans, handoffs and older reports
live in [Git history](https://github.com/slac-lcls/lcls2/tree/fa40ec52a/psana/psana/gpu/docs).
New measurements replace the relevant current report while preserving compact
provenance. [AMI integration](docs/proposals/ami_integration.md) remains a separate
proposal, not an implemented interface.
