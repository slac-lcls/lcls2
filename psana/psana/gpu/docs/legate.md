# Legate execution (`PS_PARALLEL=legate`)

Experimental. `LegateDataSource` runs the same user `GpuTask` as the serial and
MPI paths, but schedules the big-data work as Legate GPU tasks instead of MPI
BD ranks. **User code does not change** — only how the program is launched.

This document covers how to build the environment and how to run against it.

## Building

The Legate backend needs Python 3.12 and its own psana install tree; the
default psana environment is Python 3.9 and cannot load `legate`.

```bash
# 1. create legate_env with the legate/cuPyNumeric stack (once)
source /sdf/group/lcls/ds/ana/sw/conda2-v4/inst/etc/profile.d/conda.sh
conda create -p "$PWD/legate_env" -c legate -c conda-forge \
    python=3.12 legate=26.06.01 cupynumeric=26.06.01 legate-profiler=26.06.01

# 2. add psana's own dependencies to it (once; safe to re-run)
bash psana/psana/gpu/scripts/install_legate_psana_deps.sh

# 3. build psana into install_py312/
bash psana/psana/gpu/scripts/build_py312.sh

# 4. activate for this shell
source setup_legate_env.sh
```

`legate_env` may also be a symlink to a shared environment built elsewhere;
`setup_legate_env.sh` resolves it either way.

* `install_legate_psana_deps.sh` adds the pure-Python packages psana imports
  (`amitypes`, `krtc`, `kafka-python`, …) plus `pykerberos`, which the default
  psana environment only has for Python 3.9. It does **not** create
  `legate_env` and fails if it is absent.
* `build_py312.sh` configures `builddir_py312/` and installs the C extensions
  and Python packages into `install_py312/lib/python3.12/site-packages`.
  Re-run it after changing anything compiled; pure-Python edits are picked up
  from the install tree directly.
* `setup_legate_env.sh` activates `legate_env`, puts `install_py312` first on
  `PYTHONPATH`, and puts `legate` and `legate_prof` on `PATH`. It warns if
  `install_py312` is absent and falls back to the Python 3.9 tree, which will
  not run the Legate backend.

All three live under `psana/psana/gpu/scripts/`, except `setup_legate_env.sh`,
which is at the checkout root because it must be sourced from there.

Everything below assumes `source setup_legate_env.sh` has been run.

## Running

Launch under `legate`, not `python`, and set `PS_PARALLEL=legate`:

```bash
# one GPU, single rank
PS_PARALLEL=legate legate --gpus 1 --utility 4 --fbmem 16384 script.py

# two GPUs, one rank per GPU
PS_PARALLEL=legate PS_LEGATE_RANKS=2 legate --ranks-per-node 2 \
    --launcher mpirun --gpu-bind 0/1 --gpus 1 --utility 4 --fbmem 24576 script.py
```

`PS_LEGATE_RANKS` is a guard, not a setting. psana takes the actual rank count
from Legion (`node_count`); this variable only says how many ranks you *meant*
to start, so that a launch which silently came up single-rank fails loudly
instead of having every rank yield every event. It falls back to
`SLURM_NTASKS` when unset, so under Slurm you often need not set it at all —
set it to `1` for a deliberate single-rank run inside a multi-task allocation.

Use `--launcher mpirun`. `--launcher srun` does not bootstrap a multi-rank
Legion machine with `legate_env`'s OpenMPI.

`--fbmem` is Legion's framebuffer reservation, taken out of the device before
psana sees it. psana's own batch allocations come from what is left, so a large
`--fbmem` with a large `batch_size` will fail the device budget check. Legate
stores hold only the descriptors, outputs, wave token and merged aggregates;
event data, inputs and results stay in psana's CuPy allocations outside
`--fbmem`.

### The user program is unchanged

```python
from psana import DataSource
from psana.gpu import GpuTask

ds = DataSource(exp=..., run=..., detectors=['jungfrau'], gpu_det='jungfrau',
                gpu_fn=GpuTask(fn, inputs=[...], calibconst=[...]), batch_size=20)
for run in ds.runs():
    for evt in run.events():
        evt.gpu.get('jungfrau.calib').on_cpu      # or .on_gpu
```

The same script runs under `PS_PARALLEL=none` (serial) and
`PS_PARALLEL=mpi` (MPI BD ranks) with no edits, which is how the backends are
compared. Note that `on_gpu` results are views into the wave's output store and
are valid only while that event is being handled.

### Per-event bins (`Binning`)

A fly scan declares its bin on the task; the bin is computed from a CPU
detector field at batch assembly in **every** backend and delivered as
`batch.bins`:

```python
from psana.gpu import GpuTask, Binning

task = GpuTask(fn, inputs=[...],
               binning=Binning('feespec', 'raw.f11ENRC', edges=(0.0, 0.5, 1.0, 1.5)))
```

`batch.bins` is a host `int64` array in batch-event order; `batch.bins_gpu` is
a lazy device copy. A bin of `-1` means the scan value was missing or outside
the declared edges, so the event belongs to no bin — skip those rows rather
than clamping them. The binning detector must be in `detectors=` and must not
be an exclusive `gpu_det`: `gpu_det` removes the stream from the CPU batch, so
its dgrams would not be available to evaluate the field, and `GpuTask` rejects
that combination rather than returning every bin as `-1`.

See [user_kernels.md](user_kernels.md) for the full batch surface and
`examples/fly_bin_cube.py` for a worker that accumulates a bin bank.

### GPU-merged aggregates (`Aggregate`)

Declaring an aggregate output with its full layout lets the backend merge it on
the GPU across ranks instead of reducing on the host:

```python
import numpy as np
from psana.gpu import Aggregate, GpuTask

task = GpuTask(factory=make_worker, aggregate_sink=sink,
               aggregate_outputs={'cube': Aggregate(keys=n_bins, fields={
                   'sums':   ((n_segments, 512, 1024), np.uint64, 'sum'),
                   'counts': ((1,),                    np.uint64, 'sum')})})
```

`keys` is the **number** of keys: `ctx.emit(name, key=k, ...)` must satisfy
`0 <= k < keys`, so for a binned output it is the bin count. `fields` is
`{field: (shape, dtype, op)}` giving the per-record shape of each array. Both
are validated in `Aggregate.__post_init__`, so a wrong form raises at
construction rather than mid-run. `aggregate_outputs` and `aggregate_sink` go
together — declaring one without the other is an error.

A declared aggregate needs a stateful task, at most 4 fields per output, and a
key space fixed for the run. Undeclared outputs may use the plain
`{field: op}` form and still go through the per-rank host reducer and
`aggregate_sink`.

See `examples/fly_bin_cube.py:117-123` (`declared_outputs`) for this in use.

**Sizing:** a declared output costs several times its own size in device
memory. Per GPU, for one (output, scope), with `C` = `keys * prod(shape) *
itemsize`:

| | default path | `PS_LEGATE_AGG_FOLD=1` |
| --- | --- | --- |
| accumulator (psana's share) | `C` | `C` |
| merge instance (`--fbmem`) | `C`, broadcast to every point | publish row `C` + gather tile `C` |
| merged result | `C` | `C / P` |
| **peak per GPU** | **~2C** | **~3C** |

For the example above (`n_bins=64`, `n_segments=32`) `C` is 8 GiB, so budget
~16 GiB per GPU on the default path and ~25 GiB with the fold flag, on top of
the worker banks. At 256 bins neither fits an 80 GB A100.

The fold path trades footprint for movement: each GPU pulls only the off-GPU
blocks — `(P-1)/P` of one copy — and nothing is folded from broadcast
instances. Its gather tile is `(W, P)` with `W * P == keys * prod(shape)`, i.e.
a full output, which is why its peak is higher rather than lower. That is why
it is off by default.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `PS_PARALLEL=legate` | select this backend |
| `PS_LEGATE_RANKS` | how many ranks you meant to start; checked against Legion's `node_count` to catch a launch that came up single-rank. Defaults to `SLURM_NTASKS` |
| `PS_LEGATE_WINDOW` | waves kept in flight (dispatch depth) |
| `PS_LEGATE_PIPELINE` | overlap batch assembly with task execution |
| `PS_LEGATE_PREFETCH_SMD` | read SMD on a prefetch thread |
| `PS_LEGATE_GPU_VIEW_BYTES` | size of the GPUBAT1 descriptor view; must hold one batch, `88 + bs*40 + bs*n_gpu_streams*56` bytes. Checked at startup and the error states the required size |
| `PS_LEGATE_GPU_BUDGET_FRACTION` | fraction of free device memory psana may use after `--fbmem` (default 0.85) |
| `PS_LEGATE_TIMING`, `PS_LEGATE_TASK_TIMING` | per-wave and per-task timing to stderr |
| `PS_LEGATE_GPU_TIMELINE` | per-phase timeline records |
| `PS_LEGATE_PROF_RANGES` | NVTX ranges for Nsight |
| `PS_LEGATE_SYNC_DEFAULT_STREAM` | extra default-stream sync; diagnostic only |
| `PS_LEGATE_AGG_DEBUG` | trace aggregate merging |
| `PSANA_GPU_READ_STATS=1` | per-worker read bandwidth at close, in this backend and MPI |

For a profile, add `--profile` to the `legate` command and view the result with
`legate_prof view <dir>/legate_0.prof`.

## Comparing against MPI

```bash
sbatch psana/psana/gpu/scripts/run_fly_bin_mpi_vs_legate.sh [events] [bins]
```

Runs `scripts/fly_bin_validate.py` against the same staged data under MPI and
under Legate, alternating the order between repetitions so cache state does not
favour one backend, and prints both the per-backend timings and an exact
agreement check against a CPU reference. `scripts/stage_r51_prefix.py` does the
staging and reports whether the files were warm or cold, which dominates the
measurement if ignored.

## Limits

* No bulk reads (`gpu_bulk_read`), no shared constants across ranks, and no
  admission-based subbatch splitting: a batch must fit the device budget in
  one piece.
* Up to 4 published names per task, each with a fixed per-event shape and
  dtype. These are discovered by running the task once on the first batch, on
  the coordinator's GPU with a throw-away executor; stateful instances that
  probe builds are closed without exporting.
* Fly scans bin per event, but bin *ownership* — routing an event to the GPU
  that owns its bin, so a bank need not cover every bin — is not implemented.
  Each stream keeps a bank covering all bins, which bounds how many bins a
  large detector can have.
* The `psdmint` calibration-DB certificate expired 2026-11-01. Until it is
  renewed, calibration fetches fail with a TLS error in every backend.

Further limits shared with the serial and MPI GPU paths are in
[limitations.md](limitations.md).
