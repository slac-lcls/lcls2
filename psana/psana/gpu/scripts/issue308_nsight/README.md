# Issue 308: default-stream submission barrier A/B

This prepares a small **internal EventPool probe**, using the same callback and
synthetic parsed input on two real source revisions. No production patching:

| Arm | Frozen revision | Expected slot-1 submission |
| --- | --- | --- |
| A | `0db67084677502afd81e6e2b0eb8809106d8a8cf` | Host waits for the default stream |
| B | `0df637d1cfd24fdd40307394b27ca716c6bf548c` | Enqueues without that host wait |

Both revisions already contain stage-two read admission. This comparison isolates
stage three; it does **not** exercise disk/KvikIO reads, DataSource, MPI, GDS,
installed package initialization or automatic publication D2H. Two nonblocking
slots, one process/device, one tiny synthetic event per submission, 16 MiB
framework budget, two warmup pairs and three measured pairs. No experiment data
or calibration service is required. No throughput conclusion is intended.

## User callback

The actual callback is `UserCallback` in `probe.py`, passed as
`GpuTask(callback, ['camera.raw'])`. Its body is:

```python
def __call__(self, batch, stream):
    import cupy as cp
    assert cp.cuda.get_current_stream().ptr == stream.ptr
    if self.kernel is None:  # First warmup invocation, outside capture.
        self.kernel = cp.RawKernel(SLOT_CODE, 'slot_work')
    raw = batch.input('camera.raw')
    assert batch.size == 1
    out = cp.empty((batch.size,), dtype=cp.uint32)
    batch.publish('value', out)  # Register ownership before launching.
    self.kernel((1,), (1,), (raw, out, self.ticks))  # Inherits slot stream.
```

`slot_work` spins for approximately 40 ms on **one thread in one block**, then
writes `out[0] = raw[300] + 1`. Its small occupancy leaves GPU resources for the
other slot. `clockRate` sets an approximate delay; actual durations must be read
from the trace because GPU clocks vary. Constructor state is host-only.

Normal CuPy calls here already inherit the assigned stream. To expose the old
barrier reproducibly, **the harness**, outside the callback, deliberately does:

```python
submit_slot0()
with cp.cuda.Stream.null:
    default_background((1,), (1,), (independent_scratch, background_ticks))
submit_slot1()
```

The background kernel lasts approximately 150 ms. Its buffer is separate from
all inputs/results and retained until its explicit drain. A synchronizes that
stream inside the second submission, delaying the launch of slot 1. B can enqueue
slot 1 while slot 0 and the background are still executing. This is a CPU wait
removal; the old null synchronization was not a device-wide join of nonblocking
streams. User callbacks are identical in A and B.

## Prepare and launch on Perlmutter

Use the implementation checkout (the one with these scripts and `install_psana`):

```bash
cd /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/implementation
export ISSUE308_REPO="$PWD"
export PATH="/global/u2/m/monarin/.conda-envs/psana-build/bin:$PATH"

# Login-node check: exports frozen sources and verifies both sets of imports.
python psana/psana/gpu/scripts/issue308_nsight/compare.py \
  --prepare-only --output ../nsight/preflight-user-01

# Check allocation balance before submitting (alert if personal/project <20%).
iris user "$USER" --json
export ISSUE308_OUTPUT="$PWD/../nsight/profile-user-01"
sbatch psana/psana/gpu/scripts/issue308_nsight/run.sbatch
```

Choose a **new output directory** each time; existing directories are rejected.
The batch wrapper requests one GPU, one process, eight CPUs, five minutes,
`lcls_g` premium. It uses CUDA 12.9 and the existing psana-build environment.
No native rebuild is needed. `nsys` must be on PATH. For a second, reversed-order
check, use a new output directory and append `--order BA` to `sbatch`.
To run within an existing GPU allocation with that environment configured:

```bash
python psana/psana/gpu/scripts/issue308_nsight/compare.py \
  --output ../nsight/profile-interactive-01
```

The driver runs separate Python processes with:

```text
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
  --capture-range=cudaProfilerApi --capture-range-end=stop -o <arm> ...
```

Only the measured pairs are captured. Warmup includes fixture parsing, both slots,
kernels, allocations, gather and callback dispatch. Cyclic GC is disabled during
capture. Each pair ends with FIFO retirement and a background drain, so no work
from an earlier pair remains. Copies/checks occur only after both submissions,
inside `pool.flush()`'s yielded record, after its producer stream is synchronized
and before ownership is released. The expected scalar is checked in both slots.

## What to inspect

Open `A.nsys-rep` and `B.nsys-rep` in Nsight Systems. Expand NVTX, CUDA API and GPU
kernel rows; zoom into each `measure/pairN`. The ranges are `submit/slot0`,
`inject/default_background`, `submit/slot1`, `retire/ordered_and_check` and
`drain/default_background`. GPU kernels are named `slot_work` (two launches) and
`default_background` (one launch).

For **each pair**, check these criteria:

1. JSON says background was pending immediately before slot-1 submission; both
   results equal the reference. If not, the pair is invalid.
2. A: `submit/slot1` contains a legacy-stream `cudaStreamSynchronize` covering the
   remaining background duration. Slot-1 `slot_work` starts after background ends.
3. B: neither submit range contains a host stream/event/device synchronization;
   slot-1 `slot_work` starts before background ends. JSON normally reports
   `background_pending_after_slot1=true` in B and false in A.
4. To additionally establish **slot concurrency**, the slot-0 and slot-1
   `slot_work` intervals must have positive overlap on two distinct stream rows:
   `max(start0, start1) < min(end0, end1)`. Follow launch/API correlation to the
   stream handles recorded in JSON; Nsight row IDs are not CUDA pointer values.
5. Inspect the critical interval from slot-0 submit to slot-1 return for
   `cudaMalloc`, `cudaFree`, `cudaHostAlloc`, `cuModuleLoad`, JIT or other blocking
   work, including synchronous memcpy/memset, pageable transfers, and unexpected
   legacy-stream work (excluding the deliberately injected kernel and A's known
   barrier). Record suspect calls with CUDA correlation IDs.
   Such contamination makes the pair inconclusive; investigate/warm it
   before claiming success. Expected waits in the later retirement/copy/drain
   ranges are allowed. If B has no submit wait but kernels do not overlap, report
   those as two separate findings; inspect CPU launch gaps and GPU scheduling.

Host submission durations and pending queries are diagnostics, not proof of GPU
kernel overlap. No elapsed-time threshold is asserted in pytest. The script saves
`timeline_verdict=uninspected` until a human actually checks the reports.

## Artifacts and source isolation

The output contains `A.nsys-rep`, `B.nsys-rep`, per-arm logs/JSON, `summary.json`,
`commands.json`, and full Git-exported `A/` and `B/` source snapshots/manifests.
The prepare-only mode creates the same provenance artifacts without reports or
device measurements. A minimal `psana.__path__` shim searches each frozen source
first and the named installed prefix for native extensions; it skips top-level
`psana.__init__`. Every imported psana Python module and native extension gets a
path/hash check. The arms must match except `psana.gpu.gpu_stream`; the actual
loaded submit AST is checked for the expected barrier. The identical fixture
comes from `test_batched_gather.py`. This is deliberately source-isolated testing,
not proof that a user installation selected the right package.

The driver pins `CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=0` and
`CUDA_LAUNCH_BLOCKING=0` and records relevant environment values, runtime/device,
stream handles, revision, harness hash, outputs, and per-submit host times.
There is no performance verdict if Nsight fails, a source mismatch occurs, or
output checks fail. Inspect the log of the failed arm.

## Follow-up full-pipeline test

This probe does not test read-issue/read-wait ordering or publication backpressure.
A separate stage-one versus stage-two DataSource trace must show multiple read
issues before the first read wait. For a later full-pipeline slot-overlap test,
set `gpu_d2h_pinned_bytes` to cover page-rounded outstanding publication groups
across names/slots/retained events, with reusable cached blocks of adequate size.
Zero, exhausted capacity, oversized groups, or unsuitable cached blocks can cause
a blocking publication copy before the next submission. Sufficient pinned capacity
permits overlap; it does not guarantee it.
