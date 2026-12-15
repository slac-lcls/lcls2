# Issue 308: same script, two installed builds

Run the **identical probe script** after sourcing each of two independently built
installations. Each arm has its own detached checkout, native build directory,
Python/native install and generated activation script:

| Arm | Commit | Expected slot-1 submission |
| --- | --- | --- |
| A | `0db67084677502afd81e6e2b0eb8809106d8a8cf` | Waits for the default stream |
| B | `0df637d1cfd24fdd40307394b27ca716c6bf548c` | Enqueues without that host wait |

Conceptually the runner does this, with each arm in a fresh shell:

```bash
(source A/install_psana/activate.sh; nsys profile ... python /same/path/probe.py ...)
(source B/install_psana/activate.sh; nsys profile ... python /same/path/probe.py ...)
```

This supersedes the earlier source-shim approach. Normal `import psana` executes
installed package initialization. No module injection, Python path fallback or
source-tree test import is used. The workload remains a small internal EventPool
probe, not a DataSource/file-read/MPI/GDS throughput test. Automatic publication
D2H is not exercised. Two slots, one process/device, one tiny synthetic event per
submission, 16 MiB framework budget, two warmup pairs and three measured pairs.

## Run the prepared pair

The prepared builds are in `../nsight-builds/pair-02` relative to the implementation
checkout. Their source/native compilation and host preflight do not constitute a
GPU profile. To run:

```bash
cd /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/implementation
export ISSUE308_REPO="$PWD"
export ISSUE308_BUILDS="$PWD/../nsight-builds/pair-02"
export PATH="/global/u2/m/monarin/.conda-envs/psana-build/bin:$PATH"

# Optional host-only import verification; choose a new output directory.
python psana/psana/gpu/scripts/issue308_nsight/compare.py \
  --builds "$ISSUE308_BUILDS" --prepare-only --output ../nsight-builds/preflight-user-01

iris user "$USER" --json  # Check allocation balance before submitting.
export ISSUE308_OUTPUT="$PWD/../nsight-builds/profile-user-01"
sbatch --output="${ISSUE308_OUTPUT}.slurm-%j.out" \
  psana/psana/gpu/scripts/issue308_nsight/run.sbatch
```

The wrapper requests one GPU, one process, eight CPUs, five minutes, `lcls_g`
premium, using CUDA 12.9 and the existing psana-build environment. It runs A then B
and saves `A.nsys-rep`, `B.nsys-rep`, per-arm logs/JSON, build manifests,
`commands.json` and `summary.json`. Existing output directories are rejected.
The Slurm log is `${ISSUE308_OUTPUT}.slurm-JOBID.out`, beside the report directory.
Nsight IPC, CuPy cache, and report conversion use a private `mktemp` directory
under node-local `/tmp`: compute-node `/global` failed shared mmap during startup
and report conversion. On exit, the wrapper copies all collected artifacts
(including partial-run logs) into `ISSUE308_OUTPUT`, then removes its private
temporary directory. Reports appear there when the job exits; watch the Slurm
log while it runs. A failed copy makes the job fail and retains the local files
for recovery while the node remains accessible. Commands recorded in JSON retain
the original, temporary output paths. Forced termination can bypass this cleanup.
For a reversed-order run, choose a new output and append `--order BA` to `sbatch`.
Within an existing GPU allocation with the same environment configured, run
`bash psana/psana/gpu/scripts/issue308_nsight/run.sbatch` with the same exported
variables to retain local staging and artifact copying.

## Build a new pair if needed

Do this on a login node. Each checkout uses its own pinned build_psana.sh, with
`-j 8 -t debugoptimized`, no --with-cuda, and fresh default build/install directories.
No native extensions are copied or shared between A and B.

```bash
source ~/goodstuffs/bashrc
source ~/psana-nersc/activate_psana_build_env.sh ~/.conda-envs/psana-build
bash psana/psana/gpu/scripts/issue308_nsight/build_pair.sh \
  "$PWD" "$PWD/../nsight-builds/new-pair"
```

This rejects an existing pair directory. A failed build leaves logs/worktrees for
inspection; use a new pair after repairing the environment. `build-A.log` and
`build-B.log` contain full build output. Manifests live outside the clean worktrees.
Build parity includes normalized Meson options, compiler versions, Conda/Python,
source cleanliness and the common fixture's origin blob. Native binary hashes
may differ because these are independent builds with different absolute paths.

## Identical user callback and workload

`UserCallback` in `probe.py` is supplied to `GpuTask(callback, ['camera.raw'])`.
Its measured work inherits the assigned stream:

```python
raw = batch.input('camera.raw')
out = cp.empty((batch.size,), dtype=cp.uint32)
batch.publish('value', out)
self.kernel((1,), (1,), (raw, out, self.ticks))
```

The one-thread `slot_work` kernel delays approximately 40 ms then writes
`out[0] = raw[300] + 1`. It leaves GPU capacity for the other slot. The callback's
lazy RawKernel cache is a single-process probe convenience; stateful application
code should use `GpuTask(factory=...)` and initialize per-worker CUDA state through
the lifecycle/ctx.state API. Do not create device arrays in host-only declarations.

To expose the old barrier, the harness separately injects an independent ~150 ms
default-stream kernel between the two submissions:

```python
submit()  # slot 0
with cp.cuda.Stream.null:
    background((1,), (1,), (scratch, background_ticks))
submit()  # slot 1
```

Background scratch is independent of all inputs/results and retained until its
drain. A host-waits inside slot-1 submission; B can enqueue slot 1 while slot 0
and the background are still executing. A null-stream synchronize is not a
join of all nonblocking streams. Normal callback work already inherits its slot.
Clock-based delays are approximate; read actual durations from the GPU timeline.

## Timeline criteria

The runner uses `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
--capture-range=cudaProfilerApi --capture-range-end=stop`. Initialization, import
checks, fixture upload, kernels and both slot warmups precede capture. Cyclic GC
is disabled during capture. Each measured pair ends with FIFO retirement and a
background drain. Exact outputs are checked only inside pool.flush()'s yielded
record, after its producer synchronization and before release.

Open both reports and expand NVTX, CUDA API and GPU kernel rows. For each
`measure/pairN`, inspect `submit/slot0`, `inject/default_background`, `submit/slot1`,
`retire/ordered_and_check` and `drain/default_background`:

1. Require JSON `background_pending_before_slot1=true` and exact outputs.
2. A: `submit/slot1` contains a legacy-stream cudaStreamSynchronize covering the
   remaining background duration. Slot-1 `slot_work` starts after background ends.
3. B: neither submit contains a host stream/event/device synchronize, and slot-1
   `slot_work` starts before background ends. The after-submit pending flag is a
   diagnostic (normally A=false, B=true), not a performance assertion.
4. Claim slot concurrency only if the two `slot_work` intervals overlap:
   `max(start0,start1) < min(end0,end1)`. Match stream handles through launch/API
   correlation; Nsight row IDs need not equal the recorded CUDA pointer values.
5. Treat unexpected malloc/free/host allocation, module load/JIT, synchronous
   memcpy/memset, pageable transfers or other blocking work between slot-0 submit
   and slot-1 return as contamination. Mark the pair inconclusive and record
   correlation IDs. Expected nonblocking APIs include pending cudaStreamQuery,
   event create/record, stream-wait-event, and pinned H2D gather-map transfers.

The later diagnostic D2H uses the legacy stream, so its background wait can appear
inside `retire/ordered_and_check`; the explicit background drain can then be short.
These waits occur after both submits. Host durations alone do not prove kernel
overlap. `timeline_verdict` stays `uninspected` until the reports are examined.

## Installed-build provenance

Each arm starts with cleared PYTHONPATH and a fixed Conda/CUDA library search path,
then sources its generated activate.sh. Inherited install_psana/bin entries are
removed. The probe records normal `psana.__file__`, every imported psana module's
installed path/hash, the loaded submit AST barrier, and actual native loader maps.
All framework extensions and mapped framework libraries must belong to that arm
and match its manifest. Python module sets/hashes must agree across arms except
`psana.gpu.gpu_stream`; native extension names must agree, but binary hashes may
differ. The same harness and shared `probe_fixture.py` hashes are recorded in both.
The fixture derives from unchanged test_batched_gather.py lines 2-100, omitting
pytest-only helpers; each build records that identical source blob.

PS_PARALLEL=none, CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=0 and CUDA_LAUNCH_BLOCKING=0
are pinned. Logs record mpi4py import state and relevant environment settings.
Installed Python bytes are checked against tracked source at clean pinned HEAD;
pycache is excluded. Unrecognized generated Python files are rejected.

## Separate follow-ups

Read-issue/read-wait ordering needs a stage-one versus stage-two full-pipeline
trace. Publication overlap needs enough `gpu_d2h_pinned_bytes` for page-rounded
outstanding groups and reusable cached blocks of sufficient size. Zero/exhausted
capacity, oversized groups or unsuitable cached blocks can trigger a blocking
copy before the next submit. Sufficient capacity permits overlap, not guarantees it.
