# Perlmutter shared psana2-gpu build — task transfer, 2026-12-18

Create a project-readable psana2-gpu installation on Perlmutter, with an absolute
activation path and a small working example that Mona can share with colleagues.
Use the issue308 concurrency branch below. This is a separate task from the
ongoing A/B performance regression; do not modify its checkouts, environments,
source pins, jobs, or evidence.

## Source and scope

- Repository: https://github.com/slac-lcls/lcls2.git
- Branch: `fix/gpu-stream-readiness-308`
- Pushed source pin: `486579d2793f04fe5ca22ddcc6a9646099e18ba8`.
- Fetch the branch and verify that it contains this pin. Build this revision,
  or a later tip after verifying and recording any differences. The commit
  adding this handoff changes documentation only.
- This branch includes the GPU concurrency fix on top of `features/psana2-gpu`;
  do not use the old `ad27ccad8` baseline install as the new shared runtime.
- Keep stock KvikIO. The experimental C build changed KvikIO's private copy
  streams and was explicitly rejected by the user. Do not copy that dependency
  overlay or rebuild KvikIO with that patch.
- Keep FIFO collection/submission/refill/retirement and public event ordering.
  No runtime redesign is requested in this shared-build task.

The fix admits reads into free slots and replaces the unconditional null-stream
submission barrier with producer-readiness dependencies. User callbacks run with
their assigned execution stream current. Stock KvikIO CPU-fallback ordering,
waiting to reuse occupied slots, and blocking publication when pinned capacity
is insufficient remain possible; do not advertise a wholly wait-free pipeline.

## Jana's request and existing example

The SDF task `01a24784-abdf-7e61-94df-6f306e1a12a6` contains Jana's December 18
email forwarding NERSC's request for additional LCLS GPU work over the holidays.
Mona wants colleagues to activate psana2-gpu and try example 03. Jana mentioned
repeated robustness/resiliency jobs, but this handoff covers the shared build
and finite validation jobs, not a recurring campaign or sending email.

Existing Perlmutter demo files:

```text
/pscratch/sd/m/monarin/agent-work/lcls2/xpp-holiday-demo-20261218
```

Read its `environment.sh`, `03_gpu_task_batch.py`, `check_example.py`,
`validate.sbatch`, and validation receipts. Copy/adapt the
example and checker into this task's own workspace; preserve the original demo.
The old wrapper selects a private baseline build and is not suitable for
distribution unchanged.

Example 03 uses `mfx100848724`, run 51, Jungfrau raw-word sums (`uint64`),
`batch_size=4`, `n_gpu_streams=2`, `max_events=1000`, calibration loading skipped,
and no monitoring helper. Raw words include gain bits; these are not calibrated
science results. The existing 37-event check passed on four GPUs/six MPI ranks
(one SMD0, one EB, four BDs), job 63439301: all timestamps and sums matched CPU.
That result belongs to the old baseline, not the new shared build. Retain the
observed MPICH pending-communicator-reference diagnostic in new run reports.

Staged dataset:

```text
/pscratch/sd/p/psdatmgr/psdm/mfx/mfx100848724/xtc
```

The prior task found restricted ancestor traversal (`ps-data` group and named
user ACLs); descendant `lcls` permissions alone do not establish access. Check
access for intended users and identify any data-owner action needed. Do not
change psdatmgr data permissions or initiate a new data transfer as a shortcut.

## Build and sharing requirements

1. Read local AGENTS/storage and psana-perlmutter skill instructions. Use a new
   task-owned scratch workspace, suggested root:
   `/pscratch/sd/m/monarin/agent-work/lcls2/issue308-shared-build-20261218`.
   Inspect existing worktrees/status first; preserve active environments.
2. Identify an appropriate durable, project-readable software location and
   authorized group from the existing site layout. Build a versioned candidate
   there, or stage on scratch and reinstall correctly at the final prefix.
   Do not assume moving a Conda/Meson installation is relocatable. Do not
   overwrite an existing default release. If no authorized shared location can
   be established, finish the staged build and report the exact missing choice.
3. `/pscratch/sd/m/monarin` is private (0700); do not open that parent to make
   the demo work. The complete runtime dependency chain must be accessible:
   Python environment, native libraries, CuPy/CUDA helpers, scripts, and all
   ancestor directories. A public wrapper pointing into private scratch fails
   this requirement. Use per-user writable caches and output directories.
4. Build on a login node using the checkout-local Meson `build_psana.sh` flow
   and a compatible Perlmutter environment. Inspect helper options first;
   record source/build/install paths, dependency versions, modules and commands.
   Do not copy SDF native binaries or modify the active A/B dependency stack.
   The old demo's CuPy 14.0.1/KvikIO 26.10/Cray MPICH stack is a reference, not
   permission to mutate or silently depend on its private environment.
5. Supply a self-contained Bash activation entry point using the final absolute
   paths, with no dependency on Mona's personal shell startup. Verify Python,
   psana/native-library, CuPy and KvikIO provenance after activation, including
   from a fresh shell. Record stock KvikIO provenance and actual I/O mode.
   Keep `SIT_PSDM_OFFSITE` unset and use the site's working calibration URL:
   `LCLS_CALIB_HTTP=https://pswww.slac.stanford.edu/calib_ws/`.

## Verification and deliverables

- Run GPU work in a compute allocation. Before submission check current Iris
  allocation balances; December 18 email numbers are historical. Follow Mona's
  `lcls_g`/premium preference for these finite qualification jobs, with short
  walltimes. Do not prescribe premium automatically for everyone's holiday
  campaigns. Verify `srun --mpi=list` and the selected MPI launcher.
- Verify imports and device execution from the final install. Re-run the small
  CPU-reference comparison and example 03 on four GPUs/six ranks, with explicit
  placement (`--gpu-bind=none` for psana device assignment). Record per-BD device
  identities, timestamps, sums, event counts, job IDs and scheduler exit status.
  Keep two execution streams. Include a focused regression exercising the
  issue308 readiness/submission behavior; example 03 alone does not prove overlap.
- Check that activation and runtime dependencies are accessible to an intended
  ordinary project user. If a second-account execution cannot be obtained,
  report it as pending rather than claiming cross-user readiness. Distinguish
  shared software readiness from experiment dataset access.
- Publish a concise README with absolute activation/example/Slurm commands,
  expected output, data-access prerequisite, GPU and pinned-memory settings
  (including defaults resolved by the installed version), per-user cache/output
  locations, version/source pin, and known limitations. Keep the simple example
  easy to copy into a user's own workspace. Save a build manifest and compact
  validation receipts durably; retain bulky logs on scratch.
- Return the final shared prefix, activation path, example path, source commit,
  dependency versions, job results, and remaining access requirements. Do not
  email Jana or announce general availability until Mona asks to send that reply.

## Existing validation and independent performance task

`validation/issue308-correctness/README.md` records the SDF qualification:
2,055 GPU tests passed, 471 other CPU tests passed with five existing skips,
and all nine byhand tests passed. Two known CPU slow-test problems remain and
were accepted by the user for proceeding to performance testing. These are
SDF/stock-KvikIO-24.08.02 results, not qualification of a new Perlmutter stack.

The separate performance task's transfer is:

```text
/pscratch/sd/m/monarin/agent-work/lcls2/issue308-performance-20261217/transfer/TASK.md
```

Its runtime B pin is `8a560b9f03f2afc8b75254ce96500390b5f35a4e`; subsequent
commits through the shared-build source pin contain validation/planning records,
not additional production changes. Performance acceptance is still being
evaluated by that task. Do not repin it to this shared build or claim its A/B
result is known. Coordinate any unexpected runtime change with Mona before
altering the candidate under qualification.
