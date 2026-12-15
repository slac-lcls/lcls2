# Stage-three validation

Base: 0db670846 (stage two). Production/test implementation:
0df637d1cfd24fdd40307394b27ca716c6bf548c. Revised plan passed independent review
at 84754f6cd; the remaining documentation wording finding was implemented.

## Host checks

- Baseline: both new EventPool regressions fail on the old implementation because
  two submissions make two null-stream joins. Both owned-parser and preparsed-window
  routes use the real EventPool/InputWindow and simulated CUDA dependencies.
- Source GPU unit suite: 1489 passed, one slow test deselected.
- Actual installed-package GPU unit suite: 1489 passed, one slow test deselected.
- Serial controller/transition/group/close regressions: 79 passed (PS_PARALLEL=none).
- git diff --check: pass.
- Initial candidate source run: 1488 passed, one failure in benchmark instrumentation
  expecting two synchronization sites. Updating the expected count to the single
  remaining exception drain resolved it. No test assertion was removed.

Commands use the source/installed runners from validation/issue308-stage1 with
ISSUE308_SOURCE=$PWD, MPICH_GPU_SUPPORT_ENABLED=0 and Python3.9.20 in psana-build.
Both full unit suites use -m 'not slow'; unit runs use PS_PARALLEL=mpi. The serial
subset uses test_gpu_process_batch_transitions, test_gpu_serial_close,
test_gpu_transition_order, test_gpu_concurrent_admission, test_gpu_group_runtime.
Host MUNGE warnings and build-activation shell warnings occurred; tests and
Python-only install completed successfully. Logs are in evidence/ and ../stage3.

## Device checks

Job 63255160 ran the installed package on A100-SXM4-40GB, CuPy13.6.0,
CUDA12.9, Python3.9.20, one process/device 0. The script checked source/install/Git
identity for seven relevant modules against code SHA 0df637d1c. KvikIO reports
CPU fallback: no direct-GDS claim. Requested one GPU/eight CPUs, lcls_g premium,
ten-minute limit; actual allocation is in device-accounting.txt.

89 tests passed, including the new two-slot arithmetic/current-stream/restoration
test; real producer/gather/task-field/constant tests; callback and completion-record
failure cleanup; D2H failure quarantine and reuse; grouped/per-dgram read admission;
shared windows; worker lifecycle stream assertions; steps and retained outputs.
Nine additional serial DataSource cases failed before pipeline execution because
they hardcode an unavailable SDF directory. The original failure log is retained.

The follow-up script run_site.sbatch runs ONLY those nine cases in serial mode.
run_site_tests.py changes only the exact SDF directory argument for mfx100848724
run51 to /pscratch/sd/p/psdatmgr/psdm/mfx/mfx100848724/xtc, verifying max_events<=7.
No test assertions or processing behavior are replaced. Job 63255339 passed all
nine cases in 7.28s on the same code SHA; source/install/Git identity again passed.
It used A100-SXM4-40GB, CuPy13.6.0/CUDA12.9, KvikIO CPU fallback, one serial
process and the same requested resource shape. Both allocations provided a full
four-GPU/128-CPU node, although only device 0 was used. See accounting and logs.
Across the two jobs, all 98 selected cases passed (89 fixture/device tests plus
nine serial public-path tests); the original job's missing-path failures are not
reported as a clean pass.

## Boundaries

No physical kernel-overlap, latency, speedup, Nsight timeline, direct-GDS or
multi-rank end-to-end measurement. The new host test proves absence of explicit
submission joins, not absence of all possible CUDA allocation/runtime stalls.
The GPU test proves exact output and stream selection, not simultaneous execution.
Ordered retirement/FIFO submission, raw-read waits, publication fallback and
consumer completion safety remain unchanged. Production RequestedConstants uses
a budgeted setup upload; internal unbudgeted standalone users need explicit ordering.

Independent implementation review passed at
`9de1d629f73eeafe7f03ae195a025c8ad47d3821` with no blocking findings. Two optional
coverage suggestions are explicitly deferred in implementation-response-01.md.
The production code and tests remain at `0df637d1c`; final record commits contain
review/evidence only. This stage is committed locally on
`fix/gpu-stream-readiness-308`, not pushed.
