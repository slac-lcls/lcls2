# Stage-one validation

Base: `ad27ccad866b4f2b6c11e3b8a60522a83854d4de`.
Implementation: `fix/gpu-submission-ownership-308`.

The matching-base unit suite passed 1451 tests (one slow test deselected).
The candidate suite passed 1467 tests (same deselection), including new ownership,
reservation, cancellation, partial-pressure, completed/unknown read failure,
quarantine and cleanup cases. The actual installed package passed the same 1467
unit tests. Serial-mode step-lifetime, service, iterator-close and grouped-runtime
regressions passed 51 tests. `git diff --check` passed.

Python 3.9.20, pytest 8.3.3. A fresh isolated Meson build supplied native extensions;
Python-only refresh installed the candidate. The source test runner reports both
Python source paths and its matching native fallback. The installed test runner
loads the real installed psana package and adds source only to find uninstalled
`psana.tests` helpers. Both report manager/pool import provenance.

Initial attempts using the older native install failed two EventBuilder
ABI-dependent tests. Those were resolved by the matching build, before production
edits. An initial installed-suite attempt could not import `psana.tests`, which is
not installed; the test-only source path addition resolves that without replacing
installed production modules. Successful sandbox host runs emitted MUNGE warnings;
all reported pass counts came from exit-zero test runs.

GPU job 63197118 requested one GPU and 8 CPUs, lcls_g premium, 10-minute limit.
Slurm allocated a full node (4 A100 GPUs, 128 CPUs); the single-process test run
used device 0, an A100 80 GB. Accounting reports COMPLETED, exit 0:0, 3m25s. CuPy
13.6.0, CUDA runtime 12.9. Tests cover per-dgram admission, grouped schedules and
ownership, task lifecycle, steps and stateful workers. All 31 focused device tests passed in 103.29 seconds. The reader used
KvikIO CPU fallback; this is correctness evidence, not a GDS or overlap claim.

This stage does not claim physical overlap or a speedup. The manager retains
one-at-a-time admission, submission and ordered retirement. No multi-rank end-to-end
GPU data campaign was run; MPI-mode host tests exercise the common controller,
and existing serial/MPI interfaces and packet support are unchanged.
