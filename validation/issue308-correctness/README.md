# Issue 308 full correctness execution — 2026-12-17

All requested pytest groups were exercised, including slow tests and `byhand_*`.
The full GPU directory and all byhand tests passed. Two previously recorded CPU
slow-test failures remain; this is **not a fully green suite or a waiver**.
On 2026-12-17 the user accepted these two known problematic tests as exceptions
and explicitly authorized proceeding to performance validation. Their failed
outcomes remain recorded. Performance results are tracked separately.

| Disjoint group | Result |
| --- | --- |
| GPU unit, including slow property test | 1,489 passed |
| GPU integration, including all slow real-data pixel cases | 566 passed |
| Remaining CPU tests, excluding the two isolated files below | 471 passed, 5 skipped |
| `byhand_*`, final short-path rerun | 9 passed |
| `test_live_transfer.py` | 1 failed: mocked empty logbook file list |
| `test_calib_prefetch_cache_shmem.py` | 1 failed/hung: three client shape errors, parent waits on server |
| Additional two-GPU transport smoke | Passed: 100 unique events, 50 per BD/GPU |

Reconciliation: 2,533 automatically collected tests + 9 explicit byhand cases =
2,542 unique cases: **2,535 passed, 5 skipped, 1 failed, 1 failed/hung**. Retried
byhand cases are counted once. GPU suite: zero skips/failures. The interrupted
shmem pytest XML contains no completed testcase; its failure is accounted for
explicitly from the saved child tracebacks and parent hang, not fabricated as a
JUnit assertion failure.

## Identity and commands

Test source: `8a560b9f03f2afc8b75254ce96500390b5f35a4e`, clean detached checkout:

```text
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/correctness-20261217-01/source
```

Reused normal Meson install from `220dcd0704727fc370eddc3053f2ad995d308d96`:

```text
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/psana/install_psana
```

All 727 sealed installed-file hashes and the activation hash passed. The only
source differences since the build are tests, documentation, validation, and
separate experiment scripts; production/native build inputs are unchanged.
`provenance.py` checks these conditions before executing tests. The test-only
namespace adapter exposes uninstalled `psana.tests` helpers without redirecting
production modules or initializing MPI in the byhand parent process.

Python 3.9.20, CuPy 13.6.0, **stock KvikIO 24.08.02**, Open MPI 5.0.6; A100 hardware,
KvikIO compatibility mode ON. No C dependency overlay. This is CPU-fallback
correctness evidence, not direct-GDS or performance evidence. Real-data pixel
tests use `mfx100848724`, run 51, `/sdf/data/lcls/ds/prj/public01/xtc`. The separate
transport smoke uses `mfx100852324`, run 77, batch 5, pool depth 2; it does not
establish calibrated multi-rank pixel correctness.

`run.sbatch`, `env.sh`, `provenance.py`, and `retry-byhand.sbatch` retain the exact
launch configuration. Pytest overrides default `not slow` with `-o addopts=`.
The full GPU directory and remaining CPU tests are disjoint; the two slow CPU
files are executed separately, not silently deselected. The final retry executes
the literal `psana/psana/tests/byhand_*` selection together.

| Job | Host/account | Scheduler result |
| --- | --- | --- |
| 50064838 | sdfampere033, lcls:data@ampere, normal; 2 A100s, 8 tasks × 2 CPUs | FAILED 1:0, 16m05s; preserves failed stages, GPU and smoke stages passed |
| 50065362 | sdfmilan258, lcls:data@milano, normal; 8 tasks × 2 CPUs | COMPLETED 0:0, 2m14s; all 9 byhand cases passed |

## Failure and skip accounting

- First byhand attempt: eight passed and `test_loop_callback` failed before
  event processing. Its generated absolute filename was 201 characters;
  `DgramManager.FN_L = 200` truncated `.xtc2` to `.xtc`. The final rerun uses short
  expendable `/lscratch/monarin-i308-*` fixture paths with logs/JUnit retained on
  shared scratch. All nine passed with identical tests, assertions, runtime and
  dependencies. The original failed result remains in the evidence.
- Live transfer: the test mocks `_get_file_info_from_db` to return `{}`; live
  discovery requires a stable nonempty logbook file list. After 30 retries at
  two seconds it raises `FileNotFoundError`. This is not a network outage.
- Calibration-cache shmem: prefetch reports `_calibc_ is None`, clients exhaust
  cache retries, then all three fail with the same `(32,512,1024)` versus
  `(6,512,1024)` broadcasting error in `UtilsJungfrau.add_gain_mask`. The parent
  remains in the server wait. Captured stdout/stderr were copied from the live
  pytest capture files before stopping only that process group with SIGINT at
  156 seconds (pytest exit 2). No test assertion was changed and stopping the
  process is not a pass.
- These two slow failure signatures are already documented under issue #351 in
  `psana/psana/gpu/notes/master_sync_20261117/validation.md`, including historical
  baseline reproductions. Relevant tests and implicated production files are
  unchanged by issue308 versus `ad27ccad8`. No fresh baseline build was run here;
  historical reproduction is not presented as a new control.
- Existing skips: absent calibration pickle, missing roentdek library, absent
  timetool calibration constants, and two explicitly skipped `test_xtc` cases.
  No new skip/xfail or assertion weakening was introduced.
- The previously troublesome repeated-run callback passed both serial and MPI
  variants in this run. Ordinary shared-memory tests also passed.
- The two-GPU launcher emitted PMIx/Munge component diagnostics but completed
  successfully without intervention: both distinct PCI devices participated,
  100/100 unique events were delivered, and the Slurm step exited 0:0.

## Evidence

Shared root (logs, JUnit, commands, environment and source provenance):

```text
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/correctness-20261217-01/
```

Main results are in `job-50064838/{logs,results}`; successful byhand rerun in
`job-50065362/{byhand.log,byhand.xml}`. `results.json` records disjoint counts,
exceptions, smoke identity, and evidence SHA256 hashes. No production or test
source edits were needed during this execution. The frozen test checkout was
clean afterward. Local validation records and the PR draft are the only edits.

Compact logs/results/harness and these records are preserved durably in
`/sdf/home/m/monarin/issue308-recovery/issue308-correctness-20261217.tar.gz`;
large fixtures/caches are excluded. Do not interpret this report as full-suite
acceptance. The user's subsequent exception permits performance work; it does
not relabel either failure as passed.
