# MPI cleanup validation

Both SMD0 and EB cleanup check each distinct downstream rank once. A second
request after a final-transition response is consumed without skipping a rank
that has not yet been checked. Once all follow-up requests are consumed, each
peer receives exactly one zero-byte termination response.

Example: A is checked and receives final transitions. A-again arrives before
B. Counting messages can end cleanup before B is checked; tracking unchecked
ranks consumes A-again and continues waiting for B. The EB regression also
covers a BD that already received its final transitions during normal batching.

The runtime, tests, CI selection and initial changelog were copied byte-for-byte
from the independently reviewed master implementation at
`3a3df29091153b0bf1f846b55c3773f60eb270b8`, based on master
`94eaad5b8486c4cc265e78a6fcfcdc4195686285`. The publication commit changes only
how the work and its evidence are packaged. PR #331 carries an equivalent GPU
integration that additionally preserves the SMD/GPU reply envelope.

| Check | Result |
|---|---|
| Focused cleanup tests | 288 passed |
| Full psana tests directory | 452 passed, 7 failed, 5 skipped, 2 deselected |
| Explicit byhand tests | 8 passed, including real MPI with 1–4 BDs and two runs |
| Old EB cleanup negative control | 12 failed, 204 passed (expected) |
| Real MPI negative control | A third BD missed EndStep/EndRun with old EB cleanup |

The seven failures are in `test_calib_prefetch_guard.py`: its FakeRun lacks
`dsparms` expected by calibration-cache code. They also reproduce on unchanged
master. No failing tests were excluded. This is a known validation limitation;
the full suite is not green and this PR remains draft pending resolution or
explicit acceptance of that baseline.

Restricted independent Claude review of the code commit above returned pass
with no blocking findings. The reviewer inspected source and supplied test
evidence; it did not execute tests. The changelog-link suggestion is resolved by linking PR #385. An optional diagnostic for invalid duplicate requests is
deferred to keep this correction small; legal peers have at most one outstanding
request. The passing code review does not waive the seven full-suite failures.

Follow-up protocol issues #379–#383 are outside this fix. No GPU hardware run
or GitHub CI result is claimed by this validation record.

## Master refresh — December 16, 2026

Merged master `822a96b0f0b3bf0b19d607ffdc1567e3ca5b34de` into PR385 head
`60824320dfb9c6253723ba76bcbd3284ec84fd15`. The only textual conflict was
CHANGELOG.md; both branches' entries are preserved. The CI workflow retains
master's analysis environment and both cleanup test selections. MPI runtime
and cleanup test sources are byte-for-byte unchanged from the original PR.

All 288 focused cleanup tests passed again (3 dependency deprecation warnings).
This used the existing December 3 installation, with its loaded node.py verified
identical to the merged source (SHA-256
`e775bb46aac73fe5b1e57c61171dcf8bbde9747a1d95c7f7fc4c8fd9f7e84160`).
It is not a fresh build or full-suite validation of the incoming master changes.
No new byhand, hardware, or performance run is claimed. The seven historical
full-suite failures above remain unresolved by this conflict-only refresh.
Git diff checks relative to current master and the workflow YAML check passed.
Logs: `/sdf/scratch/users/m/monarin/agent-work/lcls2/pr385-master-refresh-20261216/artifacts/`.
