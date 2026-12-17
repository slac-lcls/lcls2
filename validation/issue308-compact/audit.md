# Issue 308 runtime, test and documentation audit

Scope: review the current stage before full correctness/performance execution.
Start: `b456ef05c74547e703df5c761b67afd63d11d518`. Keep stock KvikIO and ordered
read collection/submission/retirement/delivery. No runtime optimization, C adoption,
new GPU job, full suite or performance campaign is part of this cleanup.

## Runtime review already complete

The four runtime files match `0df637d1cfd24fdd40307394b27ca716c6bf548c` byte for byte,
including the installed package used for focused host checks. C work and this
cleanup have made no production changes. Independent implementation review passed:

| Stage | Code | Reviewed revision / record |
| --- | --- | --- |
| Ownership | 9fbcb3b662b7a24386c9a0e2c601dd76f2babae8 | Same SHA; ../issue308-stage1/implementation-review-01.json |
| Concurrent admission | 8d1fee96efe01159d0347560fa51980b06be25a8 | 72a2137452281e182a092927d4fa97d7e54a25bb; ../issue308-stage2/implementation-review-01.json |
| Submission readiness | 0df637d1cfd24fdd40307394b27ca716c6bf548c | 9de1d629f73eeafe7f03ae195a025c8ad47d3821; ../issue308-stage3/implementation-review-01.json |

No new runtime review cycle is needed solely because documentation changed.
The narrowed test changes and documentation receive their own independent review.

## Minimum regression coverage

Most added cases protect different ownership boundaries; deleting them merely
because they mention the same slot or failure would remove meaningful coverage.
Keep the existing fixtures and parameterization instead of introducing a new
test framework or combining unrelated failure contracts into one large test.

| File / group | Decision and distinct contract |
| --- | --- |
| test_gpu_submission_ownership.py | Keep slot token identity, exhaustion, FIFO/bypass, cancellation, clean versus quarantined execution, hold transfer, unknown read completion, trim protection and early close ordering. Remove the 26-line synthetic multi-owner cleanup test after moving its failure condition into the real-controller cases below. |
| test_gpu_concurrent_admission.py | Keep grouped/per-dgram and one/two-slot admission, ordered refill, shared-budget pressure, parser exhaustion and packet-reentry rejection. Extend existing CPU-preparation-error cases so close encounters a failed first read while both owners are pending; all futures must drain exactly once, holds/tokens/handles release, and repeated close succeeds. This replaces the synthetic registry-only test for both paths. |
| test_gpu_group_runtime.py | Keep partial group issuance as terminal, close-time group draining, captured group context and shared-read reuse. Fold the standalone first-group wait failure into the existing failure matrix, preserving the [1,1,0] collection check before close and all cleanup checks. Remove an unused list. Failure in normal wait and failure in close remain separate tests because they use different collection paths. |
| test_gpu_parser_reservations.py | Keep cached-versus-empty storage estimates for grouped/per-dgram paths and known/unknown completion. These catch under-reservation and premature release; execution-slot tests do not cover parser storage. |
| test_core.py | Keep both owned-parser and preparsed-input variants: no null/slot host joins during submission, explicit readiness waits and required producer retirement. These directly regress the removed barrier. |
| test_gpu_admission.py | Keep migrated budget-failure tests and the yield/consumer-before-trim check. Real pressure test covers recovery; this smaller check specifically observes generator suspension before consumer completion. |
| integration/test_gpu_concurrent_admission_device.py | Keep two variants. Real device fields and unequal parser caches validate behavior that CPU stubs cannot, including matching reserved and consumed parser buffers. |
| integration/test_gpu_producer_device.py | Keep actual CuPy current-stream inheritance/restoration, two distinct execution streams and exact arithmetic; the host no-join test cannot establish these device semantics. |
| Remaining six modified fixtures/tests | Retain minimal initialization/signature/instrumentation migrations: gpu_group_fixture.py, test_gpu_admission_device.py, group_test_support.py, test_gpu_process_batch_transitions.py, test_gpu_producer.py and test_gpu_task.py. Existing assertions remain. |

Regression test code is 25 physical lines smaller (+22/-47 versus the audit start),
with one fewer collected test instance. Against original feature base `ad27ccad8`,
the 14 test files now total +872/-28 (previously +894/-25). No new helper layer or GPU workload was
introduced. All affected host modules passed: **51 tests in 0.61 s**. The round-two log
records the command, every test ID, test hashes, actual import and runtime hashes.
This is focused verification of the cleanup, not a new full-suite/device acceptance.
A host-only negative control that stops at the first failed owner is rejected by
both grouped/per-dgram cases at the immediate post-error assertion. Production
files were not modified; see negative-cleanup-check.log.

## Documentation consistency

- Corrected the introductory single-read claim in design.md: free slots can admit
  multiple reads before CPU materialization, then collect/submit in order.
- Replaced development-stage wording with current behavior and identified the
  concurrency runtime revision without relabeling old performance measurements.
- Narrowed README/user-kernel claims to absence of an explicit submission join;
  stock KvikIO fallback ordering remains. Kept the C non-adoption and ordered
  refill decisions in the maintained design and PR draft.
- Checked against `_fill_gpu_reads`, `_wait_gpu_read`, `_retire_issue_and_yield`,
  the `_process_batch` FIFO loop, `EventPool.submit` readiness/retirement,
  `dispatch_task`'s stream context, and publication after submission. Constructor,
  view-lifetime, pinned-capacity and max-events statements retain their scope.
- Historical stage validation records remain historical; no new throughput,
  MPI, direct-GDS or whole-pipeline nonblocking claim is added.

## Next validation phase (not launched)

`results/psana2-gpu-scaling` is a Git branch, not a directory in this checkout.
Read its current [campaign guide](https://github.com/slac-lcls/lcls2/blob/results/psana2-gpu-scaling/psana/psana/gpu/docs/performance/templates/pr-regression.md),
[toolkit README](https://github.com/slac-lcls/lcls2/blob/results/psana2-gpu-scaling/psana/psana/gpu/scripts/performance/regression/README.md)
and [SDF preparation](https://github.com/slac-lcls/lcls2/blob/results/psana2-gpu-scaling/psana/psana/gpu/scripts/performance/regression/SDF.md)
on 2026-12-17. Guide blob: a9befdf8c3610a8ffc8a28b6c5ad29919a028a96.

Use that shared controller rather than another issue-specific performance runner.
Before execution, pin toolkit H separately from runtime A/B, declare workload,
one/two-slot split/non-split cases, publication and timing brackets, repeated
pairing, margin and A/A policy; then qualify correctness, site/data and adapter.
The current native adapter is restricted to its run51/A100 contract; broader
settings require verified support. The SDF guide specifies Open MPI 5 and KvikIO
26.10, unlike the isolated Nsight environment's KvikIO 24.08.02. Neither the
example profile nor earlier launch probes qualify this runtime pair. Do not
silently reuse C, old Perlmutter paths, the historical PR331 controller or its
performance verdicts. Keep new execution local to SDF and use lcls:data/normal.

Independent cleanup review passed on `155fc22758dcbb2a09cb5e8e473cc1bb51b0b9ab`
in round two. TC-01 and TC-02 are closed; see review-02.json and response-01.md.
No runtime changes or deferred full-suite/performance executions were added.
