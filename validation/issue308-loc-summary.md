# Issue 308 change inventory, 2026-12-17

Historical snapshot recorded with `b456ef05c`. Subsequent test/doc cleanup is
recorded in [the compactness audit](issue308-compact/audit.md); these original
counts are retained rather than presented as the latest branch totals.

Comparison: original feature-branch base `ad27ccad866b4f2b6c11e3b8a60522a83854d4de` to the current issue308 branch plus the decision/PR-description records in this commit. This is the cumulative stages 1–3 and profiling work, not only the latest C experiment. The base is the recorded original features/psana2-gpu starting point; no claim that it is the current remote feature tip.

Counts are Git added/deleted physical lines, including comments and blank lines. They are not final file lengths or semantic LOC. Generated evidence is separated from executable code and maintained documentation. Unrelated untracked `slurm-63258886.out`, external builds/Nsight reports, and this inventory itself are excluded. C files remain archived experiment tooling; stock KvikIO is the selected runtime dependency.

| Category | Files | Added | Deleted | Net |
| --- | ---: | ---: | ---: | ---: |
| Runtime | 4 | +403 | -140 | +263 |
| Regression tests and fixtures | 14 | +894 | -25 | +869 |
| Profiling tools and configuration | 13 | +1,230 | -1 | +1,229 |
| Validation runners and analysis tools | 9 | +440 | -0 | +440 |
| C experiment tooling (not adopted) | 10 | +562 | -0 | +562 |
| Maintained product documentation | 4 | +139 | -13 | +126 |
| Profiling and experiment READMEs | 3 | +408 | -0 | +408 |
| PR description draft | 1 | +49 | -0 | +49 |
| Validation plans, reviews and explanations | 37 | +1,576 | -0 | +1,576 |
| Saved evidence (JSON, logs, snapshots and receipts) | 102 | +21,304 | -0 | +21,304 |
| **Total (excluding this inventory)** | **197** | **+27,005** | **-179** | **+26,826** |

## Runtime

| File | Added | Deleted |
| --- | ---: | ---: |
| [psana/psana/gpu/gpu_events.py](../psana/psana/gpu/gpu_events.py) | +234 | -116 |
| [psana/psana/gpu/gpu_input_group.py](../psana/psana/gpu/gpu_input_group.py) | +30 | -3 |
| [psana/psana/gpu/gpu_stream.py](../psana/psana/gpu/gpu_stream.py) | +81 | -4 |
| [psana/psana/gpu/gpudgram/batch.py](../psana/psana/gpu/gpudgram/batch.py) | +58 | -17 |

## Regression tests and fixtures

| File | Added | Deleted |
| --- | ---: | ---: |
| [psana/psana/tests/gpu/integration/gpu_group_fixture.py](../psana/psana/tests/gpu/integration/gpu_group_fixture.py) | +1 | -1 |
| [psana/psana/tests/gpu/integration/test_gpu_admission_device.py](../psana/psana/tests/gpu/integration/test_gpu_admission_device.py) | +1 | -1 |
| [psana/psana/tests/gpu/integration/test_gpu_concurrent_admission_device.py](../psana/psana/tests/gpu/integration/test_gpu_concurrent_admission_device.py) | +72 | -0 |
| [psana/psana/tests/gpu/integration/test_gpu_producer_device.py](../psana/psana/tests/gpu/integration/test_gpu_producer_device.py) | +46 | -0 |
| [psana/psana/tests/gpu/unit/group_test_support.py](../psana/psana/tests/gpu/unit/group_test_support.py) | +1 | -1 |
| [psana/psana/tests/gpu/unit/test_core.py](../psana/psana/tests/gpu/unit/test_core.py) | +65 | -1 |
| [psana/psana/tests/gpu/unit/test_gpu_admission.py](../psana/psana/tests/gpu/unit/test_gpu_admission.py) | +27 | -14 |
| [psana/psana/tests/gpu/unit/test_gpu_concurrent_admission.py](../psana/psana/tests/gpu/unit/test_gpu_concurrent_admission.py) | +203 | -0 |
| [psana/psana/tests/gpu/unit/test_gpu_group_runtime.py](../psana/psana/tests/gpu/unit/test_gpu_group_runtime.py) | +98 | -3 |
| [psana/psana/tests/gpu/unit/test_gpu_parser_reservations.py](../psana/psana/tests/gpu/unit/test_gpu_parser_reservations.py) | +78 | -0 |
| [psana/psana/tests/gpu/unit/test_gpu_process_batch_transitions.py](../psana/psana/tests/gpu/unit/test_gpu_process_batch_transitions.py) | +3 | -1 |
| [psana/psana/tests/gpu/unit/test_gpu_producer.py](../psana/psana/tests/gpu/unit/test_gpu_producer.py) | +2 | -1 |
| [psana/psana/tests/gpu/unit/test_gpu_submission_ownership.py](../psana/psana/tests/gpu/unit/test_gpu_submission_ownership.py) | +292 | -0 |
| [psana/psana/tests/gpu/unit/test_gpu_task.py](../psana/psana/tests/gpu/unit/test_gpu_task.py) | +5 | -2 |

## Profiling tools and configuration

| File | Added | Deleted |
| --- | ---: | ---: |
| [psana/psana/gpu/scripts/bulk_phase_timing.py](../psana/psana/gpu/scripts/bulk_phase_timing.py) | +1 | -1 |
| [psana/psana/gpu/scripts/issue308_datasource/analyze.py](../psana/psana/gpu/scripts/issue308_datasource/analyze.py) | +98 | -0 |
| [psana/psana/gpu/scripts/issue308_datasource/compare.py](../psana/psana/gpu/scripts/issue308_datasource/compare.py) | +89 | -0 |
| [psana/psana/gpu/scripts/issue308_datasource/config.json](../psana/psana/gpu/scripts/issue308_datasource/config.json) | +16 | -0 |
| [psana/psana/gpu/scripts/issue308_datasource/probe.py](../psana/psana/gpu/scripts/issue308_datasource/probe.py) | +323 | -0 |
| [psana/psana/gpu/scripts/issue308_datasource/run.sbatch](../psana/psana/gpu/scripts/issue308_datasource/run.sbatch) | +50 | -0 |
| [psana/psana/gpu/scripts/issue308_datasource/support.py](../psana/psana/gpu/scripts/issue308_datasource/support.py) | +37 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/build_manifest.py](../psana/psana/gpu/scripts/issue308_nsight/build_manifest.py) | +66 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/build_pair.sh](../psana/psana/gpu/scripts/issue308_nsight/build_pair.sh) | +28 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/compare.py](../psana/psana/gpu/scripts/issue308_nsight/compare.py) | +130 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/probe.py](../psana/psana/gpu/scripts/issue308_nsight/probe.py) | +253 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/probe_fixture.py](../psana/psana/gpu/scripts/issue308_nsight/probe_fixture.py) | +89 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/run.sbatch](../psana/psana/gpu/scripts/issue308_nsight/run.sbatch) | +50 | -0 |

## Validation runners and analysis tools

| File | Added | Deleted |
| --- | ---: | ---: |
| [validation/issue308-datasource/inspect_refill_waits.py](../validation/issue308-datasource/inspect_refill_waits.py) | +103 | -0 |
| [validation/issue308-nsight-builds/check_host.py](../validation/issue308-nsight-builds/check_host.py) | +83 | -0 |
| [validation/issue308-stage1/run_device.sbatch](../validation/issue308-stage1/run_device.sbatch) | +37 | -0 |
| [validation/issue308-stage1/run_installed_tests.py](../validation/issue308-stage1/run_installed_tests.py) | +18 | -0 |
| [validation/issue308-stage1/run_tests.py](../validation/issue308-stage1/run_tests.py) | +23 | -0 |
| [validation/issue308-stage2/run_device.sbatch](../validation/issue308-stage2/run_device.sbatch) | +40 | -0 |
| [validation/issue308-stage3/run_device.sbatch](../validation/issue308-stage3/run_device.sbatch) | +58 | -0 |
| [validation/issue308-stage3/run_site.sbatch](../validation/issue308-stage3/run_site.sbatch) | +50 | -0 |
| [validation/issue308-stage3/run_site_tests.py](../validation/issue308-stage3/run_site_tests.py) | +28 | -0 |

## C experiment tooling (not adopted)

| File | Added | Deleted |
| --- | ---: | ---: |
| [psana/psana/gpu/scripts/issue308_kvikio/analyze.py](../psana/psana/gpu/scripts/issue308_kvikio/analyze.py) | +89 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/build_dependency.py](../psana/psana/gpu/scripts/issue308_kvikio/build_dependency.py) | +85 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/device_failures.py](../psana/psana/gpu/scripts/issue308_kvikio/device_failures.py) | +72 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/env.sh](../psana/psana/gpu/scripts/issue308_kvikio/env.sh) | +18 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/micro.py](../psana/psana/gpu/scripts/issue308_kvikio/micro.py) | +114 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/nonblocking-copy.patch](../psana/psana/gpu/scripts/issue308_kvikio/nonblocking-copy.patch) | +11 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/probe.py](../psana/psana/gpu/scripts/issue308_kvikio/probe.py) | +57 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/provenance.py](../psana/psana/gpu/scripts/issue308_kvikio/provenance.py) | +31 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/run.sbatch](../psana/psana/gpu/scripts/issue308_kvikio/run.sbatch) | +65 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/run_checks.sbatch](../psana/psana/gpu/scripts/issue308_kvikio/run_checks.sbatch) | +20 | -0 |

## Maintained product documentation

| File | Added | Deleted |
| --- | ---: | ---: |
| [CHANGELOG.md](../CHANGELOG.md) | +10 | -0 |
| [psana/psana/gpu/README.md](../psana/psana/gpu/README.md) | +12 | -1 |
| [psana/psana/gpu/docs/design.md](../psana/psana/gpu/docs/design.md) | +79 | -3 |
| [psana/psana/gpu/docs/user_kernels.md](../psana/psana/gpu/docs/user_kernels.md) | +38 | -9 |

## Profiling and experiment READMEs

| File | Added | Deleted |
| --- | ---: | ---: |
| [psana/psana/gpu/scripts/issue308_datasource/README.md](../psana/psana/gpu/scripts/issue308_datasource/README.md) | +177 | -0 |
| [psana/psana/gpu/scripts/issue308_kvikio/README.md](../psana/psana/gpu/scripts/issue308_kvikio/README.md) | +54 | -0 |
| [psana/psana/gpu/scripts/issue308_nsight/README.md](../psana/psana/gpu/scripts/issue308_nsight/README.md) | +177 | -0 |

## PR description draft

| File | Added | Deleted |
| --- | ---: | ---: |
| [validation/issue308-pr-description.md](../validation/issue308-pr-description.md) | +49 | -0 |

## Validation plans, reviews and explanations

| File | Added | Deleted |
| --- | ---: | ---: |
| [validation/issue308-datasource/implementation-response-01.md](../validation/issue308-datasource/implementation-response-01.md) | +14 | -0 |
| [validation/issue308-datasource/kvikio-fix-plan-response-01.md](../validation/issue308-datasource/kvikio-fix-plan-response-01.md) | +24 | -0 |
| [validation/issue308-datasource/kvikio-fix-plan.md](../validation/issue308-datasource/kvikio-fix-plan.md) | +159 | -0 |
| [validation/issue308-datasource/kvikio-read-wait.md](../validation/issue308-datasource/kvikio-read-wait.md) | +159 | -0 |
| [validation/issue308-datasource/plan-response-01.md](../validation/issue308-datasource/plan-response-01.md) | +62 | -0 |
| [validation/issue308-datasource/scope.md](../validation/issue308-datasource/scope.md) | +62 | -0 |
| [validation/issue308-datasource/validation.md](../validation/issue308-datasource/validation.md) | +83 | -0 |
| [validation/issue308-kvikio/review-block-01.md](../validation/issue308-kvikio/review-block-01.md) | +16 | -0 |
| [validation/issue308-kvikio/review-context-01.md](../validation/issue308-kvikio/review-context-01.md) | +7 | -0 |
| [validation/issue308-kvikio/review-response-01.md](../validation/issue308-kvikio/review-response-01.md) | +20 | -0 |
| [validation/issue308-kvikio/stream-touchpoint-audit.md](../validation/issue308-kvikio/stream-touchpoint-audit.md) | +28 | -0 |
| [validation/issue308-kvikio/validation.md](../validation/issue308-kvikio/validation.md) | +111 | -0 |
| [validation/issue308-nsight-builds/implementation-response-01.md](../validation/issue308-nsight-builds/implementation-response-01.md) | +19 | -0 |
| [validation/issue308-nsight-builds/plan-response-01.md](../validation/issue308-nsight-builds/plan-response-01.md) | +6 | -0 |
| [validation/issue308-nsight-builds/plan-response-02.md](../validation/issue308-nsight-builds/plan-response-02.md) | +8 | -0 |
| [validation/issue308-nsight-builds/scope.md](../validation/issue308-nsight-builds/scope.md) | +61 | -0 |
| [validation/issue308-nsight-builds/validation.md](../validation/issue308-nsight-builds/validation.md) | +38 | -0 |
| [validation/issue308-nsight-repair/implementation-response-01.md](../validation/issue308-nsight-repair/implementation-response-01.md) | +20 | -0 |
| [validation/issue308-nsight-repair/plan-response.md](../validation/issue308-nsight-repair/plan-response.md) | +20 | -0 |
| [validation/issue308-nsight-repair/scope.md](../validation/issue308-nsight-repair/scope.md) | +22 | -0 |
| [validation/issue308-nsight/implementation-response-01.md](../validation/issue308-nsight/implementation-response-01.md) | +27 | -0 |
| [validation/issue308-nsight/plan-response-01.md](../validation/issue308-nsight/plan-response-01.md) | +14 | -0 |
| [validation/issue308-nsight/plan-response-02.md](../validation/issue308-nsight/plan-response-02.md) | +10 | -0 |
| [validation/issue308-nsight/scope.md](../validation/issue308-nsight/scope.md) | +69 | -0 |
| [validation/issue308-nsight/validation.md](../validation/issue308-nsight/validation.md) | +20 | -0 |
| [validation/issue308-stage1/implementation-response-01.md](../validation/issue308-stage1/implementation-response-01.md) | +14 | -0 |
| [validation/issue308-stage1/plan-response.md](../validation/issue308-stage1/plan-response.md) | +1 | -0 |
| [validation/issue308-stage1/scope.md](../validation/issue308-stage1/scope.md) | +96 | -0 |
| [validation/issue308-stage1/validation.md](../validation/issue308-stage1/validation.md) | +36 | -0 |
| [validation/issue308-stage2/implementation-response-01.md](../validation/issue308-stage2/implementation-response-01.md) | +14 | -0 |
| [validation/issue308-stage2/plan-response.md](../validation/issue308-stage2/plan-response.md) | +4 | -0 |
| [validation/issue308-stage2/scope.md](../validation/issue308-stage2/scope.md) | +92 | -0 |
| [validation/issue308-stage2/validation.md](../validation/issue308-stage2/validation.md) | +33 | -0 |
| [validation/issue308-stage3/implementation-response-01.md](../validation/issue308-stage3/implementation-response-01.md) | +15 | -0 |
| [validation/issue308-stage3/plan-response.md](../validation/issue308-stage3/plan-response.md) | +45 | -0 |
| [validation/issue308-stage3/scope.md](../validation/issue308-stage3/scope.md) | +77 | -0 |
| [validation/issue308-stage3/validation.md](../validation/issue308-stage3/validation.md) | +70 | -0 |

## Saved evidence (JSON, logs, snapshots and receipts)

| File | Added | Deleted |
| --- | ---: | ---: |
| [validation/issue308-datasource/acceptance.json](../validation/issue308-datasource/acceptance.json) | +522 | -0 |
| [validation/issue308-datasource/implementation-review-01.json](../validation/issue308-datasource/implementation-review-01.json) | +59 | -0 |
| [validation/issue308-datasource/kvikio-fix-plan-review-01.json](../validation/issue308-datasource/kvikio-fix-plan-review-01.json) | +45 | -0 |
| [validation/issue308-datasource/kvikio-fix-plan-status.json](../validation/issue308-datasource/kvikio-fix-plan-status.json) | +18 | -0 |
| [validation/issue308-datasource/natural-A-observations.json](../validation/issue308-datasource/natural-A-observations.json) | +2363 | -0 |
| [validation/issue308-datasource/natural-A-timeline.json](../validation/issue308-datasource/natural-A-timeline.json) | +570 | -0 |
| [validation/issue308-datasource/natural-B-observations.json](../validation/issue308-datasource/natural-B-observations.json) | +2363 | -0 |
| [validation/issue308-datasource/natural-B-timeline.json](../validation/issue308-datasource/natural-B-timeline.json) | +505 | -0 |
| [validation/issue308-datasource/natural-summary.json](../validation/issue308-datasource/natural-summary.json) | +95 | -0 |
| [validation/issue308-datasource/negative-checks.json](../validation/issue308-datasource/negative-checks.json) | +5 | -0 |
| [validation/issue308-datasource/plan-review-01.json](../validation/issue308-datasource/plan-review-01.json) | +98 | -0 |
| [validation/issue308-datasource/plan-review-02.json](../validation/issue308-datasource/plan-review-02.json) | +51 | -0 |
| [validation/issue308-datasource/preflight-01-summary.json](../validation/issue308-datasource/preflight-01-summary.json) | +71 | -0 |
| [validation/issue308-datasource/profile-accounting.txt](../validation/issue308-datasource/profile-accounting.txt) | +8 | -0 |
| [validation/issue308-datasource/refill-waits.json](../validation/issue308-datasource/refill-waits.json) | +1321 | -0 |
| [validation/issue308-datasource/status.json](../validation/issue308-datasource/status.json) | +27 | -0 |
| [validation/issue308-datasource/stress-A-observations.json](../validation/issue308-datasource/stress-A-observations.json) | +2387 | -0 |
| [validation/issue308-datasource/stress-A-timeline.json](../validation/issue308-datasource/stress-A-timeline.json) | +586 | -0 |
| [validation/issue308-datasource/stress-B-observations.json](../validation/issue308-datasource/stress-B-observations.json) | +2387 | -0 |
| [validation/issue308-datasource/stress-B-timeline.json](../validation/issue308-datasource/stress-B-timeline.json) | +510 | -0 |
| [validation/issue308-datasource/stress-summary.json](../validation/issue308-datasource/stress-summary.json) | +95 | -0 |
| [validation/issue308-kvikio/acceptance.json](../validation/issue308-kvikio/acceptance.json) | +682 | -0 |
| [validation/issue308-kvikio/build.json](../validation/issue308-kvikio/build.json) | +114 | -0 |
| [validation/issue308-kvikio/device-B.json](../validation/issue308-kvikio/device-B.json) | +20 | -0 |
| [validation/issue308-kvikio/device-C.json](../validation/issue308-kvikio/device-C.json) | +20 | -0 |
| [validation/issue308-kvikio/host-tests-identified.log](../validation/issue308-kvikio/host-tests-identified.log) | +148 | -0 |
| [validation/issue308-kvikio/host-tests.log](../validation/issue308-kvikio/host-tests.log) | +7 | -0 |
| [validation/issue308-kvikio/micro-B-1.json](../validation/issue308-kvikio/micro-B-1.json) | +44 | -0 |
| [validation/issue308-kvikio/micro-B-4.json](../validation/issue308-kvikio/micro-B-4.json) | +44 | -0 |
| [validation/issue308-kvikio/micro-C-1.json](../validation/issue308-kvikio/micro-C-1.json) | +44 | -0 |
| [validation/issue308-kvikio/micro-C-4.json](../validation/issue308-kvikio/micro-C-4.json) | +44 | -0 |
| [validation/issue308-kvikio/natural-B-timeline.json](../validation/issue308-kvikio/natural-B-timeline.json) | +470 | -0 |
| [validation/issue308-kvikio/natural-C-timeline.json](../validation/issue308-kvikio/natural-C-timeline.json) | +460 | -0 |
| [validation/issue308-kvikio/posix_io.hpp.txt](../validation/issue308-kvikio/posix_io.hpp.txt) | +346 | -0 |
| [validation/issue308-kvikio/review-01.json](../validation/issue308-kvikio/review-01.json) | +82 | -0 |
| [validation/issue308-kvikio/source-provenance.json](../validation/issue308-kvikio/source-provenance.json) | +42 | -0 |
| [validation/issue308-kvikio/status.json](../validation/issue308-kvikio/status.json) | +33 | -0 |
| [validation/issue308-kvikio/stress-B-timeline.json](../validation/issue308-kvikio/stress-B-timeline.json) | +500 | -0 |
| [validation/issue308-kvikio/stress-C-timeline.json](../validation/issue308-kvikio/stress-C-timeline.json) | +470 | -0 |
| [validation/issue308-nsight-builds/evidence/fixture-origin-check.json](../validation/issue308-nsight-builds/evidence/fixture-origin-check.json) | +23 | -0 |
| [validation/issue308-nsight-builds/evidence/installed-preflight.json](../validation/issue308-nsight-builds/evidence/installed-preflight.json) | +170 | -0 |
| [validation/issue308-nsight-builds/evidence/negative-checks.txt](../validation/issue308-nsight-builds/evidence/negative-checks.txt) | +7 | -0 |
| [validation/issue308-nsight-builds/evidence/summary-AB.json](../validation/issue308-nsight-builds/evidence/summary-AB.json) | +19 | -0 |
| [validation/issue308-nsight-builds/evidence/summary-BA-contaminated.json](../validation/issue308-nsight-builds/evidence/summary-BA-contaminated.json) | +19 | -0 |
| [validation/issue308-nsight-builds/implementation-review-01.json](../validation/issue308-nsight-builds/implementation-review-01.json) | +62 | -0 |
| [validation/issue308-nsight-builds/plan-review-01.json](../validation/issue308-nsight-builds/plan-review-01.json) | +75 | -0 |
| [validation/issue308-nsight-builds/plan-review-02.json](../validation/issue308-nsight-builds/plan-review-02.json) | +38 | -0 |
| [validation/issue308-nsight-builds/status.json](../validation/issue308-nsight-builds/status.json) | +18 | -0 |
| [validation/issue308-nsight-repair/acceptance.json](../validation/issue308-nsight-repair/acceptance.json) | +27 | -0 |
| [validation/issue308-nsight-repair/dangling-output-check.log](../validation/issue308-nsight-repair/dangling-output-check.log) | +7 | -0 |
| [validation/issue308-nsight-repair/diagnostic.log](../validation/issue308-nsight-repair/diagnostic.log) | +27 | -0 |
| [validation/issue308-nsight-repair/failing-syscall.txt](../validation/issue308-nsight-repair/failing-syscall.txt) | +5 | -0 |
| [validation/issue308-nsight-repair/implementation-review-01.json](../validation/issue308-nsight-repair/implementation-review-01.json) | +58 | -0 |
| [validation/issue308-nsight-repair/implementation-review-02.json](../validation/issue308-nsight-repair/implementation-review-02.json) | +43 | -0 |
| [validation/issue308-nsight-repair/job-63259487-accounting.txt](../validation/issue308-nsight-repair/job-63259487-accounting.txt) | +6 | -0 |
| [validation/issue308-nsight-repair/job-63259487.log](../validation/issue308-nsight-repair/job-63259487.log) | +134 | -0 |
| [validation/issue308-nsight-repair/plan-review.json](../validation/issue308-nsight-repair/plan-review.json) | +74 | -0 |
| [validation/issue308-nsight-repair/status.json](../validation/issue308-nsight-repair/status.json) | +20 | -0 |
| [validation/issue308-nsight-repair/summary.json](../validation/issue308-nsight-repair/summary.json) | +123 | -0 |
| [validation/issue308-nsight/evidence/host-negative-checks.txt](../validation/issue308-nsight/evidence/host-negative-checks.txt) | +4 | -0 |
| [validation/issue308-nsight/evidence/host-preflight.json](../validation/issue308-nsight/evidence/host-preflight.json) | +66 | -0 |
| [validation/issue308-nsight/evidence/summary-AB.json](../validation/issue308-nsight/evidence/summary-AB.json) | +15 | -0 |
| [validation/issue308-nsight/evidence/summary.json](../validation/issue308-nsight/evidence/summary.json) | +16 | -0 |
| [validation/issue308-nsight/implementation-review-01.json](../validation/issue308-nsight/implementation-review-01.json) | +62 | -0 |
| [validation/issue308-nsight/plan-review-01.json](../validation/issue308-nsight/plan-review-01.json) | +67 | -0 |
| [validation/issue308-nsight/plan-review-02.json](../validation/issue308-nsight/plan-review-02.json) | +42 | -0 |
| [validation/issue308-nsight/status.json](../validation/issue308-nsight/status.json) | +17 | -0 |
| [validation/issue308-stage1/evidence/baseline-unit.log](../validation/issue308-stage1/evidence/baseline-unit.log) | +35 | -0 |
| [validation/issue308-stage1/evidence/device-63197118-accounting.txt](../validation/issue308-stage1/evidence/device-63197118-accounting.txt) | +4 | -0 |
| [validation/issue308-stage1/evidence/device-63197118.log](../validation/issue308-stage1/evidence/device-63197118.log) | +26 | -0 |
| [validation/issue308-stage1/evidence/installed-unit.log](../validation/issue308-stage1/evidence/installed-unit.log) | +33 | -0 |
| [validation/issue308-stage1/evidence/serial-regressions.log](../validation/issue308-stage1/evidence/serial-regressions.log) | +10 | -0 |
| [validation/issue308-stage1/evidence/source-manifest.json](../validation/issue308-stage1/evidence/source-manifest.json) | +14 | -0 |
| [validation/issue308-stage1/evidence/unit.log](../validation/issue308-stage1/evidence/unit.log) | +35 | -0 |
| [validation/issue308-stage1/implementation-review-01.json](../validation/issue308-stage1/implementation-review-01.json) | +43 | -0 |
| [validation/issue308-stage1/plan-review-02.json](../validation/issue308-stage1/plan-review-02.json) | +31 | -0 |
| [validation/issue308-stage1/plan-review.json](../validation/issue308-stage1/plan-review.json) | +85 | -0 |
| [validation/issue308-stage1/status.json](../validation/issue308-stage1/status.json) | +43 | -0 |
| [validation/issue308-stage2/evidence/admission-baseline.log](../validation/issue308-stage2/evidence/admission-baseline.log) | +108 | -0 |
| [validation/issue308-stage2/evidence/device-63198496.log](../validation/issue308-stage2/evidence/device-63198496.log) | +33 | -0 |
| [validation/issue308-stage2/evidence/device-accounting.txt](../validation/issue308-stage2/evidence/device-accounting.txt) | +4 | -0 |
| [validation/issue308-stage2/evidence/installed-unit.log](../validation/issue308-stage2/evidence/installed-unit.log) | +33 | -0 |
| [validation/issue308-stage2/evidence/serial-final.log](../validation/issue308-stage2/evidence/serial-final.log) | +10 | -0 |
| [validation/issue308-stage2/evidence/source-manifest.json](../validation/issue308-stage2/evidence/source-manifest.json) | +26 | -0 |
| [validation/issue308-stage2/evidence/unit-final.log](../validation/issue308-stage2/evidence/unit-final.log) | +35 | -0 |
| [validation/issue308-stage2/implementation-review-01.json](../validation/issue308-stage2/implementation-review-01.json) | +35 | -0 |
| [validation/issue308-stage2/plan-review-01.json](../validation/issue308-stage2/plan-review-01.json) | +53 | -0 |
| [validation/issue308-stage2/plan-review-02.json](../validation/issue308-stage2/plan-review-02.json) | +24 | -0 |
| [validation/issue308-stage2/status.json](../validation/issue308-stage2/status.json) | +23 | -0 |
| [validation/issue308-stage3/evidence/baseline-host.log](../validation/issue308-stage3/evidence/baseline-host.log) | +126 | -0 |
| [validation/issue308-stage3/evidence/change.diff](../validation/issue308-stage3/evidence/change.diff) | +295 | -0 |
| [validation/issue308-stage3/evidence/device-63255160.log](../validation/issue308-stage3/evidence/device-63255160.log) | +918 | -0 |
| [validation/issue308-stage3/evidence/device-accounting.txt](../validation/issue308-stage3/evidence/device-accounting.txt) | +4 | -0 |
| [validation/issue308-stage3/evidence/installed-unit.log](../validation/issue308-stage3/evidence/installed-unit.log) | +33 | -0 |
| [validation/issue308-stage3/evidence/serial.log](../validation/issue308-stage3/evidence/serial.log) | +10 | -0 |
| [validation/issue308-stage3/evidence/site-63255339.log](../validation/issue308-stage3/evidence/site-63255339.log) | +42 | -0 |
| [validation/issue308-stage3/evidence/site-accounting.txt](../validation/issue308-stage3/evidence/site-accounting.txt) | +4 | -0 |
| [validation/issue308-stage3/evidence/source-unit.log](../validation/issue308-stage3/evidence/source-unit.log) | +35 | -0 |
| [validation/issue308-stage3/implementation-review-01.json](../validation/issue308-stage3/implementation-review-01.json) | +57 | -0 |
| [validation/issue308-stage3/plan-review-01.json](../validation/issue308-stage3/plan-review-01.json) | +76 | -0 |
| [validation/issue308-stage3/plan-review-02.json](../validation/issue308-stage3/plan-review-02.json) | +33 | -0 |
| [validation/issue308-stage3/status.json](../validation/issue308-stage3/status.json) | +28 | -0 |
