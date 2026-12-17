# Plan review round 1 response

Reviewed commit: 46d23b2d8765c4d1763a325594378437fc0c3952. Verdict blocked.

| ID | Response |
| --- | --- |
| PERF-PLAN-01 | Fixed review input: export H's complete regression toolkit and common template docs inside the next detached review workspace, with Git tree/blob inventory. Re-review all H-dependent settings/semantics; no claim of native qualification. |
| PERF-PLAN-02 | Explicitly distinguish SDF Python3.9/KvikIO24.08/Open MPI evidence from the Perlmutter 26.10/Cray stack. Require actual A/B run51 identity/bytes/work/placement plus relevant readiness/read-lifetime device checks before timing. |
| PERF-PLAN-03 | Correct prior1.46GiB experiment to raw full-image sum,250ms delay,per-dgram reads,calibration skipped. No budget transfer to bulk-read raw adapter without baseline-only qualification. |
| PERF-PLAN-04 | Bind renamed correctness-evidence.tar.gz to the original durable archive using its actual SHA256, and explain checking the internal evidence manifest. |
| PERF-PLAN-05 | State that bootstrap changes canonical objects/FETCH_HEAD/worktree registrations but no named branch refs or working tree. Preserve unrelated files. Optional extra status printing omitted to keep bootstrap small. |

The new toolkit-input export is review evidence only, not a controller fork or
new execution entry point. The receiving task obtains H from the Git bundle.
Offline H checks passed152 tests. No performance measurements were made.
