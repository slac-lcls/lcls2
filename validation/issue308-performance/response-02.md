# Plan review round 2 response

Reviewed commit:1dda75a2aa556fb347f8844c106e873f726b5766. Verdict changes_requested;
no blocking findings. PERF-PLAN-01..05 verified resolved. Fix all new findings:

| ID | Response |
| --- | --- |
| PERF-PLAN-06 | Separate Perlmutter HNI full-prefix qualification from per-sample netdev summary and diagnostic HNI ratios. Require manual report from retained CXI snapshots using H's conversion. Clarify SDF-only ethtool/per-sample floor. Hashed component contract now required before first correctness sample. |
| PERF-PLAN-07 | Replace unrealistic aggregate budgets with H's separate capture/site/cleanup/smoke/accounting/overhead allocations. Default six independent per-cell cohorts,26 samples each/156 total, durations sized from current qualification; document historical18–21h matrix estimate and900/1950s starting timeouts. |
| PERF-PLAN-08 | Explicit PR298 API base199575205 review/capture gate. No forced api_base or hand-edited manifest; incompatible APIs require new reviewed H. |
| PERF-PLAN-09 | Explain the uncovered two-slot concurrent-admission/producer-dependency overlap mechanism. One slot still exercises readiness correctness/cost; it cannot measure that overlap. |

No native work, measurements, settings bypass or runtime modification was added.
The source/toolkit bundle and correctness archive are staged on Perlmutter, but
the final reviewed handoff/checksum receipt remains pending.
