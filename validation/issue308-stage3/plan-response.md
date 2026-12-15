# Plan review response

- I308-S3-PLAN-01: dispute the need for a new setup join/factory-stream change;
  accept documentation clarification. GpuTaskWorker's existing public contract
  (gpu_task.py:43-49) explicitly says constructor is host-only and device allocation
  belongs in begin_run through ctx.state. GpuTask:110-119 requires a picklable,
  host-only declaration; CUDA state belongs in the assigned worker. README:56-57
  already prohibits module-initialization CUDA allocation for MPI. user_kernels.md
  constructor example labels host-only configuration. A captured prebuilt device
  array or CUDA factory allocation violates these contracts and bypasses admission
  accounting. Adding a blanket setup join would imply support for such allocations
  and expand this scoped change. The old pre-submit barrier also occurs AFTER
  begin_run, so it never reliably protected a constructor array used by begin_run.
  Keep the existing host-only constructor contract, make it explicit in the
  instances prose/README, and state that any explicitly managed cross-stream data
  needs producer-ready and consumer-done ordering/lifetimes; no incidental barrier
  is a supported dependency. Device worker tests already assert current stream
  in begin_run, begin_step, process, end_step/end_run and exact accumulations.
  Ask reviewer to re-evaluate with these existing API contracts, not assume them
  to be newly imposed restrictions. No claim to repair unsupported constructor or
  closure device state is made.
- I308-S3-PLAN-02: accept both EventPool input-path coverage in the host regression.
  Use real EventPool with a parser stand-in for owned windows and explicit windows
  for grouped input. Keep zero host joins plus readiness/reuse checks. Real parser,
  gather, task, constants and partial-failure tests are separate existing tests,
  rerun on A100; do not claim a fake parser proves _config_ready implementation.
  New device test covers two slot streams, distinct caller stream restored after
  dispatch, cross-stream input readiness and exact arithmetic without callback-local
  with stream. Existing worker test covers the stateful form. Full new duplicate
  tests of unchanged parser/gather/failure internals are not required.
- I308-S3-PLAN-03: accepted audit clarification. RequestedConstants with budget=None
  is an internal standalone/test path without a completion guarantee. Production
  always supplies a budget, and user callbacks only see admitted constants. Standalone
  callers must explicitly complete/order unbudgeted uploads before consumption;
  no broad upload_owned behavior change in this patch.
- I308-S3-PLAN-04: accepted. Raw input readiness is a host join of KvikIO futures
  before parse; it is unchanged by removing the null-stream barrier.
- I308-S3-PLAN-05: accepted. Document cached, page-rounded blocks, first-fit reuse,
  no eviction/coalescing, and mixed-size history as another cause of fallback even
  if current live output bytes fit. Capacity enables overlap, never guarantees it.

Re-review at 84754f6cd passed. The reviewer withdrew the setup-join request after
checking the existing host-only contracts. The remaining low-priority wording
clarification is implemented in the declaration paragraph, Instances paragraph
and README; no plan findings are deferred.
