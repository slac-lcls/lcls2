# Implementation review response

PASS, no blocking findings, reviewed code fdb7c9c705ae126ec8142c1b095287894ced5e9f.
GPU execution remains pending. This record does not change the reviewed code.

- NSIGHT-IMPL-01: operator clarification recorded here; README wording cleanup
  deferred. The pending probe's cudaStreamQuery is expected and nonblocking.
  Event create/record, stream-wait-event and pinned H2D gather-map transfers are
  also expected. They are not contamination merely because they are CUDA APIs.
  Inspect actual host stalls and unexpected legacy-stream operations. The
  diagnostic cp.asnumpy runs on the legacy stream after producer retirement,
  so the background wait can appear inside retire/ordered_and_check; the later
  drain/default_background may be short. Neither can delay slot-1 submission,
  which has already returned. No new device result is claimed.
- NSIGHT-IMPL-02: deferred. The background-pending precondition is saved per pair
  and explicitly required by README criterion 1. There is no automated timeline
  pass. A derived validity summary would improve convenience but is not required
  for this preparation/manual-inspection scope.
- NSIGHT-IMPL-03: clarification recorded here; generic example cleanup deferred.
  The shared callable's lazy RawKernel cache is a single-process probe convenience.
  For stateful application code, prefer GpuTask(factory=...) with per-worker CUDA
  state initialized under the assigned stream via the worker lifecycle/ctx.state.
  Do not construct device arrays in the host-only declaration or assume the
  mutated probe callable can be serialized after running it.
- NSIGHT-IMPL-04: fixed in evidence only. evidence/summary-AB.json records the AB
  preflight; evidence/summary.json records the final BA preflight. Full individual
  module records remain in the local artifact directories named in validation.md.
