# Issue 308: remove the default-stream submission barrier

Base: 0db670846 (stage-two concurrent read admission), on top of features/psana2-gpu.
User scope: fix the default-stream barrier; document pinned publication capacity
without changing its blocking fallback. Keep ordered delivery/retirement and FIFO
submission. Use independent plan and implementation review, at most three rounds.

## Plan

Remove EventPool.submit's unconditional Stream.null.synchronize(). Do not replace
it with a blanket default-stream event dependency: unrelated work must not delay
an execution. Preserve existing explicit producer dependencies and lifetime joins:
- parser configuration uploads finish at setup through upload_owned when budgeted;
  GpuXtcBatchPool additionally records _config_ready after uploads and parse waits
  on that event, covering asynchronous unbudgeted setup too;
- detector gather routing has its own ready event, waited on by each slot stream;
- InputWindow.wait_ready enqueues producer/locator event waits;
- requested constants complete their budgeted setup uploads before publication;
  shared constants establish readiness during setup/IPC protocol;
- dense preparation and task field metadata target the assigned stream;
- dispatch_task already enters with stream for function and worker.process.
Audit these paths and preserve ownership and cleanup on partial failures.
Callbacks must use the assigned stream; explicitly switching to another stream
requires correct dependencies and lifetimes and is not made safe by the old
pre-submission null barrier. No arbitrary external-stream management is added.

Update user_kernels.md and the README to clarify current-stream inheritance.
Document that automatic publication D2H happens before next submission; cap=0,
oversized groups, or capacity held by previous results trigger a blocking copy
that can serialize A/B. Size for page-rounded outstanding groups across all
publication names, including retained events, per BD; sufficient cap permits
but does not guarantee overlap. Keep fallback behavior unchanged.
Update design.md and CHANGELOG to reflect the narrow barrier removal.

## Acceptance

1. Deterministic host regression: two EventPool submissions must not join the
   default stream or either execution stream; explicit input readiness must
   still be enqueued, and retirement must still wait before reuse. The new test
   must fail against the pre-change production implementation.
2. Device tests: actual function/worker callbacks inherit the assigned stream;
   independent slots consume inputs from a third producer via existing readiness
   events and give exact outputs. Verify setup/config/gather/constant paths via
   existing focused integration tests. No elapsed-time thresholds in pytest.
3. A small standalone GPU probe (if practical) may report busy-default-stream
   submission behavior, but no physical kernel overlap/speedup claim without a
   timeline. The full Nsight A/B benchmark remains separate work.
4. Source and installed host GPU unit suites, serial controller regressions,
   focused A100 correctness checks, source/install identity and diff checks.
5. Independent plan review before editing production; independent implementation
   review at the latest code/evidence commit, with findings resolved or explicit
   nonblocking deferrals. Keep compact records here; large logs in ../stage3.

No changes to publication memory policy, consumer retirement, read completion,
step aggregation, user-visible ordering, public API, or MPI wire format.

## Review clarifications

Raw bytes are ready because wait_batch joins all KvikIO futures before parse.
This host wait remains. RequestedConstants readiness relies on the production
budgeted setup path; internal unbudgeted standalone callers need explicit ordering.

The constructor/factory is host-only per the existing GpuTaskWorker contract;
CUDA allocation belongs in begin_run via ctx.state. Function declarations are
also host-only. No new setup-wide synchronization or factory semantics are added.
Clarify this in user docs, together with explicit readiness/consumer lifetime
requirements for any deliberately managed cross-stream data. The old barrier
was never a substitute for those contracts (it occurs after begin_run).

Host submission regression covers owned parse_window and pre-parsed input_windows.
The parser stand-in only tests EventPool plumbing; existing real-device parser,
gather, constants, failure/quarantine and worker tests cover actual dependencies.
New two-slot device arithmetic checks both callback stream inheritance and restoring
a distinct caller stream, without a timing-based concurrency assertion.

Publication capacity docs also cover cached blocks that are too small for a later
larger group: no eviction/coalescing, so live-byte totals alone are insufficient.
