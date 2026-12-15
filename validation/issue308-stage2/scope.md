# Issue 308 stage two: bounded concurrent read admission

Base: 4d7d18b91 (completed, reviewed stage one; pushed to origin).
Branch: fix/gpu-concurrent-read-admission-308, stacked on stage one.

The user requested pushing stage one and moving to the next stage. Continue the
plan and implementation review loop, preserving ordered submission, retirement,
and public delivery. This stage removes the single pending-read scheduling limit;
it does not complete all of issue 308. CUDA barrier replacement, readiness polling
and finish-first execution, overlap profiling and the full benchmark campaign are
subsequent work. No MPI wire/API changes, unbounded EB prefetch, new memory policy,
or fixes to the separate 128 MiB admission-sizing issue.

## Implementation plan

1. Expose the next ordered admission slot in EventPool: start at next_slot_id,
   skip contiguous reservations, stop at the first occupied slot or full ring.
   Querying availability never waits or changes the submission/retirement ring.
   Keep reservation tokens and FIFO submission validation from stage one.
2. Allow multiple manager-owned read records in that admission order. Reserve
   every subbatch's full growth budget before I/O, with holds entered separately.
   Slot count bounds outstanding owners. Each record captures its input schedule,
   batch identity and scope. Shared groups are issued once: the schedule's issued
   set is updated at issue time; FIFO submission parses earlier shared groups
   before a later submission consumes them. Do not duplicate ownership charges.
3. Replace first_pending with a bounded queue in _process_batch. Admit the first
   subbatch through existing ordered retirement/backpressure handling, then fill
   available slots before CPU envelope preparation and before each read wait.
   Stop speculative admission on no slot or pre-I/O pressure; retain earlier
   records, submit them in FIFO order, then retry admission. Never trim/flush with
   unsubmitted records. The fill operation itself must not wait for I/O/CUDA.
4. With no queued record, use the existing ordered retirement and pre-I/O recovery
   path for the next subbatch: retire the required slot; if admission still fails,
   flush/trim once and retry, then surface an impossible plan. Retain the current
   byte/credit-pressure fallback for this stage (do not spin or silently drop work).
   A partial read/submission failure is terminal and must never be treated as
   ordinary pre-I/O pressure. Existing cleanup drains all owned records.
5. Add debug-level admission/backpressure messages with batch/subbatch/slot identity
   and reason. Update maintained design to distinguish concurrent read admission
   from the remaining CUDA barrier and ordered completion waits.

## Acceptance

- Deterministic tests through real _process_batch: A and B are issued before the
  first read wait, for per-dgram and grouped inputs; the stage-one code must fail.
  Cover one/two slots, >depth subbatches, refill and ordered output.
- Independent budget holds and real pre-I/O pressure recovery; no nested hold,
  trimming under ownership, premature reuse, unbounded owners or retry loop.
- Shared retained groups read/parse once; input-credit contention progresses.
- Multiple pending read failure/partial issue, early close, CPU preparation error,
  max_events, EndRun, step transitions and delayed consumers retain/drain owners.
- Full GPU unit suite, serial regressions, fresh installed-package checks, focused
  A100 integration tests including the real scheduling path and delayed reads.
  Record GDS/fallback and pinned code SHA. Tests establish admission behavior and
  device correctness, not physical overlap or throughput improvement.

## Review

Claude reviews this plan in a detached worktree before production edits, then
reviews committed implementation and independently generated test evidence.
Default limit: three implementation rounds; each reviewer timeout 15 minutes.
Use the already-authorized Claude connection and restricted read-only helper.

## Plan-review resolutions

I308-S2-PLAN-01: Bind parser storage explicitly. Add identity-checked parser-slot
reservations, distinct from parser window owners. Every submission that will parse
claims a free parser buffer before its hold/read issuance; store the token on its
_GpuSubmission. Both allocation_requirements and parse_window/parse_groups use that
same index, including grouped input_bases. No parser slot is pre-I/O backpressure.
Legacy parser callers skip reserved slots. Parsing consumes the token, transferring
ownership into its window/shared arena (or existing failure quarantine). Clean
pre-parse failures cancel it; unknown CUDA completion keeps the parser's existing
quarantine. Trim must not drop reserved parser storage, and close rejects live
reservations; manager drains/cancels before parser close. Group records with no
new groups need no parser claim. Test unequal cached/empty buffers for both paths,
parser-capacity pressure before reads, cancellation and quarantine ownership.

I308-S2-PLAN-02: Fill only empty unreserved execution slots. Ordered head retirement
or a flush frees slots; fill never retires an execution or yields results. In a
full steady-state ring, the retained policy still normally gives one pending read
plus depth-1 executions. Additional multi-read concurrency occurs when multiple
slots are free (startup/after flush). Refill tests mean admission after ordered
retirement/flush. No steady-state speedup is claimed; later dependency/progress
work can improve it without changing the user's ordered-delivery requirement.

I308-S2-PLAN-03: Reject _process_batch entry with outstanding records before any
packet mutation, and assert no record survives normal packet completion. Failure
of any issued record terminates packet processing: never submit later records or
resume admission; cleanup alone drains them. FIFO pool validation enforces queue
order. Test attempted packet reentry after an interrupted packet and head wait/
submit failure with later owners still pending.
