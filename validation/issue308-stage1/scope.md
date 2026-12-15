# Issue 308, stage one: submission ownership and slot reservation

Base: origin/features/psana2-gpu at ad27ccad866b4f2b6c11e3b8a60522a83854d4de.
Branch: fix/gpu-submission-ownership-308.

The user approved stage one of the concurrency refactor and requested independent
review of both this plan and the final implementation. Preserve current execution
submission, event delivery, transition, and slot-retirement order. Do not implement
the fill-slots/progress scheduler, completion polling, out-of-order submission or
retirement, remove CUDA barriers, or promise performance improvements in this stage.
No changes to public task APIs, MPI transport, memory policy, or packet/step support.
The separate 128 MiB admission-sizing issue is excluded.

## Plan

1. Add an internal identity-checked EventPool slot-reservation token. Reserving
   an empty slot performs no CUDA wait and makes the slot unavailable to another
   owner until submission consumes the reservation or cancellation releases it.
   Distinct free slots can be reserved before submission; submissions still follow
   the existing ring order. Reject stale, duplicate, foreign, occupied-slot and
   wrong-order operations before GPU work. Preserve unreserved direct EventPool
   callers where safe. Explicit reservations cannot be bypassed by such callers.
   Cancellation must not release an occupied execution or advance delivery order.
2. Replace manager singleton pending-read/reservation fields with bounded per-
   submission records indexed by reserved slot. Each record owns its subbatch,
   immutable scope via that subbatch, batch identity/group-schedule context, slot
   token, allocation hold, pending reads/group keys, and completed read result.
   Stage one enforces at most one unsubmitted manager record (the scheduler
   remains serial); the registry and tokens prepare for later bounded admission.
   A hold is entered only during its own issue or submit phase, never nested.
   Registration occurs before I/O; retain ownership through wait until execution
   submission transfers ownership or cancellation/cleanup completes.
3. Thread the record's explicit slot/stream and batch context through grouped and
   per-dgram paths. Keep retained input groups owned by InputGroupPool and preserve
   its bookkeeping optimization; records reference groups without duplicate reads
   or charges. Keep the current one-at-a-time scheduling call sequence intact.
4. Make failure boundaries explicit: pre-I/O admission failure releases reservation;
   partial group submission remains owned and drainable; read failure drains all
   successfully submitted reads; submission failure respects EventPool/parser
   quarantine. Cleanup attempts every outstanding record and releases each hold and
   token exactly once only when completion permits it. Preserve unknown-completion
   owners for retry. Close/finish and early iterator close remain idempotent.
5. Document the new ownership boundary and what scheduling is still deferred.

## Acceptance

- Deterministic CPU tests of two distinct reservations, exhaustion, stale/foreign
  tokens, FIFO submission, cancellation and occupied-slot protection.
- Manager tests for independent holds/records, grouped and per-dgram ownership
  through read completion, successful transfer, pre-I/O failures, partial read
  failures, submission failures and repeated cleanup; no premature slot reuse.
- Existing order/transition/step/stateful-task, retained-result, input-group,
  admission, file-ownership and close tests remain passing.
- Run the GPU unit suite using the isolated Python source and explicitly identified
  native-extension fallback if needed. Run focused device integration tests in a
  bounded compute allocation if available. Record environment and limitations;
  CPU stubs do not prove CUDA behavior, and this stage does not prove concurrency.
- No large benchmark campaign is required for this ownership-only stage.

## Review contract

Codex implements; Claude independently reviews read-only detached worktrees.
Review this plan before implementation, then review committed implementation and
validation evidence. Default limit is three implementation review rounds, with a
15-minute timeout per invocation. Record findings and responses; only a review of
the latest code with no unresolved blockers plus passing required checks is a pass.

## Plan-review resolutions (I308-PLAN-01 through 07)

- Classify pressure by actual submission state, not exception type. Track successful
  group keys even on partial issue failure. A post-I/O pressure error becomes a
  terminal submission error, retains its record/token/hold, and cannot enter the
  existing flush/trim/reissue handler. A pre-I/O failure cancels the record first;
  retry recomputes its hold after trimming. Test a later-group pressure failure.
- Trimming requires no active executions, reserved slots or submission records.
  This prevents cached-capacity estimates from becoming stale under a hold.
- Successful EventPool submission consumes its reservation into the occupied slot.
  A clean submission failure leaves the token valid for the manager to cancel and
  does not advance the ring or manager submit sequence. Unknown CUDA completion
  consumes the token into the existing quarantined failed slot and advances only
  the pool's existing failure ring bookkeeping. The manager releases the unused
  hold remainder, never the quarantined execution. Stale tokens cannot release it.
- Preserve execution flush before read-record cleanup. At the existing
  _drain_pending_gpu_read cleanup entry, attempt every record and every pending key
  even after errors. Release cancellable tokens and then unused holds only once
  read completion is proven. Unknown completion retains both for a retry. This
  occurs before group-pool, parser and reader close. Tests cover later-key drain,
  retained unknown completion, repeated cleanup, and failure transfer to quarantine.
- Reserved slots are excluded from active_count and skipped by producer retirement
  and flush; expose reserved_count separately. Cancelling the head does not advance
  the ring. A later reserved slot still cannot submit until the head is filled.
- Preserve tolerant initialization for __new__ fixtures, and keep cleanup/issue/wait
  method names. Update fixture private state and fake pools to the new record/token
  API where necessary, preserving original behavioral assertions. Relevant fixtures
  include test_gpu_admission, test_gpu_task, test_gpu_producer, group_test_support,
  gpu_group_fixture, test_core, and test_gpu_process_batch_transitions.
