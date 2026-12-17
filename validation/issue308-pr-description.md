# Allow bounded concurrent GPU read admission and remove the submission default-stream join

With two available GPU slots, the controller previously waited for the first
subbatch's reads before issuing the next independent subbatch. This change creates
bounded per-submission ownership and execution/parser reservations, allowing both
reads to be issued before collecting the first. Grouped and per-dgram paths retain
their byte-budget, shared-input and failure-cleanup contracts.

Execution submission now uses explicit producer-readiness dependencies instead
of an unconditional default-stream synchronization. User callbacks run with the
assigned execution stream current. Documentation explains stream ownership and
the pinned-output capacity required to avoid blocking publication fallback.

## Deliberately retained behavior

- Keep ordered read collection, submission, occupied-slot retirement and public
  delivery. Filling free slots remains nonblocking, but a full ring normally has
  one pending read plus depth-minus-one executions. Ready-first scheduling and
  opportunistic reuse of another completed slot are deferred. Waiting for a slot's
  producer/registered consumers is a required lifetime fence.
- Keep stock KvikIO. An isolated C experiment rebuilt KvikIO 24.08.02 with its
  private fallback-copy stream changed from CU_STREAM_DEFAULT to
  CU_STREAM_NON_BLOCKING. Actual GPU-copy overlap confirmed that legacy-default
  ordering caused the extra fallback delay. The patch is not adopted: the stream
  helper serves reads and writes, and changing it removes ordering that other
  callers may rely on. C scripts/reports are retained as research evidence only.
- Raw read completion, blocking publication under insufficient pinned capacity,
  shared-state dependencies and terminal cleanup may still block. No whole-pipeline
  wait-free or universal speedup claim is made.

## Validation

- Full SDF correctness on reviewed source `8a560b9f0`: GPU directory **2055
  passed**, including slow cases; remaining CPU group **471 passed, 5 existing
  skips**; all **9 byhand cases passed** after shortening fixture paths to avoid
  the existing 200-character filename limit. Two isolated CPU slow cases reproduce
  the recorded live-logbook fixture mismatch and shmem calibration shape error
  (#351); the latter required stopping its hung parent. This is not a green full
  suite. Two-GPU transport passed with 100 unique events, 50 per GPU. Commands,
  failed attempts and final outcomes are in `validation/issue308-correctness`.
  No performance campaign has started.
- Stage-two admission regressions fail on the prior serial implementation and pass
  for both grouped and per-dgram reads. Source/installed suites each passed 1487
  tests, serial regressions 67, and A100 integration cases 33.
- Stage-three source/installed suites each passed 1489 tests and serial regressions
  79. Across two device jobs, all 98 selected cases passed; the first job's nine
  unavailable-data-path failures and their successful site-path rerun are retained.
- Real MFX run 51, 120 events, batch 20, two execution streams, six [10,10] splits:
  CPU-reference timestamps/sums match, all four steady pairs overlap, and the
  post-fix pool/submit ranges contain no synchronization calls. These are controlled
  CPU-fallback captures, not direct-GDS or multi-rank performance measurements.
- Plan and implementation stages passed independent review. Evidence is in
  validation/issue308-stage{1,2,3}, validation/issue308-datasource and
  validation/issue308-kvikio; the latter is explicitly experimental.

Related to #308. This PR is a scoped increment: broader ready-first progress,
calibrated multi-rank acceptance and repeated 100,000-event performance campaigns remain
outside the completed evidence. It should not automatically close the full issue.
