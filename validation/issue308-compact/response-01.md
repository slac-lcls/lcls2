# Round-one response

Reviewed code: `51f8b4b1b990cf74a9f1e9a15e720fd69d62e13f`.

- **TC-01 accepted/fixed:** assert that both owners are pending before the injected
  close failure; immediately after that failure assert every future was collected
  exactly once, no registry/reservations/holds remain, and the manager is not yet
  closed. The second close can no longer hide an incomplete first drain. Both
  grouped and per-dgram variants cover this boundary.
- **TC-02 accepted/fixed:** the shared group-runtime `assert_closed` now explicitly
  checks the controller registry and execution reservations, retaining the removed
  standalone test's post-close ownership check for all callers.

Verification: all 51 affected host cases pass (0.61 s). A temporary host-only
method replacement deliberately stops cleanup at the first completed-read error;
both CPU-error cases fail at the new immediate `all(f.gets == 1 ...)` assertion.
This negative control leaves production files unchanged. Normal tests use the
unchanged installed runtime; source/import provenance was verified in round one.
The round-two log records absolute test paths and cwd, addressing the review's
path-provenance limitation. No GPU, full-suite or performance jobs were launched.
