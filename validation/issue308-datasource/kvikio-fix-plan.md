# Issue 308: plan to remove fallback-copy default-stream coupling

Status: proposed; no production or dependency code edited, no GPU experiment run.
Base psana checkout: `220dcd070` on `fix/gpu-stream-readiness-308`.
Continue all new work on SDF; preserve the recovered Perlmutter reports as evidence.

## Current behavior and goal

The existing `EventPool.submit` fix is intact. Slot streams are nonblocking;
parser/config/input readiness is explicit, and submission no longer joins the
legacy default stream. Reader completion and producer/consumer retirement remain.

The remaining 277 ms gap is in KvikIO 24.08.02 CPU fallback, not EventPool:

| Actor | Current recorded stress B | Intended after change (prediction) |
| --- | --- | --- |
| Prior slot 0 | Finishes around 1145 ms; retire before reuse | Still retire before reuse |
| Legacy background, stream 7 | Runs until 1424.939 ms | May keep running independently |
| KvikIO first H2D, stream 15 | Enqueued 1147.594 ms; starts 1424.945 ms | Starts while background remains pending |
| Worker copy completion | Synchronizes stream 15 before reusing bounce buffer | Same completion fence remains |
| psana read completion | All futures/byte counts checked before parser | Same completion contract remains |

Those are old-report coordinates, not promised times for a new SDF run.
The original 534.542 ms gap from submit3 return to submit4 entry includes
217.621 ms of slot retirement and 312.294 ms of read wait. The worker's
277.508 ms sync overlaps the caller's read wait and is not an extra additive cost.

KvikIO's matching release source, `cpp/include/kvikio/posix_io.hpp`, creates
the per-worker copy stream with `CU_STREAM_DEFAULT` (line 71), queues H2D and
synchronizes that stream (lines 236–244). Changing the Python current stream
around `pread` would not control this internally created stream.
The upstream main source inspected for this plan also still uses
`CU_STREAM_DEFAULT` in `cpp/src/detail/stream.cpp`; an upgrade alone has not
been established as a solution. Inspected upstream sources are listed below.

Additional read-only trace check: `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION`
correlation 3846 explicitly records stream 15 for the worker sync. The earlier
investigation note's limitation that the sync stream was inferred is superseded
by this field. It still does not establish a full dependency graph or patched
behavior. Correlation 3839 connects the queued H2D to its GPU execution.

## Implementation direction

1. **Freeze an SDF baseline and identify the loaded dependency.** Inventory
   Python/CuPy/KvikIO, CUDA runtime/driver, actual loaded extension/shared-library
   paths and hashes, compiler and compat-mode settings. Recovered Perlmutter
   prefixes are provenance, not runnable SDF environments. Use one fixed psana
   B build for both new arms. If rebuilding 24.08.02 on SDF requires another
   supported toolchain, make that explicit and rebuild both arms identically;
   do not substitute versions in only one arm.

2. **Build baseline and patched KvikIO from the same pinned source.** For the
   first controlled experiment, change only its fallback-copy stream creation
   from `CU_STREAM_DEFAULT` to `CU_STREAM_NON_BLOCKING`. Keep
   `StreamSynchronize`, pinned bounce-buffer ownership, future completion,
   byte checks, error draining, and stream lifetime unchanged. Two separate
   build/install prefixes and the same test script distinguish the arms.
   No global environment update, binary pointer patch, LD_PRELOAD flag override,
   or production psana scheduler refactor is part of this experiment.

3. **Audit the shared-helper contract before adopting a package fix.** In this
   release `StreamsByThread` serves fallback reads and writes. Removing implicit
   ordering can expose callers that leave default-stream work touching the same
   source/destination. The psana read path is safe only after the previous
   slot's producer and registered consumers retire, with no outstanding writes
   to the new destination; parsing starts only after all read futures complete.
   Trace these invariants through `_retire_issue_and_yield`, reader input holds,
   failure handling, and close. In the dependency tests, explicitly join any
   producer before a fallback write and complete a read before consuming its
   destination. Inspect upstream API guarantees and other callers before wider
   use. If the general helper contract cannot be safely changed, stop package
   adoption and design a read-specific/opt-in stream policy; do not silently
   change arbitrary KvikIO users' ordering. The isolated experiment may proceed
   under the explicit psana buffer-ownership contract.

4. **Use the smallest GPU reproduction first.** Force KvikIO CPU fallback;
   warm up stream creation, JIT and allocations. Use known file bytes, a reusable
   GPU destination whose prior consumers are complete, and a preallocated
   independent default-stream delay writing a disjoint scratch allocation.
   Launch background immediately before issuing `pread`. Capture NVTX for read
   issue/future collection, worker CUDA APIs, GPU copies, and background kernel.
   Both arms must read the same file and verify all bytes. Actual copy execution
   before background completion, together with nonblocking stream metadata,
   establishes the improvement; a shorter CPU call alone does not.

5. **Validate ownership and failure paths.** Exercise multiple reads/chunks,
   repeated slot reuse, one and multiple KvikIO workers, and supported explicit
   producer/consumer synchronization. Test early close with reads outstanding,
   partial submission failure and short-read failure: drain all submitted futures
   before releasing destinations, handle owners or slot claims. Repeat the
   existing focused reader/slot unit tests and real GPU readiness/lifetime tests.
   A shared-helper package candidate also needs fallback write correctness with
   explicitly completed GPU producers and a no-background read/write companion.
   Timing is report-based evidence, not a flaky elapsed-time pytest assertion.

6. **Repeat the real DataSource test with a new comparison.** Label the new
   arms clearly: baseline is psana B + original KvikIO; candidate is the same
   psana B + patched KvikIO. Do not reuse A/B directories or mix this comparison
   with the original psana A/B. Use MFX run 51, 120 events, batch 20, 2 slots,
   1.46 GiB budget, 64 MiB publication pinned cap, raw sums/no calibration,
   bulk reads off, 250 ms task delay and 500 ms background. Re-measure admission
   on SDF: require [10,10] and the same cost window rather than assuming it.
   Locate and verify the SDF copy of the dataset before launching; never reuse
   Perlmutter data paths or silently switch to synthetic input. Check exact
   timestamps/sums against a separate CPU pass. Keep the first 40 events as
   warmup and inspect every later refill, plus a no-background companion.
   Use equal warmup for both builds and reverse arm order for a confirmation
   pair if cache/timing asymmetry obscures attribution.

7. **Review and package only after evidence passes.** Independent plan review
   precedes code changes. Review the exact dependency patch, any retained harness
   changes, ownership evidence and new profiles before adoption. Record source
   SHA, patch, build/import/native hashes and reports; no installation into a
   shared environment or upstream publication is implied by this plan. Decide
   separately whether to carry a pinned patch or seek an upstream change.

## Pass/fail criteria and remaining waits

- Baseline locally reproduces a queued fallback copy behind independent legacy
  work. Failure to reproduce is inconclusive, not evidence of a successful fix.
- Candidate's copy starts and completes while that background remains active;
  the identified extra enqueue delay is absent across all measured refills.
  Resolve stream IDs from the new capture; they need not remain 7/13/14/15/16.
- All bytes in the microprobe and all event timestamps/sums in DataSource match;
  no slot overwrites, outstanding future releases, missing events, or duplication.
- DataSource still has 6x[10,10], two execution streams, sustained 4/4 steady
  same-batch overlaps, zero blocking publication fallback/pressure trims and
  bounded stable read buffers/pinned publication usage.
- No-background cases retain correct ordering and overlap; investigate new
  long waits rather than attributing every change to stream flags.
- Occupied-slot retirement and the time to read/copy real bytes remain. Keep
  the same future and copy-completion fences. Removing unrelated background
  coupling does not make the entire pipeline wait-free or change FIFO delivery.
- Test source and package integration changes in review; do not claim direct
  GDS, calibration, MPI, or untested bulk-read modes from this CPU-fallback run.

## Scope and storage

This turn prepares and reviews a plan only. No production implementation or
compute submission is required for plan acceptance. New temporary dependency
worktrees/builds and profiles belong under the existing shared-scratch task root,
with unique attempt directories and sufficient free space; preserve active
environments. Read-only review uses a detached checkout at the base SHA and the
exact proposed plan in its context, without committing a proposal as runtime code.
Keep small plan/review/patch records durable in the existing issue308 recovery
directory. Large artifacts remain on shared scratch. Future SDF batch jobs use
the supported `lcls:data` / `normal` association after scheduler verification.

## Sources inspected

- Current checkout: `psana/psana/gpu/gpu_stream.py` (slot lifecycle and submit),
  `gpu_events.py` (admission/retirement/read order), `gpu_kvikio_read.py`
  (destination ownership, futures, byte validation and draining).
- [KvikIO 24.08.02 fallback stream and copy](https://github.com/rapidsai/kvikio/blob/v24.08.02/cpp/include/kvikio/posix_io.hpp).
- [Upstream main stream cache](https://github.com/rapidsai/kvikio/blob/main/cpp/src/detail/stream.cpp)
  and [fallback copy](https://github.com/rapidsai/kvikio/blob/main/cpp/include/kvikio/detail/posix_io.hpp),
  inspected 2026-12-16. Main is mutable; freeze an exact SHA before building.
- `kvikio-read-wait.md`, `refill-waits.json`, and the recovered stress/natural
  SQLite files. The existing inspection script reproduces the refill accounting.
