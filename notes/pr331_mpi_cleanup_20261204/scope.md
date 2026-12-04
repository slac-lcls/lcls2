# PR331 MPI cleanup integration

Base: b36935d895c796f100fb97516ff5da97c53c3dd9.
Port the reviewed SMD0 distinct-rank fix and master EB-BD cleanup correction
onto PR331 without importing unrelated master changes. Preserve the existing
SMD/GPU envelope on every nonempty EB reply, and zero-byte termination.
Include focused protocol tests, explicit MPI byhand tests, CI selection, and
changelog. Leave issues #379–#383 outside this change.

Validate A/A-again/B ordering, final EndStep/EndRun on every peer, no leftover
requests, one terminator per peer, two runs, empty/final/data batches, queued
requests, and explicit/ordinary destinations. Run both full and byhand suites.
Use the actual BD envelope decoder in the deterministic regression and verify
the outer envelope independently so compatibility fallback cannot mask errors.

Codex implements; restricted Claude independently reviews the exact code SHA,
up to three rounds. Review evidence is supplied by the coordinator. Publish
only scoped code/tests and public-safe review summaries; keep raw site-local
evidence outside the published branch. User authorized updating PR331 and
opening/cross-linking the separate master cleanup PR after verification.
