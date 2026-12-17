Final independent plan review round3 at b153b30e76485818d5d5b95c3bbe8387f330ddbf.
Read review-02.json and response-02.md in validation/issue308-performance.
Prior findings01..05 were verified resolved; assess06..09 fixes and regressions.
Do not assume approval or require native evidence that the handoff explicitly
states is still pending. No runtime or toolkit changes are being reviewed.

H input remains readable INSIDE this worktree:
build/review-inputs/toolkit/psana/psana/gpu/scripts/performance/regression/
build/review-inputs/toolkit/psana/psana/gpu/docs/performance/templates/
build/review-inputs/toolkit-git-blobs.txt
44 exported files were independently byte-checked against aa9d283 Git blob IDs
by the coordinator. They reside under the existing ignored build directory and
are review-only evidence, not another execution entry point.

Scope plan.md/TASK.md/bootstrap.sh. New corrections distinguish Perlmutter HNI
full-prefix qualification vs per-sample netdev summaries/HNI diagnostics; contract
required before correctness; realistic separate qualification allocations and
per-cell26-sample measurement cohorts; explicit PR298 API-base gate; mechanism
justification for two-slot extension, without falsely saying readiness only
executes with two slots. Check the final plan against H and prior feedback.

Source/toolkit bundle and correctness archive have been copied to the intended
new Perlmutter scratch directory. Final docs/checksum verification and bootstrap
are still pending. No job or performance measurement exists. Coordinator will
record final transfer receipts after review; do not mistake preparation for a
measured performance result. Exact A/B/H and accepted known CPU-test exceptions
are unchanged. Stock KvikIO, no C, FIFO maintained.

Read-only review; no edits/jobs/delegation. Keep concrete examples in finding
fields when useful. A missing result is a limitation, not a fabricated pass.
