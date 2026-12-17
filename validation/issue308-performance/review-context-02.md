Re-review doc-only performance plan/handoff at supplied commit1dda75a2a.
Prior round: validation/issue308-performance/review-01.json; responses:
response-01.md. Independently assess fixes and new issues; do not assume pass.

The review-input access gap is repaired. H's complete common regression toolkit
and template docs are now INSIDE this review workspace at:
build/review-inputs/toolkit/psana/psana/gpu/scripts/performance/regression/
build/review-inputs/toolkit/psana/psana/gpu/docs/performance/templates/
Git blob inventory: build/review-inputs/toolkit-git-blobs.txt.
These generated review-only files (under the already ignored build directory) were exported using git archive from exact H
aa9d283d758e42bc68d65aaac22fbae77a9d3559. They are not production modifications
or another execution entry point. Read these local paths, not the denied sibling.

Primary scope remains plan.md, TASK.md and bootstrap.sh; consistency with the
correctness records and PR draft. Specifically finish PERF-PLAN-01's H consistency
check: fixed workload/settings/private-API gates, A/A before A/B, timing/95%
Student-t and±5% semantics, cache/NIC evidence, timeout headroom and allocation
assumptions. Check PERF-PLAN-02..05 fixes and distinguish required qualification
still pending from claimed executed evidence. No native performance result exists.

The shared toolkit passed152 offline unit tests (retained log); this is not
runtime/hardware qualification. Coordinator verified source's build helper accepts
--prefix/--build-dir/--build-type as required by prepare_runtime. The bundle and
destination checksum verification will occur after review; pending transfer-file
existence is not a claim of a completed transfer. The correctness archive SHA
was obtained directly with sha256sum and is recorded in TASK.md.

User accepted the two known CPU slow failures and authorized performance testing
and Perlmutter fallback. Do not adopt experimental KvikIO C or change FIFO. No
performance job or publication has been submitted. H/A/B are distinct immutable
identities; changed H for two-stream extension requires a new review/qualification.

Read-only review only; no edits/jobs/delegation. Use concise concrete examples for
substantive findings in existing schema fields. Mark unavailable evidence honestly.
