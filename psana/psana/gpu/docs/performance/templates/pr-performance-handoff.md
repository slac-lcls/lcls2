# Performance campaign handoff

Use the [common campaign guide](pr-regression.md) as the single maintained plan
and execution policy, and the [toolkit README](../../../scripts/performance/regression/README.md)
for command and implementation details. This handoff is an entry point, not a
second template or a fixed run51/six-case campaign.

Suggested task instruction:

> Evaluate PR <URL> using the common performance campaign guide. Establish the
> exact baseline, candidate and toolkit revisions; select a workload and cases
> that answer the question. Detect and announce the cluster, following any explicit
> site request. Record the plan and resolved settings, review needed toolkit
> changes, qualify the actual workload/site, and execute the declared comparison.
> Review results and publish compact measurements and reproduction notes to
> psana-performance. Track unresolved bugs in lcls2 issues. State missing coverage
> and uncertainty; a timing verdict is not permission to merge the PR.

The agent handles preparation and verifies existing evidence rather than asking
the user to set qualification flags. No allocation, runtime, adapter or example
profile is qualified merely by following this document. Reuse suitable evidence
only within its scope; do not start a separate generic overhead study unless the
campaign needs it. Use the independent implementation/review loop requested by
the task, and keep execution and results review distinct.
