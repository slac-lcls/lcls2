# Stage-two validation

Stage-one base: 4d7d18b91. Plan review passed at 97ec09edb.
The deterministic new admission regression failed on stage-one production:
two two-slot cases failed at the first wait (only one owner had been issued),
while both one-slot cases passed. Grouped and per-dgram paths are covered.

The candidate installed suite passed 1487 tests (one slow test deselected).
Source and serial checks are recorded alongside the final implementation review.
The isolated source runner uses matching native extensions; installed checks use
the real installed package, adding source only for uninstalled test helpers.

A100 validation is pending. It will use KvikIO's reported runtime path and record
its commit at job start. No GDS, physical overlap, throughput, full issue completion
or multi-rank end-to-end claim is made. The full-ring retirement policy and CUDA
barriers remain unchanged. See scope.md and the maintained design for boundaries.
