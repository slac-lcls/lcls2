# Stage-two validation

Stage-one base: 4d7d18b91. Plan review passed at 97ec09edb.
The deterministic new admission regression failed on stage-one production:
two two-slot cases failed at the first wait (only one owner had been issued),
while both one-slot cases passed. Grouped and per-dgram paths are covered.

The candidate installed suite passed 1487 tests (one slow test deselected).
The source suite also passed 1487 tests (one slow test deselected); 67 serial
regressions passed. Source and installed production modules match the Git blobs
at code commit 8d1fee96efe01159d0347560fa51980b06be25a8; see source-manifest.json.
The isolated source runner uses matching native extensions; installed checks use
the real installed package, adding source only for uninstalled test helpers.

A100 job 63198496 passed all 33 focused integration tests, including both new
concurrent-admission cases with unequal parser caches and exact field values.
The job logged code commit 8d1fee96efe01159d0347560fa51980b06be25a8 at start;
the only untracked files were the validation evidence being assembled. Python
3.9.20, CuPy 13.6.0, CUDA 12.9, A100-SXM4-40GB, KvikIO CPU fallback. It requested
one GPU/8 CPUs on lcls_g premium with a 10-minute limit; see accounting for the
actual allocation. The single-process suite used device 0 and the installed
package. The first two-slot host admission tests fail against stage-one code,
while one-slot behavior passes. Host runs emit MUNGE environment warnings even
with passing tests; they do not constitute multi-rank execution evidence. No GDS, physical overlap, throughput, full issue completion
or multi-rank end-to-end claim is made. The full-ring retirement policy and CUDA
barriers remain unchanged. See scope.md and the maintained design for boundaries.

Independent implementation review passed at `72a2137452281e182a092927d4fa97d7e54a25bb`,
with no blocking findings. One optional host-only coverage suggestion is explicitly
deferred in implementation-response-01.md. Production/test code remains `8d1fee96e`;
subsequent commits only record evidence. Stage one is pushed on
`fix/gpu-submission-ownership-308`; stage two is committed locally on
`fix/gpu-concurrent-read-admission-308`.
