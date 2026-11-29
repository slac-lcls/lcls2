# SDF Sim10 weak scaling: complete 1/2/4-node sweep

All **48 cases passed**: 36 primary timings, three ECC acceptances and nine S
anchors. All three allocations completed 0:0, and the final scheduler, case,
identity, placement and cache checks passed. Four-node weak efficiency is
**80.3–88.6%**, compared with 53.2–55.0% in the archived Perlmutter Stage 3 run.
SDF scaled better for this fixed workload; these measurements do not isolate
which hardware, filesystem or runtime difference caused that result.

Jobs ran on SDF **Ampere compute nodes**, coordinated from sdfiana; no GPU
measurement ran on the sdfiana login host. All jobs completed on November 26,
2026 **Pacific time**. This report was reconciled on November 28. The prior incomplete campaign
and its failed cache attempt remain unchanged and are excluded from this sweep.

## Results

Aggregate events/s are medians of three primary repeats, with 100,000 events per
node (100k/200k/400k total). Weak efficiency is R(N)/(N × R(1)), using this new
SDF one-node baseline. Acceptance and anchors are excluded from these medians.

| Mode | 1 node | 2 nodes | 4 nodes | 2-node efficiency | 4-node efficiency |
|---|---:|---:|---:|---:|---:|
| S | 1978.82 | 3480.03 | 6478.51 | 87.93% | 81.85% |
| E | 1978.49 | 3450.90 | 6358.34 | 87.21% | 80.34% |
| EC | 1882.07 | 3308.24 | 6408.95 | 87.89% | 85.13% |
| ECC | 1774.92 | 3327.26 | 6291.64 | 93.73% | 88.62% |

S reads/stages the Sim10 seeds; E adds expansion to 32 uint16 panels; EC adds
offset-enabled FP32 calibration; ECC adds persistent distributed FP32 cube
accumulation. For example, ECC increased from 1,774.92 events/s on one node to
6,291.64 on four: 3.54× aggregate throughput, or 88.62% of ideal fourfold scaling.
This is weak scaling with increasing total work, not fixed-work speedup.

| Nodes / GPUs | Job | Hosts | Allocation elapsed | Cases |
|---|---|---|---|---:|
| 1 / 4 | 47288926 | sdfampere023 | 44m22s | 16/16 |
| 2 / 8 | 47313914 | sdfampere035/036 | 55m39s | 16/16 |
| 4 / 16 | 47358696 | sdfampere026/027/028/029 | 58m52s | 16/16 |

These elapsed times include setup, native tests, cache conditioning, audits and
teardown. Timed maximum-rank loops include delivery, drain, final synchronization
and in-loop safety/memory checks, excluding setup/JIT/constants, cache conditioning,
post-loop verification, cube export/global reduction and teardown.

| Nodes | Primary-loop range | Maximum timing CV | Maximum absolute S-anchor drift |
|---|---:|---:|---:|
| 1 | 49.26–56.72 s | 1.73% | 2.49% |
| 2 | 56.59–61.01 s | 2.53% | 2.51% |
| 4 | 60.11–64.82 s | 2.66% | 3.01% |

CV is sample standard deviation of loop seconds divided by their mean. All CVs
are below the 5% noisy threshold; all anchor drifts pass the separate 5% hard
gate. Loops are about 49–65 seconds, including many below 60 seconds. The fixed
event count was preserved; this does not establish a steady-state plateau.

## Cache eviction and NIC evidence

Owner-scoped POSIX_FADV_DONTNEED eviction ran before every case on every node,
using the reviewed five-file concurrency fix. Both complete mincore scans had
to report zero resident pages across all five qualified private JF payload files.
The unchanged gate permits at most three attempts within 180 seconds. Eviction
and verification are outside the processing timer. All **112 per-node gates
passed**, including 32 that required a second attempt; none needed a third.

| Nodes | Gates | Gates requiring retry | Elapsed range |
|---|---:|---:|---:|
| 1 | 16 | 1 | 47.64–119.56 s |
| 2 | 32 | 15 | 47.07–126.72 s |
| 4 | 64 | 16 | 47.10–129.89 s |

The slowest gate was **129.89 s**. The original attempt's serial helper had
reached zero only after 192.69 s and correctly failed. The reviewed fix creates
retry margin by overlapping file operations; it does not relax residency,
coverage or deadline checks. The cause of the original residual pages remains
unknown. This complete sweep used fresh, mutually consistent bundles and a new
baseline; it does not combine old and new attempts.

This establishes cold **client page cache**, not cold storage-server caches.
Backend caches and other users' shared-storage contention were uncontrolled.
NIC snapshots recorded non-loopback `/sys/class/net` RX/TX byte counters once per
node immediately around the processing loop. They include unrelated host traffic
and small barrier/progress-write overhead beyond the exact timer boundaries.
The following are median aggregate host-interface deltas across the three
primary repeats, decimal MB, summed over the participating nodes:

| Mode | 1-node RX / TX MB | 2-node RX / TX MB | 4-node RX / TX MB |
|---|---:|---:|---:|
| S | 16.82 / 167.72 | 38.44 / 381.21 | 101.21 / 819.16 |
| E | 17.59 / 167.80 | 39.98 / 385.40 | 105.86 / 833.53 |
| EC | 17.95 / 177.03 | 43.38 / 404.20 | 84.34 / 828.79 |
| ECC | 19.19 / 187.66 | 41.93 / 399.41 | 84.85 / 843.49 |

Individual RX deltas vary substantially: two-node EC repeats span
42.05–168.87 MB (about 4×), while four-node first-repeat S/E RX was
215.69/215.28 MB. See validation.json networks for every recorded case.
The medians should not be treated as stable per-mode storage measurements.

These counters do **not** establish complete storage-path traffic coverage. They
cannot support a NIC saturation or storage-bandwidth conclusion. Logical payload
rates in the raw records likewise are not measured wire or backend-disk rates.

## Reproducibility and correctness

The workload used prjdatpsana run 4, JF streams s005–s009 and matching SMD,
32 panels, 100k events/node, batch 200/BD, four BDs/four GPUs per node. The same
qualified private shared-WekaFS input and published run-4 calibration selection
were used throughout. No published data was modified, no node-local substitute
was used and no detector-DB fallback was permitted. SDF-native PR331 framework
`5bd5c7ba300cf0a0894b5b904d3975d5ba0b3cad` and installed hashes were common to
all groups. Frozen adapter source is `5a87088dc746b9e051c0d5eac2d1715eff29a10f`.

There was one global Smd0, one global EB and four active BDs/distinct GPUs per
node: 6/10/18 ranks. Per-case placement checks verified physical affinities,
GPU identities and nonzero events on every BD. Seven disjoint physical cores/BD
and three/helper, NUMA interleave=all and explicit MPI host ordering were retained.
Actual event delivery per host need not be exactly 100k. Allocations used
lcls:data@ampere / normal, exclusive resources, 112 requested CPUs and four A100s
per node, no requeue and 03:16:00 limits. Groups were submitted separately only
after predecessor scheduler and case gates passed; the sweep stops at four nodes.

KvikIO compatibility/POSIX fallback remained ON and direct I/O off: four workers
per BD, 1 MiB tasks, 16 MiB bounce, one CUDA stream/BD, 512 KiB bulk target,
6 GiB device budget and 64 MiB pinned D2H budget. This is not a GDS comparison.
The reused SDF installation uses Python 3.11.14, CuPy 14.0.1, KvikIO 26.10.00,
CUDA 12.9, mpi4py 4.1.1 and OpenMPI 5.0.8; GCC 14.3 differs from PM's GCC 13.2.

All native device checks passed in each allocation: **812 tests and 280 descriptor
guards** across the 4+8+16 GPU placements. Fresh preflight job 47285963 separately
passed 116 native tests and 40 guards. Device JSONs omit UUIDs; attribution is
through the launcher's per-UUID CUDA_VISIBLE_DEVICES assignment, placement and
distinct guard receipts. All three ECC acceptance cases passed sampled
CPU-reference numerical checks on every BD. This is sampled acceptance, not
exhaustive numerical checking of every timed pixel.

## Comparison and evidence

Four-node SDF efficiencies are 81.85% (S), 80.34% (E), 85.13% (EC), 88.62% (ECC).
Archived PM Stage 3 efficiencies are 53.19%, 53.19%, 54.97%, 54.96%, respectively.
Each site uses its own one-node baseline. The higher observed SDF efficiency is
clear for this workload, but the cross-site comparison is descriptive: GPU/node
hardware, storage systems, runtime/compiler and contention differ. It does not
identify storage as the cause or prove peak sustained performance.

[Perlmutter closeout](../../../perlmutter/sim10-xpp-cube/2026-11-25-scaleout-closeout/README.md), [all 48 samples](runs.csv), [summary](summary.json),
[independent reconciliation](validation.json), and [compact archive](../../../../../../notes/archives/sdf-sim10-scaleout-20261128-complete/).
[Cache diagnosis](../../../../../../scripts/campaigns/sdf-sim10-scaleout-20261125/cache_diagnostic/README.md) and [preparation/review records](../../../../../../scripts/campaigns/sdf-sim10-scaleout-20261125/resubmission/README.md) preserve the failed attempt, fix and new preflight.

The archive retains exact plans/commands, scheduler outcomes, compact per-rank
records, placement/runtime/device evidence, all cache receipts and a raw-file
hash index. Large raw event lists remain on shared scratch at
`/sdf/scratch/users/m/monarin/agent-work/lcls2/sdf-sim10-20261125/attempt02`.
The export excludes no cases from this successful sweep. The summary's generic
exclusion-policy string describes how failed groups would be handled; no group
failed here. The previous incomplete report remains separately archived.

The new reporting validator initially compared delivered-event counts against
BD counts; it was corrected to compare node_events and independently require
four BDs/host. Its final reconciliation passed all 48 raw hashes/rates, 12
median/CV/efficiency cells, placement, 112 full-file cache receipts and native
acceptance counts. This reporting-only correction changed no run or result.
Independent final closeout review round 2 **passed** at
`ab2554cd574889f7e53faea50964d7ab9ffaaba2`, with no blocking findings.
[Review](../../../../../../scripts/campaigns/sdf-sim10-scaleout-20261125/reviews/complete-closeout-review-02.json) and
[responses](../../../../../../scripts/campaigns/sdf-sim10-scaleout-20261125/reviews/complete-closeout-responses-02.md) preserve its limitations and nonblocking findings.
[Supplemental checks](supplemental-checks.json) independently recompute the nine
anchor ratios from CSV and verify each group's cache retry/range table.

Committed text receipts have whitespace/EOF normalization; raw-index hashes
refer to untouched scratch originals. JSON measurements retain their bytes.

The per-group label `passed_pending_scheduler_review` is the frozen runner's
terminal label, retained verbatim. Final scheduler and identity checks have
passed, as recorded in validation.json and scheduler-summary.txt. The latter
uses Pacific site-local timestamps; archived submission/slurm receipts use UTC,
so the four-node completion is November 27 in UTC and November 26 in Pacific.
