# Scaling follow-up: investigate the Lustre read path

The dedicated [Perlmutter staging-only A/B/C/D* report](../../sim10-staging/2026-11-28-io-decoupling/README.md) now collects the diagnostics and replay details. The [application-scaling report](README.md) compares Perlmutter with SDF. This earlier combined summary is retained for continuity.

**B scales approximately linearly when timed Lustre reads are replaced by node-local RAM.** It retains the full MPI pipeline, full payload reads/H2D, GPU parsing, event identities and buffer lifetimes. Investigating Lustre read throughput, concurrency and scaling is therefore the next priority; the evidence does not yet isolate filesystem servers, client behavior, access patterns or network traffic as the cause.

## Perlmutter A/B/C/D*

Aggregate logical payload **GiB/s**, medians of three repetitions; 16 BDs and four GPUs/node. These are not physical network/storage bandwidth measurements.

| Diagnostic | What it measures | 1 node | 2 nodes | 4 nodes |
|---|---|---:|---:|---:|
| A | Full MPI pipeline, Lustre reads; paired controls from C | 9.98 | 17.04 | 34.55 |
| B | Full MPI pipeline, bounded RAM replay | 26.78 | 53.49 | 109.20 |
| C | Independently paced readers, original Lustre payloads | 9.80 | 17.49 | 32.39 |
| D* | Independently paced RAM replay; exploratory | 25.16 | 46.59 | — |

**B is the strongest scaling evidence:** doubling nodes approximately doubles throughput even with MPI dispatch intact. **C gives no consistent gain over matched A**, which further motivates investigating the remote read path. A here is the accepted same-allocation control from C; the older unstable four-node A result is excluded.

The Lustre-backed A/C runs already achieve **86.5%/82.6% four-node efficiency** at 16 BDs/node. The throughput gap is large even at one node (B/A about 2.7×); A's four-node rate is about 3× the original four-BD application's seed-staging rate. These diagnostics therefore motivate read-throughput/concurrency and residual-scaling tests, but do not establish that a Lustre throughput ceiling caused the original 53–55% application efficiency.

**D* is closed after one and two nodes.** Its same-allocation B controls were 27.48/53.98 GiB/s, making D* 8.4%/13.7% slower. Independent replay introduces implementation and pacing differences, so this is not a direct MPI communication-overhead measurement. The slowdown alone does not prove an implementation bug. Retain the results without using them to quantify MPI overhead; no four-node D run is planned.

All listed accepted cases passed their applicable correctness and stability checks. B uses 800k logical events/node with primary loops over 60 seconds; A/C use 100k original events/node; C loops lasted approximately 30–43 seconds. C's approved two-/four-node variability gate is 15%; paired A and B/D retain 5%. D* uses 800k/node and loops over 60 seconds. Historical B and A/C used different allocations and GPU-memory configurations; avoid exact cross-campaign overhead subtraction.

B/D stage one shared 4,000-event bank/node from Lustre before timing, then perform full payload reads from `/dev/shm`. The DataSource benchmark adapter repeats source detector values while preserving unique logical timestamps and normal ownership/drain; each event still transfers 3,358,200 payload bytes. MPI carries descriptors, while BDs read the payload. “Events/node” is a weak-scaling normalization, not an equal host quota. Preload is excluded; replay adds Python offset/identity checks, a timestamp patch and 80 metadata H2D bytes/event. This is a benchmark adapter, not a built-in DataSource replay option. Detailed [B](../../../../../../notes/archives/io-decoupling-followup-20261128/B-results.md) and [C](../../../../../../notes/archives/io-decoupling-followup-20261128/C-results.md) records retain the full checks and limitations.

## SDF application scaling

SDF used shared **WekaFS**, four BDs/four A100 GPUs per node, 100k events/node and three repetitions. All 48 cases passed. Aggregate events/s:

| Mode | 1 node | 2 nodes | 4 nodes | 4-node efficiency |
|---|---:|---:|---:|---:|
| S: seed staging | 1978.82 | 3480.03 | 6478.51 | 81.85% |
| E: panel expansion | 1978.49 | 3450.90 | 6358.34 | 80.34% |
| EC: calibration | 1882.07 | 3308.24 | 6408.95 | 85.13% |
| ECC: cube accumulation | 1774.92 | 3327.26 | 6291.64 | 88.62% |

SDF achieved **80–89%** four-node weak-scaling efficiency versus **53–55%** in the original Perlmutter application campaign, which also used four BDs/node. Each uses its own one-node baseline. This is descriptive cross-site evidence; hardware/runtime/storage differences prevent a causal WekaFS-versus-Lustre conclusion. It is separate from the 16-BD A/B/C/D* diagnostics.

SDF's maximum timing CV was 2.66%, maximum anchor drift 3.01%, and all 112 client-cache gates passed; backend caches were uncontrolled. Loops lasted about 49–65 seconds, so no steady-state plateau is claimed. Numerical acceptance was sampled. NIC counters do not establish complete storage-traffic coverage or saturation. See the [compact source evidence](../../../../../../notes/archives/io-decoupling-followup-20261128/README.md).

**Next:** measure matched Lustre reads, request layout and client concurrency to locate the limitation. B shows that the pipeline can scale well without timed Lustre reads; it does not by itself prove a filesystem defect.
