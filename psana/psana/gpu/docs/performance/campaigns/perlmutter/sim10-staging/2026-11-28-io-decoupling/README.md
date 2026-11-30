# Perlmutter staging-only scaling: A/B/C/D*

**The full MPI pipeline scales approximately linearly with node-local RAM replay (B). Removing per-batch MPI dispatch while retaining Lustre reads (C) gives no consistent improvement over matched A controls.** This points to remote read throughput, concurrency and access patterns as the next investigation target. It does not identify a specific Lustre server, client or network bottleneck.

This report brings together completed November 2026 diagnostics; no new measurements were run for this November 30 synthesis. All experiments below ran on Perlmutter. They measure **Stage S: full payload reads, H2D and GPU parsing**, with **16 BDs and four GPUs/node (four BDs/GPU)**. Timed primaries exclude expansion, calibration and cube accumulation. Acceptance and warmup witness computation are separate.

## Results

Aggregate logical payload **GiB/s**, medians of three uninstrumented primary repetitions. Each event requests five JF datagrams totaling **3,358,200 bytes**. Rates are requested bytes / `2**30` / processing-loop seconds, including delivery, completion and final drain; preload, setup/JIT, acceptance, warmup, profiling and post-loop audits are excluded. These are not physical network or storage bandwidth measurements.

| Diagnostic | Timed payload source and dispatch | 1 node | 2 nodes | 4 nodes |
|---|---|---:|---:|---:|
| A | Lustre; full MPI pipeline; accepted paired controls from C | 9.98 | 17.04 | 34.55 |
| B | Node-local RAM; full MPI pipeline | 26.78 | 53.49 | 109.20 |
| C | Lustre; independently paced readers using captured A assignments | 9.80 | 17.49 | 32.39 |
| D* | Node-local RAM; independently paced readers; exploratory | 25.16 | 46.59 | — |

Each diagnostic's weak-scaling efficiency is `100 * R(N)/(N * R(1))`, using its own one-node median and increasing total work:

| Diagnostic | 2-node efficiency | 4-node efficiency |
|---|---:|---:|
| A | 85.32% | 86.50% |
| B | 99.85% | 101.93% |
| C | 89.25% | 82.62% |

B's slightly greater than 100% value describes these allocations; it is not a claim of superlinear capacity. C/A is **0.982 / 1.027 / 0.938** on 1/2/4 nodes. The unstable older four-node A result is excluded; A in this table comes from C's accepted same-allocation controls.

**D* was stopped after one and two nodes.** Its fresh, same-allocation B controls were **27.48 / 53.98 GiB/s**, so D* was **8.44% / 13.70% slower**. Those controls differ from the historical B sweep above. D changes independent-worker pacing and implementation details; its slowdown does not quantify MPI communication overhead or prove an implementation bug. No four-node D run is planned.

D's one-node host controller stopped on a floating-point CV-recomputation mismatch (about `8.7e-19`). The [read-only native/scheduler reconciliation](../../../../../../notes/archives/io-decoupling-followup-20261128/D-n01-verification.json) and reviewed controller fix `244a6e2` resolved acceptance without changing the scientific 5% gates. The original failed controller receipt is retained.

## Workload and comparison limits

| Cohort | Events/node normalization | Global events/repetition, 1 / 2 / 4 nodes | Primary duration | Stability policy |
|---|---:|---|---|---|
| A/C | 100,000 original events | 100k / 200k / 400k | C: about 30–43 s | A: 5%; C: 5% at 1 node, approved 15% at 2/4 nodes |
| Historical B | 800,000 logical events | 800k / 1.6M / 3.2M | About 91–94 s | 5% |
| D* and its paired B | 800,000 logical events | 800k / 1.6M / not run | B: about 91–93 s; D*: 99–108 s | 5% |

Stability limits apply to both repetition CV and absolute anchor drift. C's accepted four-node CV is 6.96% and anchor drift +1.61%. The earlier two-node C attempt failed the original 5% gate; it remains excluded. The accepted two-node group was rerun under the approved 15% gate before four nodes ran.

The cohorts use batch 200/BD and KvikIO compatibility/POSIX reads with full CPU-to-GPU H2D, not GDS. A/C used a 6 GiB input budget/BD. Historical B used 80 GB A100s; A/C used 40 GB at one node, mixed 40/80 GB at two nodes and 80 GB at four nodes. Hardware, GPU-memory configuration, payload reuse and duration differ between the historical B and A/C sweeps. CPU/GPU NUMA locality was uncontrolled. A/C verified cold client cache after warmup; storage backend caches were uncontrolled. Do not subtract unmatched B/A wall times to estimate storage cost, or infer sustained performance from C's short loops.

## Where B reads data and how replay works

Before timing, each node stages the same **4,000-event full-payload bank, about 12.51 GiB**, from the qualified Lustre source into a job-owned `/dev/shm` directory. One bank is shared by all 16 BDs on that node; it is not a per-BD copy. Each node also stages the logical SMD sequence. Payload capacity stays fixed as the logical run grows, while SMD/timestamp metadata grows. Preload is excluded from throughput.

B uses normal MPI `DataSource(exp='prjdatpsana', run=4, dir=<local bank>, gpu_det='jungfrau', ...)` and `run.events()`, with a benchmark-specific BD adapter. Smd0 reads staged SMD and the EventBuilder dispatches batches. **MPI carries SMD/descriptors; BDs read the full detector payload locally.** A virtual payload offset maps to bank entry `logical_event_index % 4000`. Every node holds the complete bank and can service any assigned event.

KvikIO reads and transfers all five datagrams for every event. After read completion, an eight-byte GPU timestamp patch precedes the normal parser. Detector values repeat every 4,000 events; logical timestamps and event identities remain unique. Read futures, input slots, retained buffers and completion fences remain active. Patch metadata is retained until CUDA completion. Bank wrap neither reopens DataSource nor inserts EndRun; each repetition is one continuous logical run with final drain.

**800k events/node is a work normalization, not a fixed host quota.** Dynamic dispatch determines each node's actual count. The normalized work equals 200 bank passes/node, but assignments need not be equal. Replay adds Python identity/offset checks, 80 metadata H2D bytes/event and the timestamp-patch kernel. It is a benchmark adapter, not a built-in DataSource replay option.

C instead loads captured same-allocation A metadata before timing, preserves each rank's event assignment, request order/sizes/offsets and callback grouping, and reads original payloads from Lustre during timing. DataSource iteration, H2D, parsing and ownership drain remain active; per-batch dispatch pacing is removed. D* applies independent pacing to the resident RAM bank with captured B assignments.

## Correctness and diagnostic evidence

All accepted groups passed their applicable case, placement, stability and scheduler checks. Acceptance sampled CPU/GPU seed values, timestamps, service/damage and the 32-panel layout. Coverage/order, full-byte accounting and safe ownership drain were checked; B's accepted cases ended with zero pending reads, active events and held buffer budgets. These are sampled numerical witnesses, not exhaustive checks of every timed pixel.

Separate B diagnostics attributed all traced payload reads to tmpfs, with zero classified Lustre or unclassified read bytes; POSIX tracing does not measure physical OST traffic or cover every possible I/O mechanism. C traced the expected full Lustre payload bytes and zero instrumented per-batch MPI calls. No pressure drains were observed. Rank-2 CUDA traces checked exact full-payload H2D sizes/counts and parser calls; B also retained timestamp-patch kernels. Profiles are excluded from primary rates. They sample one rank, and C's Nsight warnings preclude claiming exhaustive timeline coverage. Overlapping MPI/read/CUDA intervals must not be added as wall-time components.

## Interpretation and source records

B shows that MPI dispatch and local staging/parsing can scale through 64 BDs. C gives no consistent gain over paired A, making the remote read path a stronger lead than dispatch capacity alone. However, A/C themselves retain **83–87% four-node efficiency**. Their 16-BD workload differs from the four-BD application campaign, so this does not establish the cause of that campaign's lower efficiency.

See the separate [Perlmutter/SDF application-scaling comparison](../../sim10-xpp-cube/2026-11-25-scaleout-closeout/README.md) for four BDs/four GPUs per node, 100k events/node and S/E/EC/ECC. SDF's 88.62% four-node ECC efficiency belongs to that comparison, not this staging-only sweep.

| Cohort | Accepted jobs, 1 / 2 / 4 nodes | Executed harness revision |
|---|---|---|
| B | 62014312 / 62016270 / 62017087 | `d5b38f7` at 1 node; `a2829d0` at 2/4 nodes |
| A/C | 62044904 / 62051653 / 62052765 | `6f8d0d2` at 1 node; `84df77d` at 2/4 nodes |
| D* with paired B | 62168516 / 62172454 / not run | GPU executable `91601d9`; controller correction `244a6e2` |

Accepted allocations and steps finished 0:0. B and C source reports record sequential 1/2/4-node sweeps; B also explicitly records no overlapping I/O experiments. B's reference framework is PR331: `5bd5c7ba300cf0a0894b5b904d3975d5ba0b3cad`. Per-cohort harness pins and source bindings are retained above and in the archive; the shared framework reference does not substitute for those executable records. The historical payload source was `/pscratch/sd/m/monarin/psana2-gpu/sim10-stage3-input-20261124/attempt01/xtc`; source paths describe executed inputs, not defaults for future runs.

Detailed [B results](../../../../../../notes/archives/io-decoupling-followup-20261128/B-results.md), [C results](../../../../../../notes/archives/io-decoupling-followup-20261128/C-results.md), D* [one-node](../../../../../../notes/archives/io-decoupling-followup-20261128/D-n01-summary.json) / [two-node](../../../../../../notes/archives/io-decoupling-followup-20261128/D-n02-summary.json) summaries and the [source/archive guide](../../../../../../notes/archives/io-decoupling-followup-20261128/README.md) preserve acceptance, failures and provenance. Imported reports retain historical next-step statements and source-layout links; this synthesis records the final D* disposition. Large raw results and traces remain at source locations and may expire. [Summary calculations](summary.json), [validation](validation.json) and [review record](review.md) accompany this report.
