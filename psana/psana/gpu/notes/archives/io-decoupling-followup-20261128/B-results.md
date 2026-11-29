# B: full MPI pipeline with bounded node-local RAM replay

Completed sequentially on 1, 2 and 4 nodes. **Run C next:** independent Lustre readers with matched requests and worker placement. B retains real dispatch, full payload reads/H2D, parsing and ownership, yet achieves approximately linear scaling through 64 BDs. The evidence implicates the remote read path in A's lower throughput; it does not identify a network link, OST, server, or client as the specific limiter.

The final accepted jobs are 62014312 (one node, reused), 62016270 (two nodes), and 62017087 (four nodes). Each allocation and every step finished COMPLETED 0:0; no I/O experiments overlapped. Failed attempts remain distinct. The original A artifacts, source input and PR331 installation were not modified.

## Rates and stability

[Scaling plot (PNG)](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/B_scaling.png) · [PDF](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/B_scaling.pdf) · [Final verification](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/final-verification.json)

Logical-input GiB/s, **not physical storage bandwidth**. Three uninstrumented repetitions, 800,000 events/node, one continuous logical run per repetition. Warmup/preload/JIT and result audits are excluded; every primary exceeds 60 seconds. Primaries launch no application compute kernel, but retain parsing and the disclosed replay timestamp patch.

| Nodes | Job | Global events/repetition | Median GiB/s | Weak-scaling efficiency | Repetition CV | Anchor drift vs r1 | Primary seconds |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 62014312 | 800,000 | 26.782658 | 100.00% | 0.028% | -0.372% | 93.443, 93.391, 93.421 |
| 2 | 62016270 | 1,600,000 | 53.487097 | 99.85% | 0.197% | -0.159% | 93.315, 93.557, 93.676 |
| 4 | 62017087 | 3,200,000 | 109.199242 | 101.93% | 0.119% | -0.211% | 91.706, 91.496, 91.651 |

Efficiency is median(nodes)/(nodes × one-node median). Values near or slightly above 100% reflect these allocations and run variability, not a claim of superlinear capacity. Every group passes CV≤5% and absolute anchor drift≤5%.

The separate comparison uses A's 100,000 events/node:

| Nodes | A median GiB/s | B comparison GiB/s | B/A |
|---:|---:|---:|---:|
| 1 | 9.867759 | 25.937829 | 2.63× |
| 2 | 17.828147 | 52.037202 | 2.92× |
| 4 | 32.047645* | 106.654436 | 3.33× |

*A four-node median is provisional: CV 10.25%, anchor drift +24.12%, failed group. A's two-/four-node allocations mixed 40 GB/80 GB A100s; B used 80 GB A100s throughout. Host-memory capacity also differs (about 256/512 GB), and CPU/GPU NUMA affinity and RAM-bank first-touch placement were not changed or controlled. These are limitations on exact cross-campaign attribution. The one-node GPU model matches, and B's own scaling evidence does not depend on the unstable A4 result. Do not subtract walltimes to estimate an exact I/O cost.

## Correctness and replay design

### How replay connects to DataSource

B uses the normal MPI `DataSource(exp='prjdatpsana', run=4, dir=<node-local bank>, gpu_det='jungfrau', ...)` and `run.events()`, with a benchmark-specific adapter in each BD process. This is not a built-in DataSource replay option. Before timing, each node stages its own shared payload bank and the full logical SMD sequence under a job-owned `/dev/shm/psana-io-b-...` directory. The source is the existing Lustre input at `/pscratch/sd/m/monarin/psana2-gpu/sim10-stage3-input-20261124/attempt01/xtc`; preload is excluded from throughput. SMD and Configure reads during the measurement also use the staged local files.

Smd0 reads the staged SMD and the EventBuilder dispatches normal batches. MPI carries SMD/descriptors, while BDs read the detector payloads locally. Each logical SMD event has a unique ordered timestamp and a virtual payload offset. The adapter checks the descriptor identity and full datagram size, then maps the virtual offset to `first_payload_offset + (logical_event_index % 4000) * datagram_size` in the corresponding stream file. Every node has the same complete bank, so any BD can service any assigned logical event.

The original KvikIO compatibility reader performs each full tmpfs read and CPU-to-GPU transfer. Once the read completes, the adapter patches the eight-byte timestamp in the GPU datagram header on the parser stream, then invokes the normal GPU parser. Detector values repeat every 4,000 logical events; logical event identities do not repeat. Read futures, input slots, retain/release ownership and completion fences remain active, with extra patch metadata retained until its CUDA completion. Bank wrap does not reopen DataSource or introduce an EndRun: each timed repetition consumes one continuous logical run and drains at its end.

The primary workload is **800,000 logical events per node as a weak-scaling normalization**, giving global counts of 800,000 / 1,600,000 / 3,200,000. Dynamic dispatch determines the actual count read by each node and BD; there is no fixed 800,000-event quota per host. The normalized work equals 200 bank passes per node, but individual hosts need not read each bank entry exactly 200 times. Each event still requests all five datagrams (3,358,200 payload bytes). The reported rate therefore counts repeated full payload processing, not unique source data or physical Lustre bandwidth.

Implementation references: `implementation/psana/psana/gpu/scripts/campaigns/io-decoupling-20261125/run_b.py` constructs DataSource and installs the adapter around iteration; `replay.py` stages SMD, maps offsets, patches timestamps and preserves ownership. Include this distinction between repeated detector values and unique logical identities in the final campaign wrap-up, together with preload exclusion and the replay overhead below.

### Validation

One 4,000-event payload bank per node, shared by 16 BDs, with arbitrary dynamic assignments allowed. The bank retains the full five JF datagrams/event (3,358,200 bytes), 32 panels, original Configure and SlowUpdate cadence. Logical offsets/timestamps remain unique across bank reuse and the extended source timeline. Logical offsets map onto real tmpfs KvikIO compatibility reads; a small kernel patches the raw header timestamp before the normal GPU parser. No payload transfer or parsing is bypassed. B adds Python offset/identity validation, 80 metadata H2D bytes/event and the timestamp-patch kernel, so it is not an overhead-free storage substitution.

The original PendingBatch/future/slot-generation/retain mechanisms remain authoritative. Additional patch metadata lives until its CUDA completion event, with explicit raw holds through parser handoff and synchronization on failure. After each case, pending reads, active events and held buffer-budget counts are zero. Callback coverage/order matches delivered identities; complete global coverage has no duplicates or losses. Logical-range hashes and per-worker full-byte accounting pass. Source labels distinguish template payloads from original unique payload content.

| Nodes | Acceptance events | CPU/GPU seed witness values | Full payload bytes | Active BDs |
|---:|---:|---:|---:|---:|
| 1 | 6,403 | 614,688 | 21,502,554,600 | 16 |
| 2 | 12,806 | 1,229,376 | 43,005,109,200 | 32 |
| 4 | 25,612 | 2,458,752 | 86,010,218,400 | 64 |

Each witness samples 3 values/panel and checks locator size/shape, raw timestamp, L1Accept service and damage. All cases validate 32-panel layout, batch 200 with exact tails, UUID/CPU placement, four BDs/GPU, four GPUs/node, completed read bytes and safe drain. The primary workload includes repeated 400k-event source timelines with distinct logical identities and one terminal drain.

Native acceptance and every case's warmup perform witness computation. Four-node witness loops are much slower than the no-compute benchmark; their costs are recorded separately in the raw reports. They are not used as pipeline-throughput measurements.

## Storage, MPI, staging and memory evidence

Separate diagnostic runs, 100k events/node; instrumentation is excluded from primary rates. The POSIX tracer covers positive completed read/pread/pread64/readv bytes classified with fstatfs. All payload bytes are accounted on tmpfs; all classified Lustre read bytes are zero; unclassified bytes are zero. Kernel llite counters were unavailable. This is process POSIX-read evidence, not physical OST-wire-byte measurement; mmap faults and direct syscalls are outside its scope.

| Nodes | Diagnostic seconds | Traced Lustre bytes | BD tmpfs bytes | EB build seconds | EB send-call CPU seconds | BD Probe median/max seconds | Mean request issue→completion ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.089 | 0 | 335,820,218,368 | 1.052 | 0.005913 | 0.171 / 0.299 | 111.106 |
| 2 | 12.082 | 0 | 671,640,459,616 | 2.253 | 0.024475 | 0.165 / 0.370 | 113.587 |
| 4 | 11.604 | 0 | 1,343,281,032,880 | 4.239 | 0.030973 | 0.227 / 0.453 | 108.362 |

Read latency includes queued requests and completion observation; it is not an isolated disk latency. EB timing covers the real batches_with_gpu iterator. Send timing measures MPI call CPU duration, not asynchronous network completion. Probe times measure blocking work waits. These intervals overlap and must not be added as walltime components.

MPI sends are recorded separately from filesystem reads; MPI transports SMD/descriptors, not full JF payloads:

| Nodes | Smd0 sends / bytes | EB sends / bytes | BD sends / bytes |
|---:|---:|---:|---:|
| 1 | 102 / 38,103,464 | 634 / 36,846,608 | 532 / 25,536 |
| 2 | 202 / 76,206,664 | 1,266 / 77,671,360 | 1,064 / 51,072 |
| 4 | 402 / 152,413,064 | 2,526 / 171,246,344 | 2,124 / 101,952 |

The minimum/median/maximum assignment, per-node totals, per-worker RSS/HWM, delivery ticks, reader counters, peak outstanding requests/bytes and buffer-pressure counts are preserved in [the condensed analysis](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/attempt04-analysis.json) and raw case reports. There is no observed capacity backpressure:

| Nodes | Minimum observed host available GiB | Maximum BD HWM GiB | Minimum GPU free-after GiB | Pressure drains across all cases |
|---:|---:|---:|---:|---:|
| 1 | 452.52 | 1.055 | 74.75 | 0 |
| 2 | 448.71 | 1.306 | 74.75 | 0 |
| 4 | 190.39 | 1.331 | 74.75 | 0 |

No swap was configured. Bank creation occurs before timing. Payload-bank size stays fixed while SMD/timestamp metadata grows with the logical workload. Source bytes read at preload are 13,586,914,368 per node.

| Nodes | Host | Preload seconds | Shared payload-bank bytes | Shared SMD bytes | Host available-after GiB |
|---:|---|---:|---:|---:|---:|
| 1 | nid200492 | 67.652 | 13,433,650,224 | 381,868,944 | 460.34 |
| 2 | nid200285 | 95.146 | 13,433,650,224 | 762,876,944 | 457.41 |
| 2 | nid200308 | 95.012 | 13,433,650,224 | 762,876,944 | 457.43 |
| 4 | nid008356 | 149.387 | 13,433,650,224 | 1,524,892,944 | 202.15 |
| 4 | nid008357 | 150.264 | 13,433,650,224 | 1,524,892,944 | 202.22 |
| 4 | nid200285 | 150.444 | 13,433,650,224 | 1,524,892,944 | 456.12 |
| 4 | nid200308 | 148.017 | 13,433,650,224 | 1,524,892,944 | 456.90 |

## CUDA trace checks

A separate rank 2 Nsight capture on each allocation verifies full H2D payload sizes/counts and parser/stamp kernels. Payload copy sizes 524724/629664/734604 have exactly the expected 1/1/3 ratio per event. Metadata copies are separately accounted; replay adds 80 H2D bytes/event and one timestamp-patch kernel per parser submission.

| Nodes | Profiled-rank events | Exact measured payload H2D bytes | Kernel counts |
|---:|---:|---:|---|
| 1 | 600 | 2,014,920,000 | init_locators: 3, locate_fields: 3, replay_stamp: 3, walk_xtc: 3 |
| 2 | 5,800 | 19,477,560,000 | init_locators: 29, locate_fields: 29, replay_stamp: 29, walk_xtc: 29 |
| 4 | 5,400 | 18,134,280,000 | init_locators: 27, locate_fields: 27, replay_stamp: 27, walk_xtc: 27 |

All measured payload bytes match that rank's request accounting. Traces sample rank 2 only, not hardware copy counters for every rank. The reused one-node profile used 16,003 global events and the earlier startup order; new 2/4-node profiles use 100k events/node and a post-profiler-start barrier. They are used for within-run byte/kernel correctness, **not cross-scale profile-rate comparisons**. Profiling is excluded from primary medians. See [CUDA audit](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/nsys-analysis.json) and SQLite/CSV exports under `nsys/`.

## Bottleneck decision

B's near-linear full-pipeline scaling, low BD work-wait times, stable request completion latency, and zero pressure drains do not support MPI dispatch or memory capacity as the current 1–4-node scaling limiter. Removing timed remote reads produces a large improvement while preserving the full local staging/parsing path. This makes **C the next discriminating experiment**: replay A's per-rank requests independently against Lustre, retaining 16 workers/node, actual read sizes/offsets/order, KvikIO settings, H2D/parsing and ownership. Control GPU model/host hardware and record assignment/pacing differences; a balanced-reader ceiling must be labeled separately from exact A-trace replay.

If C remains slow or scales poorly, storage/client-path limits become the leading explanation. If C scales well while A does not, investigate dispatch-induced read patterns or a pipeline interaction. D is lower priority now; use it later if local staging or replay overhead needs its own ceiling. No C/D job was launched as part of this B task.

## Review, provenance and execution history

Final code reviewed by Claude: `a2829d0fb763492dafb9073e51c043874eca6660` (round06 PASS, no blocking findings). One-node executable: `d5b38f71d51ff5bd06a07655b5506958bad67d95` (round04 PASS); exact primary worker equivalence is recorded. Framework stays PR331 `5bd5c7ba300cf0a0894b5b904d3975d5ba0b3cad`; reference harness `2d15534df31218733748e6a2a8b571a5b4285a69`.

22 CPU contract tests pass; 50 unchanged reference tests passed earlier. Native CPU SMD rewrite/staging and POSIX-tracer probes passed. Six review rounds were used under the user's extension. B-15/B-16 additional coordinator verification checked all new manifests and 45 reference/runtime files per bundle, with hashes in [equivalence evidence](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/attempt04-equivalence.json). B-12 workload hashing/summary binding is implemented in the final controller. B-13 old-controller journal enrichment and B-14 broader mocked coverage remain optional/deferred; B-17 profile differences are disclosed above.

- Attempt 01 job 62009647: preload collective-import deadlock; failed and cleaned. Fixed by collective psana import before node-leader branching.
- Attempt 02 job 62009980: preload passed; GPU acceptance hit unavailable Event.query API; failed and cleaned. Fixed to CuPy Event.done with lifetime tests.
- Attempt 03/n01 job 62014312: all cases/cleanup/scheduler passed. Original sequence then stopped at the queue-empty gate after terminal accounting, consistent with delayed queue visibility; preserved. Reviewed continuation waited only for already-terminal known jobs.
- Attempt 03/n02 job 62015052: correctness/diagnostic/primaries/anchor passed, but rank 2 got no events during the short profile; the audit failed and the allocation remained FAILED. No four-node run followed. Fixed profile-only startup synchronization and increased its separate sample.
- Attempt 04 reuses the fully successful one-node evidence, reruns the failed two-node group on fresh paired nodes, then runs four nodes only after full success. No original or failed evidence was overwritten.

Final controller/evidence: [/pscratch/sd/m/monarin/psana2-gpu/io-decoupling-perlmutter-20261125/attempt04/sequence.json](/pscratch/sd/m/monarin/psana2-gpu/io-decoupling-perlmutter-20261125/attempt04/sequence.json). Reused one-node source: [/pscratch/sd/m/monarin/psana2-gpu/io-decoupling-perlmutter-20261125/attempt03/n01](/pscratch/sd/m/monarin/psana2-gpu/io-decoupling-perlmutter-20261125/attempt03/n01). Worktree: [/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/implementation](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/implementation). [Review06](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/round-06/claude/review.json), [review response](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/round-06/response.md), [status](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/status.json), [original baseline snapshot](/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/io_decoupling_20261125/baseline-snapshot.json).
