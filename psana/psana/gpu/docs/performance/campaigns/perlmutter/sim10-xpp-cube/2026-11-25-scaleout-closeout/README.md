# Sim10 weak scaling on Perlmutter and SDF

**SDF achieved 80–89% four-node weak-scaling efficiency, reaching 88.62% for full ECC processing; Perlmutter achieved 53–55%.** Both application campaigns used four BDs and four GPUs per node, 100k events/node, and the S/E/EC/ECC modes on 1/2/4 nodes. SDF therefore shows stronger scaling for this workload, while Perlmutter's lower efficiency remains the investigation target.

SDF measurements ran on **Ampere compute nodes, coordinated from sdfiana**, using shared WekaFS; Perlmutter used Lustre. This is a comparison of observed scaling across sites, not an isolation of filesystem performance. Hardware, runtime/compiler and shared-storage conditions also differ.

This report combines the original Perlmutter campaign, closed November 25, 2026, with the completed SDF scaling results reconciled November 28. The original Perlmutter performance objective was not met; that historical outcome does not describe the SDF results. The comparison comes first, followed by Perlmutter's single-node qualification history. No new measurements were run for this report update.

## Stage 3: 100k events/node, four BDs and four GPUs/node

Both sites used PR331 (`5bd5c7ba300cf0a0894b5b904d3975d5ba0b3cad`), prjdatpsana run 4, the five qualified JF streams s005–s009, batch 200/BD and three primary repeats. There was one global Smd0 and one EB, giving 6/10/18 MPI ranks and 100k/200k/400k total events. Each node had **one BD per GPU, four BDs total**. Actual host event counts follow dynamic dispatch; 100k/node is the work normalization.

S reads/stages the seeds; E adds expansion to 32 uint16 panels; EC adds offset-enabled FP32 calibration; ECC adds persistent distributed FP32 cube accumulation. Cube export and global reduction were excluded. These application modes are separate from the later staging-only A/B/C/D* diagnostics.

### SDF comparison: same Stage 3 workload

Each site's weak-scaling efficiency uses its own one-node median: `100 * R(N)/(N * R(1))`. One-node efficiency is 100% by definition. Total work increases with node count, so this is not fixed-work speedup.

| Mode | Perlmutter, 2 nodes | SDF, 2 nodes | Perlmutter, 4 nodes | SDF, 4 nodes |
|---|---:|---:|---:|---:|
| S | 69.23% | 87.93% | 53.19% | 81.85% |
| E | 68.56% | 87.21% | 53.19% | 80.34% |
| EC | 71.07% | 87.89% | 54.97% | 85.13% |
| ECC | 71.29% | 93.73% | 54.96% | 88.62% |

### Aggregate throughput

All rates are aggregate events/s, medians of three primary loops. Acceptance and anchor runs are excluded from the medians.

**Perlmutter:**

| Stage | 1 node | 2 nodes | 4 nodes | 2-node efficiency | 4-node efficiency |
|---|---:|---:|---:|---:|---:|
| S | 1685.8 | 2334.3 | 3586.6 | 69.2% | 53.2% |
| E | 1691.8 | 2319.8 | 3599.3 | 68.6% | 53.2% |
| EC | 1610.2 | 2288.7 | 3540.4 | 71.1% | 55.0% |
| ECC | 1566.4 | 2233.4 | 3443.6 | 71.3% | 55.0% |

**SDF (Ampere, coordinated from sdfiana):**

| Mode | 1 node | 2 nodes | 4 nodes |
|---|---:|---:|---:|
| S | 1978.82 | 3480.03 | 6478.51 |
| E | 1978.49 | 3450.90 | 6358.34 |
| EC | 1882.07 | 3308.24 | 6408.95 |
| ECC | 1774.92 | 3327.26 | 6291.64 |

SDF ECC throughput increased from 1,774.92 to 6,291.64 events/s: 3.54× on four nodes. Perlmutter ECC increased from 1,566.4 to 3,443.6 events/s: 2.20×. The efficiency difference is consistent across all four modes.

### Measurement conditions and validation

Both sites used KvikIO compatibility/POSIX fallback, not GDS: four reader workers/BD, 1 MiB tasks, 16 MiB bounce buffers, one CUDA stream/BD, a 512 KiB bulk target, 6 GiB device budget and 64 MiB pinned D2H budget. Each event accounts for 3,358,200 input bytes; expanded images and physical NIC/storage traffic are separate quantities.

Processing timers included event delivery, drain, final synchronization and in-loop checks. Setup/JIT/constants, cache conditioning, post-loop numerical checks, export/global reduction and teardown were separate. Client-cache gates passed at both sites; backend cache state and other users' storage contention were uncontrolled. CPU-reference numerical acceptance sampled pixels/events/panels/bins rather than exhaustively checking every timed pixel.

| Check | Perlmutter Stage 3 | SDF |
|---|---|---|
| Cases | 48 audited cases | 48 audited cases |
| Maximum timing CV | Below 0.7% | 2.66% |
| Maximum absolute S-anchor drift | 1.51% | 3.01% |
| Primary loops, 1 / 2 / 4 nodes | 59–64 / 85–90 / 111–116 s | 49.26–56.72 / 56.59–61.01 / 60.11–64.82 s |
| Payload storage | Lustre, stripe count 2 / 1 MiB | Qualified private shared-WekaFS copy |
| Measurement jobs, 1 / 2 / 4 nodes | 61945080 / 61946856 / 61949106 | 47288926 / 47313914 / 47358696 |

All listed allocations and steps completed 0:0. Both sites verified four active BDs and four distinct GPUs/node, seven disjoint physical cores/BD and separate three-core helper sets. Perlmutter's actual node event counts ranged 97.8k–102.2k at two nodes and 94.4k–103.2k at four nodes; no accidental concentration of BDs on one node was found. SDF passed all 112 per-node client-cache gates. Some loops at both sites were shorter than 60 seconds; these whole-loop results do not establish a steady-state plateau.

Runtime/compiler and hardware differences limit causal attribution. SDF used Python 3.11.14, CuPy 14.0.1, KvikIO 26.10.00, CUDA 12.9 and OpenMPI 5.0.8; Perlmutter's launch environment used Cray MPICH/libfabric, CUDA 12.9 and GCC 13.2, compared with SDF's GCC 14.3. SDF NIC snapshots do not establish complete storage-path traffic coverage or saturation. Higher observed SDF scaling does not by itself establish a Lustre defect or an isolated storage-server ceiling.

SDF sources: [report snapshot](../../../../../../notes/archives/io-decoupling-followup-20261128/SDF-results.md), [48 sample rows](../../../../../../notes/archives/io-decoupling-followup-20261128/SDF-runs.csv), [summary](../../../../../../notes/archives/io-decoupling-followup-20261128/SDF-summary.json), [comparison calculations](../../../../../../notes/archives/io-decoupling-followup-20261128/stage3-comparison-validation.json) and [provenance/validation guide](../../../../../../notes/archives/io-decoupling-followup-20261128/README.md). The report snapshot is a verbatim import; its internal links refer to its original source layout.

## Perlmutter qualification history

Stages 1 and 2 below were single-node Perlmutter qualification studies, including both 1 BD/1 GPU and 4 BDs/4 GPUs. SDF's completed sweep repeated the Stage 3 workload, not these historical qualification cases. In total, all **159 Perlmutter executions** passed their audits: 39 in Stage 1, 72 in Stage 2 and 48 in Stage 3. All 12 Perlmutter measurement allocations and their steps completed 0:0. SDF's 48 cases are counted separately.

### Stage 1: reproduce the historical single-node campaign

Historical framework `67c327a148a08b2aaf972e67e1e02e367c2b298f`; one BD per GPU. Batches 50 (1 BD) and 200 (4 BDs).

| Stage | Replay 1 BD/1 GPU | Replay 4 BD/4 GPU | Change from history, 1 / 4 BD |
|---|---:|---:|---:|
| S | 669.1 | 1666.1 | +1.74% / +0.57% |
| E | 659.8 | 1664.4 | +0.72% / +0.95% |
| EC | 594.1 | 1601.3 | +1.34% / +0.85% |
| ECC | 536.9 | 1529.2 | +1.59% / +0.05% |

For bandwidth context, the rounded EC rates of 600 Hz and 1.6 kHz correspond to the following sim10 input rates. These are illustrative conversions of rounded rates, not additional measurements. Using 3,358,200 input bytes/event, bandwidth is `events/s * 3,358,200`, divided by `10**9` for GB/s or `2**30` for GiB/s.

| Rounded event rate | Single-node configuration | Sim10 input GB/s | Sim10 input GiB/s |
|---|---|---:|---:|
| 600 Hz | 1 BD / 1 GPU | 2.01 | 1.88 |
| 1.6 kHz | 4 BDs / 4 GPUs | 5.37 | 5.00 |

The 5.00 GiB/s is the whole-node aggregate across four BDs/GPUs. These are effective input bandwidths over the application processing interval; expanded GPU image bytes and NIC traffic are separate metrics.

All eight medians were inside the agreed ±10% reproduction screen. Maximum rate CV was 2.65%, maximum S-anchor drift 2.67%. Profiles were paired within each allocation; repetitions used different nodes. This is a descriptive reproduction screen, not statistical equivalence. Stage 1 did not perform the later sampled CPU-reference numerical check.

### Stage 2: qualify pre-sync versus PR331 separately

Pre-sync P: `546764e0338225d026faa29627297a4a390d3396`; candidate C: `5bd5c7ba300cf0a0894b5b904d3975d5ba0b3cad`.

| Stage | P → C, 1 BD/1 GPU | P → C, 4 BD/4 GPU | Paired time change, 1 / 4 BD |
|---|---:|---:|---:|
| S | 671.4 → 666.7 | 1661.6 → 1646.6 | +0.53% / +0.92% |
| E | 659.1 → 663.1 | 1649.0 → 1645.5 | −0.27% / +0.21% |
| EC | 591.0 → 591.4 | 1587.5 → 1606.1 | −0.07% / +0.72% |
| ECC | 544.6 → 545.0 | 1525.2 → 1527.5 | +0.28% / +0.02% |

Positive paired time change means slower: `100*(median(C_seconds/P_seconds)-1)` for same-node pairs. It need not equal a ratio of separately calculated median rates. All changes were below 1% in magnitude; no regression signal under the 10% screen. Maximum time CV 3.77%, S drift 1.36%. Three repetitions, with reversed P/C order only in repeat 2, do not establish equivalence. The historical-build bridge and formal A/A study were deferred. Sampled numerical acceptance and native device checks passed; transitive native library mappings were not exhaustively audited.

### Original Perlmutter allocations

| Group | Job(s) | Elapsed |
|---|---|---|
| Stage 1 repeats | 61901036, 61902144, 61903166 | 31m37s, 30m37s, 35m18s |
| Stage 2 paired allocations | 61907442, 61907941, 61908317, 61908615, 61909393, 61910183 | 38m44s, 22m57s, 23m12s, 40m56s, 43m16s, 27m51s |
| Stage 3, 1 / 2 / 4 nodes | 61945080 / 61946856 / 61949106 | 53m03s / 54m10s / 55m17s |

Stages 1/2 used historical `mfx101555026` run 10 and its count-02 scratch view. Perlmutter Stage 3 used the qualified 400k-event `prjdatpsana` run 4 from a private copy of `/global/cfs/cdirs/lcls/projecta/lcls/psdm/prj/prjdatpsana/xtc/`. Only JF streams were qualified; the other streams' missing data were excluded. All five JF streams were nonempty/undamaged with matching SMD offsets/timestamps and published hashes. Input repeats synthetic seed physics. The Stage 1/2 rates are not the baseline for the Stage 3 scaling comparison.

Earlier setup failures remain part of the record: Stage 1 host preflight timed out then passed an instrumented retry; unchanged per-group preflights subsequently passed. Input job 61939667 copied and hash-verified data, then qualification rejected a non-JF missing-data stream. JF-only qualification job 61943215 passed. Measurement launch 61944386 failed before any timing because of conflicting Slurm placement options; corrected launch-only job 61944668 passed 1/2/4-node placement. None of these attempts contributes performance samples. See [setup evidence](../../../../../../notes/archives/sim10-scaleout-20261125/setup-outcomes.json).

## Evidence and review

- Perlmutter: [159 case rows](runs.csv), [summaries](summary.json), [compact correctness/placement evidence](../../../../../../notes/archives/sim10-scaleout-20261125/cases.jsonl) and [scheduler accounting](../../../../../../notes/archives/sim10-scaleout-20261125/scheduler.txt).
- SDF and later staging diagnostics: [compact source archive](../../../../../../notes/archives/io-decoupling-followup-20261128/README.md). SDF raw data and large event lists remain at their original site; the transferred packet is a reference snapshot.
- Perlmutter [archive guide](../../../../../../notes/archives/sim10-scaleout-20261125/README.md) and [frozen scripts/tests](../../../../../../scripts/campaigns/perlmutter-sim10-scaleout-20261125/README.md) preserve the executed bundles. Archived launchers need explicit adaptation; large scratch artifacts may expire.
- [Review record](review.md) distinguishes the original closeout from the subsequent cross-site comparison and report updates. Historical snapshot statuses are retained as evidence.

## Interpretation and next steps

The main result is stronger application weak scaling on SDF and lower efficiency on Perlmutter for the same Stage 3 workload definition. Investigate Perlmutter read throughput, concurrency and residual scaling before extending its application campaign.

The separate Perlmutter staging-only diagnostic B retains full MPI dispatch, payload reads/H2D, parsing, event identities and buffer lifetimes, but replaces timed Lustre reads with a bounded node-local RAM bank. It reaches **26.78 / 53.49 / 109.20 GiB/s** on 1/2/4 nodes—approximately linear scaling. Independent Lustre readers in C do not consistently improve on matched A controls. This makes the remote read path a useful investigation lead.

Those diagnostics use **16 BDs/node**, compared with four in this application comparison. Their Lustre-backed A/C runs already retain **83–87% four-node efficiency** and exceed the original application's aggregate input throughput. Consequently, they do not establish that a Lustre throughput ceiling caused Perlmutter's 53–55% application efficiency. Use matched reader/layout/client measurements to distinguish throughput, concurrency and access-pattern effects. See the [dedicated staging-only A/B/C/D* report](../../sim10-staging/2026-11-28-io-decoupling/README.md), [earlier combined follow-up](IO_DECOUPLING_FOLLOWUP.md) and [bounded investigation plan](NEXT_STEPS.md). D* remains closed after one/two nodes; it is not a direct MPI-overhead measurement.
