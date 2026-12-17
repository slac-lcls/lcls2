# Issue 308 performance campaign plan and Perlmutter handoff

Status: independent plan review passed at `b153b30e76485818d5d5b95c3bbe8387f330ddbf`
(round3; all findings closed). No performance job or result yet.
The user accepted the two known CPU slow-test failures on 2026-12-17 and
authorized performance work, with a Perlmutter task transfer if SDF capacity
is unavailable. This supersedes the earlier SDF-only execution preference for
this performance stage. Stock KvikIO and ordered refill remain mandatory.

## Site decision

Origin is sdfiana025. At preparation, an exclusive Ampere A100 four-hour
`sbatch --test-only` request with account `lcls:data`, normal QOS, one node,
one outer task/16 CPUs, one requested A100 and `--mem=0` estimated a start at
**2026-12-18 00:55:47 Pacific**, about 15 hours later. This was a prediction,
not an actual submitted job or reservation. Ada has idle L40S nodes but the
maintained native adapter is A100-only, and no lcls:data Ada association was
listed. No unsupported Ada run or account fallback was attempted.

Choose Perlmutter for the receiving task. Noninteractive SSH succeeded; verified
`SCRATCH=/pscratch/sd/m/monarin`, monarin-owned mode-700 agent-work root, prior
private run51 input directory and build Python exist. Existence is not current
qualification. No benchmark or full-data hash ran on a login node. SDF scratch
had only 8.8 GiB free; do not create a fresh ~561 GiB private copy there.

## Immutable identities

| Role | Full SHA |
| --- | --- |
| A: before all issue308 changes | `ad27ccad866b4f2b6c11e3b8a60522a83854d4de` |
| B: reviewed source and current full-suite tests | `8a560b9f03f2afc8b75254ce96500390b5f35a4e` |
| H: maintained common toolkit | `aa9d283d758e42bc68d65aaac22fbae77a9d3559` |

A is the feature-branch base before ownership, concurrent admission and producer
readiness changes. Compare the complete issue308 increment, not just removal of
the null-stream join. B production code is unchanged since `0df637d1c`; later
commits concern tests/docs/experimental C scripts. C is **not adopted**. Never
load its patched dependency or change KvikIO stream flags.

H comes from `results/psana2-gpu-scaling`. Use its common guide, `campaign.py`,
`prepare_runtime.py`, native adapter and qualification drivers. No issue-specific
controller or copy of the old PR331 runner. If adapter changes are needed, make
and review them in the common toolkit and record a new H before measuring.

## Campaign 1: supported raw regression screen

Use the six supported cells: CPU raw events and CPU raw steps with one/two BDs,
plus GPU raw events with one/two BDs sharing one A100. One SMD0, one EB, no
service ranks. The CPU cases are unchanged-path controls. GPU work includes
dense Jungfrau raw preparation/gather and callback accounting; no user compute
kernel, calibration, output publication or payload D2H. The retained run51
correctness/numerical tests support correctness separately.

Freeze the native contract's supported settings:

- `mfx100848724`, run51, first 10,000 of 17,872 events, streams 3/5/7/8/9;
  independent SMD-derived timestamps, native steps and exact disjoint L1 ranges.
- batch20, one GPU stream/BD, 8 GiB GPU budget/BD, bulk reads ON, target1 MiB.
- stock KvikIO26.10, workers4, task1 MiB, bounce16 MiB, compatibility ON;
  direct read/write OFF, GDS OFF, SMD batch1000, FAKESTEP OFF.
- Same Python/compiler/CUDA/CuPy/KvikIO/MPI environment for A/B; isolated normal
  Meson installs with full build/source/import manifests. Do not reuse SDF
  binaries or silently upgrade an active environment. Capture probes must pass.
- Separate 200-event warmup process before each measured process. Reuse pinned
  compilation-cache directories, but verify private input pages are zero-resident
  twice immediately before measurement. Never evict shared public inputs.
- Required A/A using the same A runtime manifest for both arms, then six complete
  balanced A/B pairs/cell. Predeclare ±5% loop-time equivalence, paired percentage
  changes with a two-sided 95% Student-t interval. Positive means B is slower;
  overlap with a boundary is inconclusive. A/A must be equivalent before A/B.
- Loop time is primary. Report setup, first completed delivery window, process
  wall time, explicit close, per-rank host CPU/RSS and work distribution separately.
  Use H's actual definitions; do not sum overlapping phase maxima.

## Campaign 2: issue308 concurrency performance coverage

The first screen is not a measurement of two-slot concurrency or budget splitting.
The concrete uncovered performance mechanism is concurrent read admission into
two free slots and overlap through producer-readiness dependencies. One slot can
exercise readiness correctness/cost but cannot demonstrate this overlap. This
extension measures that mechanism, not merely a known multi-stream bug or another
copy of correctness coverage, as required by H's component policy.
H currently enforces `n_gpu_streams=1` and budget8 GiB by exact dictionary equality
in `native_contract.load_contract`. Do not bypass this guard or merely change JSON.

After campaign1 qualification, extend/review the **common** adapter for a narrow
two-stream GPU raw events comparison: one/two BDs sharing one A100, batch20,
non-splitting budget and a separately qualified splitting budget. Keep every
other declared raw-work setting and the same A/A/A/B policy. The earlier Nsight
budget1.46 GiB produced [10,10] with a raw full-image-sum callback, a 250 ms
delay kernel, per-dgram reads (`gpu_bulk_read=False`) and calibration skipped;
it is only a starting reference, not a valid bulk-read raw-adapter budget.
Establish a budget using a
baseline-only preflight and runtime estimates, confirm actual callback sizes and
budget ownership, then freeze it identically for A/B before candidate timing.

Record a new H, plan supplement, component contract and separate profiles/cohorts
for this extension. Do not substitute the artificial 500 ms default-background
stress workload for natural regression timing. Existing A/B Nsight evidence is
mechanism evidence only. If the extension cannot be qualified, report campaign1
as one-stream coverage and keep two-stream performance explicitly outstanding.

## Qualification and acceptance

Read the frozen H guide and referenced RUNTIME/SITE/PREPARE/CLEANUP/SMOKE/
ACCOUNTING/OVERHEAD instructions. Review A/B private-API compatibility, especially
Events batch-end observation, GPU task callback signatures, reader io_stats reset
and tail accounting. Offline tests do not prove native compatibility.
H's observer contract has API base `199575205` (PR298); that label is not proof
of compatibility with A/B. Review each revision's `Events._emit_batch_end`,
`GpuTask` callback signature and reader `io_stats` reset/tail semantics, then use
the normal capture-generated manifests. If incompatible, extend/review the
common toolkit and pin new H; never force an api_base declaration or hand-edit
manifests to pass the gate.

The SDF correctness evidence uses Python3.9/KvikIO24.08.02/Open MPI, and does
not qualify the new KvikIO26.10/Cray MPI environment (historical Python3.11).
Before any A/A or A/B timing, require exact run51 timestamps/event identity,
selected bytes, callback work and placement checks on the actual Perlmutter A
and B installs, plus relevant GPU readiness/read-lifetime device checks in that
dependency stack. Retain their receipts; a successful capture probe is insufficient.

Reuse the prior private dataset only after rechecking ownership, nlink=1, metadata,
SMD hashes, reference identity, selected-range hashes and current compute access.
The prior reference is 335,571,760,000 selected bytes and event digest
`2034208363befd6a797f889cbbff997a4c28d7297cf136de15e6b775a0597f17`;
verify rather than copying these values into a receipt. Retain input access and
identity evidence for this single-site study; do not claim a new cross-site run.

Prepare site/CPU masks/GPU UUID/NIC list in the actual new allocation. Qualify
normal completion and disposable timeout/signal cleanup, native work/count/cache/
traffic controls and observer overhead on the selected runtime pair. Prior PR331
receipts are historical clues, not acceptance for current H/A/B. Known CPU-steps
crash #387 remains a diagnostic reference; a new crash fails the cohort and must
be investigated, not silently dropped. The two user-accepted CPU correctness
exceptions do not waive a performance-case failure.

Predeclare and review a hashed component contract before the first correctness
sample; H requires this artifact for every correctness/A/A/A/B sample:

| Observation | Requirement / limit |
| --- | --- |
| Events and useful/read bytes | Exact independent reference; no lost/duplicate events, no new read amplification |
| Work and dispatch sizes | Preserve declared raw work; record callbacks/execution-size distributions and EB/L1/drain accounting |
| Placement/cache/network | Exact frozen masks/UUID; two zero-residency checks; Perlmutter full-prefix accounting qualification enforces CXI HNI good-octet RX >=90% of selected bytes; per-sample HNI ratios are separately computed/reported diagnostics |
| Clean loop time | Required A/A and complete paired A/B; ±5%/95% interval per cell |
| Scheduling / lifetime costs | Separate profile-phase call counts/self times, io_stats deltas, explicit close and CPU seconds; baseline-qualify any numerical component bound before B timing |
| Missing metrics | GPU/pinned peaks, inner scan work units and kernel counts remain unavailable at H; never fill with zero or imply full component acceptance |

H does not enforce the HNI >=0.9 floor on each Perlmutter campaign sample.
Compute/report per-sample HNI RX/TX and RX/selected-byte ratios from the retained
CXI before/after snapshots in resources.json, using H's accounting conversion.
The campaign summary's Perlmutter ratio uses netdev counters, whose workload
coverage is unqualified; do not substitute it for HNI coverage. Physical ethtool
counters and the adapter's per-sample >=0.9 gate apply to SDF only. Investigate
unexpected HNI ratios and retain them; never silently drop samples. Required
full-prefix accounting failure blocks timing qualification.

If a required numerical component bound or observer overhead cannot be qualified,
retain the limitation and report a scoped timing result; no full PR performance
acceptance. Do not change bounds or required/diagnostic status after seeing B.

## Allocation and stopping policy

Perlmutter: `lcls_g`, premium QoS (standing preference), one exclusive GPU node,
four allocated GPUs, only one selected A100 used by GPU cells, explicit CPU
reservation and four physical cores bound per rank. Verify the toolkit's Cray
MPI/Slurm layout and disable-binding requirements; request sufficient physical
CPUs for its masks. Capture expects exactly one visible GPU per probe step.

Receiving agent checks `iris user "$USER" --json` before every submission and
alerts if personal or project remaining charged-hours balance is below20%.
No Iris check or GPU job was needed for this file-transfer stage.

Use separate qualification allocations as required by H's drivers: runtime
capture, site/placement (~30 minutes), cleanup (15 minutes), native smoke
(75 minutes), full-prefix accounting (up to5 hours), and applicable overhead
qualification sized from its protocol. These are starting requests from H's
documentation, not guarantees or a single two-hour qualification budget.

Default to six predeclared independent **per-cell** measurement cohorts. Each has
two correctness samples +12 A/A samples +12 A/B samples =26 samples, including
their fresh warmups, and runs in one allocation with its own site/campaign
artifacts. Across six cells this is156 samples. H's historical ~7–8 minutes per
10k sample suggests18–21 hours total measurement time, before extra headroom;
do not request one four-hour allocation for the full matrix. Start planning near
four hours per cell, but derive each actual request from current qualification
durations, provenance/warmup/cache/cleanup costs, and at least15 minutes cleanup
headroom before submission. Longer requests are required when that estimate
does not fit. Do not truncate pairs or pool allocations. Starting timeout values
are900 seconds per native step and1950 seconds per adapter; adjust prospectively
if qualification requires it, always controller >2*step_timeout+120 seconds.
Check remaining walltime before each sample.

No simultaneous campaign allocations. A new allocation/profile/H requires fresh
site/campaign artifacts; never resume a failed cohort, pool its partial pairs,
edit frozen receipts, discard slow samples, or cancel unrelated jobs. Verify all
sample-owned steps have ended and final sacct states before accepting receipts.

## Review, evidence and publication

SDF correctness: GPU2055 passed; CPU471 passed/5 preexisting skips; all9 byhand
passed; two-GPU transport100 unique events. Two known CPU slow failures accepted
by the user for proceeding. Exact reports/logs and original failures travel in
the compact correctness archive; no runtime/assertion edits during testing.
Stage1/2/3 implementation and test-compaction review receipts are in B.

Review this plan, any common-toolkit extension, and final measured results
independently. Keep raw working artifacts on shared scratch and compact durable
records. Follow H's publication policy: lcls2 owns code/issues, psana-performance
owns compact results/sample tables. No remote PR/comment/publication is authorized
by this transfer alone. Report per-cell clean verdict, component statuses,
individual samples/order, RX/TX, and all failed attempts/limitations.
