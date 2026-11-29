# C: final accepted results

The sequential 1/2/4-node campaign and final CUDA analysis are complete. All
13 case audits at each accepted scale, scheduler steps, frozen evidence checks
and exact sampled-rank CUDA transfer/parser checks pass.

| Nodes | Accepted job / source | Paired A median GiB/s | C median GiB/s | C / A | C CV | C anchor drift |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 62044904 / attempt01 | 9.9841 | 9.8013 | 0.9817 | 1.12% | +3.38% |
| 2 | 62051653 / attempt02 | 17.0360 | 17.4944 | 1.0269 | 0.25% | +0.90% |
| 4 | 62052765 / attempt02 | 34.5454 | 32.3903 | 0.9376 | 6.96% | +1.61% |

These are logical requested-payload rates, not network bandwidth. Each primary
processes 100,000 original events/node: 100k, 200k or 400k globally. Three
repetitions define each median. C reruns use the user-authorized 15% CV and
absolute-anchor gates; paired A retains 5%. Reused n01 passed the original 5%
gates. No experiment was launched during final offline analysis.

## What C isolates

C uses independent BD workers with captured same-allocation A batch metadata.
It retains assignment, per-rank timestamps, read offsets/sizes/order and callback
grouping, and removes per-batch MPI dispatch pacing. DataSource setup,
`run.events()`, native KvikIO compatibility reads, full H2D, GPU parsing and
ownership drain remain active. Metadata is loaded before timing; payload is
read during timing from the original Lustre files, not B's RAM bank.

The qualified input view is
`/pscratch/sd/m/monarin/psana2-gpu/sim10-staging-weak-perlmutter-20261125/attempt04/qualified/view`;
actual payload files are under
`/pscratch/sd/m/monarin/psana2-gpu/sim10-stage3-input-20261124/attempt01/xtc`.
Each event reads five JF datagrams totaling 3,358,200 bytes, covering 32 panels.
Placement is 16 BDs and four GPUs/node, four BDs/GPU, batch 200, 6 GiB input
budget/BD. KvikIO 26.10 runs in compatibility mode; this is CPU-to-GPU H2D,
not GDS. Acceptance/warmup perform witness computation; primaries do not launch
application compute kernels.

Fresh A controls and C share warmup, ordered-request hashing, hardware and
cache conditioning within each allocation. Client cache is verified cold after
warmup; backend cache is uncontrolled. C primaries last approximately 30–43
seconds, so no sustained >=60-second result is claimed. Accepted hardware is
A100 40GB at one node, mixed 40GB/80GB at two nodes, and 80GB at four nodes.
CPU/GPU NUMA locality is uncontrolled.

## Correctness and final CUDA evidence

Acceptance checks original source identity, CPU/GPU seed witnesses, raw
timestamp/service/damage and 32-panel layout. All cases check full payload
bytes/ranges, exact captured per-rank order/grouping, coverage, placement and
safe ownership drain. Diagnostics show zero instrumented per-batch MPI calls,
zero EB batches and no pressure drains. Traced Lustre payload bytes are exactly
335,820,000,000 / 671,640,000,000 / 1,343,280,000,000 at 1/2/4 nodes.

[Final CUDA-profile analysis](CUDA_PROFILE_ANALYSIS.md) verifies rank 2 at all
accepted scales: 22,164,120,000 / 21,492,480,000 / 21,492,480,000 full payload H2D
bytes for 6,600 / 6,400 / 6,400 events. Copy-size histograms match exactly, and
all three parser kernels run once per batch (33 / 32 / 32 calls each). No
replay timestamp or witness kernel appears in the captured window. Parser
execution totals only 3.6–3.8 ms per sampled rank; payload H2D totals about 1.1 s.
These overlapping durations are not a wall-time decomposition or whole-GPU
utilization. Nsight warns of possible incomplete CUDA/NVTX capture and a driver
version mismatch; exact expected counts match independently recorded receipts,
but exhaustive timeline coverage is not established.

[Final audit JSON](final-nsys-audit.json) records hashes, counts, timings and
warnings. All frozen manifests, 39 accepted case result/audit pairs, captured
traces, profile hashes and summaries revalidate. All 560 recorded original A/B
artifact hashes remain unchanged.

## Bottleneck conclusion and D

Removing dispatch yields no consistent improvement: C/A is 0.982, 1.027 and
0.938. Four-node C is 6.24% below paired A. B retains full MPI dispatch and full
payload processing with node-local RAM replay, reaching 26.7827 / 53.4871 /
109.1992 GiB/s. Together, the evidence favors the remote storage/client read
path over dispatch capacity or parser execution as the main explanation for
the lower A/C rates. It does not identify a specific network link, Lustre
server/target or client component, nor prove network traffic causes variability.
B/C hardware, duration, payload reuse and cache differences limit exact causal
attribution; do not subtract their wall times to estimate storage cost.

D would combine independent workers with B's RAM backend to further isolate
local dispatch/worker overhead. It has not been prepared or run. Targeted
storage/client-path measurements are the higher-priority next diagnostic based
on the current evidence.

## B replay details retained for the campaign wrap-up

[Full B DataSource and RAM replay explanation](../io_decoupling_20261125/RESULTS.md)
records the implementation and measurements. Before timing, each node stages the
same 4,000-event full-payload bank (about 12.51 GiB), shared by its 16 BDs, plus
logical SMD metadata in job-owned `/dev/shm`. Normal MPI DataSource dispatch
continues; MPI carries SMD/descriptors and BDs read payload locally. A
benchmark-specific adapter maps logical offsets modulo 4,000 to real bank
reads. KvikIO transfers every complete payload and an eight-byte GPU timestamp
patch precedes the normal parser. Detector values repeat; logical event
identities remain unique. The adapter preserves read futures, slots, retained
buffers and completion fences. Bank wrap does not reopen DataSource; each
repetition is one continuous logical run with final drain.

B's 800,000 events/node is a weak-scaling normalization, not a fixed host quota:
dynamic dispatch determines actual events per node/BD. Preload is excluded.
B's separate 100k comparison gives 25.9378 / 52.0372 / 106.6544 GiB/s; B used
80GB GPUs throughout and adds timestamp-patch/metadata overhead. This replay
adapter is a benchmark implementation, not a built-in DataSource replay option.

## Provenance and historical retry

The original two-node job 62045632 passed correctness but failed its original
5% performance gate (C CV 5.3413%, anchor +10.0189%). It remains failed under
that policy. After the user's 15% change, the full two-node group was rerun,
then four nodes ran sequentially. The original accepted one-node result was
retained with strict original gates and 77 identical worker/runtime/input files.
See [execution history](RESULTS_EXECUTION_HISTORY.md) and [progress](PROGRESS.md).

Reviewed executable SHA is `6f8d0d23722601df46d8a35276448347a2a7b82b` for n01
and `84df77d980a41bdcab753d8b9eb866cd1687b2ff` for n02/n04. The authorized
[Claude implementation/review loop](/global/u2/m/monarin/.codex/skills/implement-review-loop/SKILL.md)
passed before execution. Final analysis changes only notes and offline analysis;
reviewed experiment code and frozen scratch artifacts are unchanged.
