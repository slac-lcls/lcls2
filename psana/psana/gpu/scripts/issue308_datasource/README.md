# Issue 308: real MFX DataSource A/B

The common `probe.py` runs after separately sourcing the existing
pair-02 A/B installations. A is 0db67084677502afd81e6e2b0eb8809106d8a8cf;
B is 0df637d1cfd24fdd40307394b27ca716c6bf548c. The only production difference
under test remains removal of the submission's default-stream synchronization.

The input is actual Jungfrau data from `mfx100848724`, run 51. No synthetic XTC
fixture is imported. One serial process uses the real DataSource, EventBuilder,
KvikIO read, parser, dense gather, callback, automatic PublicationD2H and ordered
user event delivery. This selects the per-datagram reader (`gpu_bulk_read=False`);
MPI and grouped bulk reads are outside this particular comparison.

| Setting | Value |
| --- | --- |
| Experiment / run | mfx100848724 / 51 |
| Detector / task input | jungfrau / jungfrau.raw |
| max_events | 120 |
| batch_size | 20 |
| n_gpu_streams | 2 |
| GPU budget | 1.46 GiB; frozen in config.json; require measured [10,10] admission |
| gpu_d2h_pinned_bytes | 67,108,864 (64 MiB) |
| gpu_bulk_read | False |
| Calibration | skipped; raw detector data only |
| Task output | uint64 full-image sum per event |
| Warmup labels | first 4 submissions (40 events) |
| Profile | full loop, including startup/warmup and final draining |
| Delay workload | 250 ms target per subbatch, one block per event |
| Default-stream stress | 500 ms target immediately before ready slot-1 submit |

The delay kernels make scheduling visible; this is a concurrency experiment,
not a production throughput measurement. All input pixels are real. The callback
sums all 32x512x1024 uint16 pixels per event. A separate ordinary CPU DataSource
pass produces the expected timestamps and sums, also warming the file cache.
Both GPU arms must match the entire ordered reference. This is exact sum
validation, not a pixel-by-pixel comparison of full output images.

## Budget calculation and acceptance

Each event has 32 MiB of pixels. The GPU needs approximately another 32 MiB for
the read buffer before gathering the contiguous input, plus parser metadata,
gather tables, task identity and allocator rounding. With two slots and 10%
headroom, the initial estimate is:

```
limit * 0.9 - setup_fixed >= 2 * 10 * (64 MiB + per_event_metadata)
```

1.46 GiB leaves approximately 672.8 MiB per execution before fixed storage.
The60-event preflight63261737 verified [10,10] in both arms. Measured event cost
was67,200,256bytes; fixed setup57,344bytes; per-slot allowance705,419,706bytes.
This lies in [672,002,560,739,202,816), the10-event-inclusive/11-event-exclusive
window. Full120-event jobs recheck these conditions.

The driver records actual descriptor read sizes, prepared and parser estimates,
admission capacity, slot target, committed/held charges and every split. It
rejects anything other than [10,10] for each 20-event batch, unexpected output
counts, memory-pressure trimming, or publication fallback to blocking copies.
Do not treat the analytical estimate alone as a verified budget.

A 10-event uint64 publication is only 80 bytes; pinned destinations are rounded
to OS pages. The 64 MiB cap leaves ample room for both in-flight groups and
cached blocks. Peak actual pinned capacity and fallback count are recorded.
Application output is consumed through `evt.gpu.get('raw_sum').on_cpu`; no
additional diagnostic raw-image D2H is inserted into the GPU loop.

## Launch on Perlmutter

These paths are Perlmutter paths. Both native/Python builds already exist.
The source-tree harness changes do not need a rebuild.

```bash
export ISSUE308_REPO=/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/implementation
export ISSUE308_BUILDS=/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-builds/pair-02
export ISSUE308_OUTPUT=/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-datasource/profile-user-01
iris user "$USER" --json
sbatch --output="${ISSUE308_OUTPUT}.slurm-%j.out" \
  "$ISSUE308_REPO/psana/psana/gpu/scripts/issue308_datasource/run.sbatch"
```

Choose a fresh output path for every run. The wrapper requests one GPU, eight
CPUs, five minutes, lcls_g premium. It stages Nsight IPC and report conversion
under private node-local /tmp, copies results into ISSUE308_OUTPUT on ordinary
exit and preserves the runner's failure status. Watch the sibling Slurm log;
per-arm reports/logs appear in the persistent directory when the job exits.
Forced termination may bypass copying. Existing output destinations are rejected.

Append `--no-profile --events 60` for a short budget/correctness preflight.
Append `--order BA` for reversed order. A second A/B job with `--background-ms 0` is required to inspect the read path
without default-stream stress. Use a separate fresh output directory for it. The runner
always sources each installation in a separate clean shell and verifies normal
Python imports and native mappings against its sealed manifest.

## Read the complete trace

Expand these NVTX ranges alongside CUDA APIs and GPU stream/kernel rows:

- `ds/plan`, `ds/issue/batchN/slotS/n10`, `ds/wait/batchN/slotS/n10`.
- `warmup/submitN/...` then `measure/submitN/batchN/slotS/n10`.
- Within each submit: `pool/submit`, `user/process/n10`, `d2h/enqueue`.
- `inject/default_background/before_submitN`, `pool/retire_begin`,
  `pool/retire_finish`, `d2h/host_get`, `cpu/consume`.
- `datasource/full_event_loop` and `harness/final_background_drain`.

The preflight found that injecting background work after slot0 contaminated
later KvikIO CPU-fallback read waits. The revised stress injection happens only
after slot1 read completion, immediately before its submit. The500ms background
then isolates the submit barrier; the250ms per-subbatch delay exceeds the
preflight's unperturbed34-57ms read waits to make sustained overlap observable.
These durations are controlled test work, not measured application compute.

There is no harness flush between pairs or batches. The normal pipeline decides
when to wait for reads or retire occupied slots; final input exhaustion drains
it normally. Review every steady submission and refill, not just the first two.

1. Confirm all [10,10] splits, two distinct stream handles, exact CPU results,
   zero blocking publication fallbacks and zero admission-pressure exceptions
   or trim retries. Require no new pinned blocks after warmup, demonstrated
   block reuse, and no read-buffer growth beyond each slot's first allocation.
2. In A, locate default-stream synchronization within `pool/submit`, especially
   slot1 while background work remains pending. B should lack that explicit
   host join. Background pending flags alone are diagnostics, not overlap proof.
3. Match CUDA launch correlation IDs to `hold_sum` kernels on the two slot
   streams. Claim overlap only when actual kernel intervals intersect. Inspect
   all steady pairs (4,5),(6,7),(8,9),(10,11) and refill cycles. Target4/4
   within-batch overlaps in each B run. Missing the target is inconclusive for
   sustained concurrency, even if correctness and barrier removal pass.
4. Classify long calls under read issue/wait, parser/gather, allocation, D2H,
   consumer materialization and retirement. CUDA APIs named Async can still
   block the host. Record any such call rather than claiming the whole pipeline
   is wait-free. Warmup/JIT/allocation is visible and must be labeled separately.
5. Ordered retirement and full-slot backpressure are expected. Fail the intended
   concurrency check if avoidable waits prevent a ready free slot from starting.
   Do not equate absent default-stream joins with proven end-to-end overlap.

Results include CPU reference, per-arm JSON/logs/reports, manifests, commands,
and summary. Timeline verdict remains uninspected until CUDA/NVTX analysis.

## Completed validation and report locations

Both120-event A/B jobs completed successfully: stress63262310 and
no-background63262312. Reports live at:

```
/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-datasource/profile-stress-01/A.nsys-rep
/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-datasource/profile-stress-01/B.nsys-rep
/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-datasource/profile-natural-01/A.nsys-rep
/global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/nsight-datasource/profile-natural-01/B.nsys-rep
```

The launch example's `profile-user-01` is a template for a new output; do not
reuse the completed directories. Each report has a sibling SQLite export and
`A-timeline.json` / `B-timeline.json` with all steady checkpoints and long calls.

The1.46GiB budget produced6x[10,10] in every arm. Pinned peak was8192bytes;
all8steady publications reused blocks with zero fallback or pressure retries.
Stress B overlapped4/4steady pairs (203-211ms); stress A overlapped0/4 and waited
~500ms inside each slot1 submit. Without the injected background, both arms
had4/4overlaps; A's old joins cost only3.5-4.1microseconds. Natural-companion
acceptance requires this parity in overlap counts and wait classifications,
not equal durations. Unexpected asymmetry would make stress attribution
inconclusive until explained.

KvikIO used CPU fallback. Later stress-B reads also waited on the injected
background on KvikIO's stream; normal retirement still waits on occupied slots.
These reports demonstrate the submit fix and sustained overlap, not absence of
all pipeline blocking. Full wait classification is recorded in
`validation/issue308-datasource/validation.md` in the implementation checkout.

To analyze a new120-event report after exporting it with
`nsys export --type=sqlite --output=/absolute/path/B.sqlite /absolute/path/B.nsys-rep`:

```bash
/global/u2/m/monarin/.conda-envs/psana-build/bin/python \
  /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/implementation/psana/psana/gpu/scripts/issue308_datasource/analyze.py \
  /absolute/path/B.sqlite --output /absolute/path/B-timeline.json
```
