# Isolated KvikIO C validation, SDF 2026-12-16

Decision (2026-12-17): the user chose not to adopt C. Keep stock KvikIO and current
refill order. Passing experiment checks/review establish the measured behavior,
not approval to change KvikIO's general ordering contract. Preserve this evidence
and describe the attempted patch in the PR as an experiment only.

Scope: implement the reviewed fallback-copy stream change and produce an inspectable
C report. This is an isolated dependency experiment, not shared-package adoption.
The earlier plan and PASS review are in `../issue308-datasource/kvikio-fix-plan*`.

## Change and ownership contract

Pinned KvikIO 24.08.02 source `6b80a5c609104ae93b20f4e7ac538d9a1ac99933`:
`StreamsByThread` creates its copy stream with `CU_STREAM_NON_BLOCKING` instead
of `CU_STREAM_DEFAULT`. Its bounce-buffer copy synchronization is unchanged.
Both arms rebuild the same extension from the same Cython output and compiler
options; only VERSION and that native extension differ between package overlays.
`build.json` records commands, hashes and the full external manifest.

Both arms use the same freshly built, sealed psana install from
`220dcd0704727fc370eddc3053f2ad995d308d96`. No psana production source changed.
The original EventPool null-barrier fix is present in BOTH arms. This SDF B is
a new matched baseline, not the recovered Perlmutter report with old timestamps.
The original installed dependency and active environments were not modified.

Safety depends on explicit ownership. `GpuEventManager._retire_issue_and_yield`
finishes retirement before issuing a replacement read. `EventPool.finish_retire_next`
waits registered consumers; reader input holds prevent reuse during borrowed-input
lifetimes. The reader rejects pending/held slots, waits all futures, checks byte
counts, and drains partial failures before releasing handles/destinations.
The patched helper serves writes too: the probe explicitly synchronizes its
producer before pwrite. General callers relying on implicit legacy-default-stream
ordering need a separate API/contract audit before any package-wide adoption.

## Verification

- Host tests: 112 passed; reader, file ownership, concurrent admission, result
  lifetime, input-copy lifetime, slot selection. See `host-tests.log`.
- Job 50007107: COMPLETED 0:0, 4m03s, sdfampere013, lcls:data@ampere / normal.
  All four microprobes and all four DataSource captures completed. A separate
  read-only diagnostic srun step `.0` returned 1 on missing optional log files;
  this was not a validation failure. The batch and extern steps returned 0.
- Micro B/C with 1 and 4 workers: exact unaligned 32 MiB read bytes, two background
  and two no-background reads, registered default-stream consumer before reuse,
  explicitly synchronized fallback writes, repeated concurrent reads. C completes
  stress reads with background pending; B completes after background ends.
- Job 50007166: COMPLETED 0:0, 29s, sdfampere002, same account/QOS. Real-device
  pending-read close, short read, controlled second-request failure with first
  real read drained: passed for both packages. See `device-{B,C}.json`.
- DataSource: mfx100848724 run 51, Jungfrau raw, 120 events, batch 20, 2 streams,
  1.46 GiB GPU budget, 64 MiB publication pinned cap, bulk=False, calibration skipped,
  250 ms task kernel, stress 500 ms independent background / natural 0 ms.
  Forced CPU fallback, one KvikIO worker, 4 MiB tasks. First 40 events warm up.
  All six batches split [10,10] inside the measured admission cost window.
- All 120 timestamps and raw full-image sums match the separate CPU reference.
  This is not a pixel-by-pixel comparison of the full DataSource images.
- All four steady slot pairs overlap in every capture; zero joins in steady
  pool/submit, zero publication fallbacks, pressure breaks or trims. Peak
  publication pinned bytes 8192. Import/native hashes and settings match.
- Offline `analyze.py` passes actual CUDA correlation, stream flags, and overlap
  for the four slot-0 refills of batches 4–7; slot-1 copies are not individually
  correlated by this check. Execution overlap is checked separately for both
  slots in all four steady pairs. Stream metadata flags are 1 (B) and 2 (C).
  `acceptance.json` includes report SHA256s. `*-timeline.json` records all steady
  pairs and long CUDA calls. Negative GPU-start-minus-API-return values mean
  the GPU started before the asynchronous API returned, not negative latency.

## Nsight checkpoints

Artifact root:
`/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01`

Open `profile-01/stress/C.nsys-rep`, times in ms from report origin:

| Activity / row | C batch 4 |
| --- | --- |
| GPU stream 7 / Kernels / default_background | 684.845–1184.845 |
| KvikIO worker / CUDA API / cuMemcpyHtoDAsync | 767.185–767.216 |
| GPU stream 15 / memory copies / HtoD | 767.214–767.606 |
| Main thread NVTX / ds/wait/batch4/slot0/n10 | 768.133–827.219 |

Select the copy API, then its correlated GPU activity: the copy executes before
the unrelated background finishes. This remains true at first-copy starts
1093.795, 1420.828 and 1744.596 ms for refills 5, 6 and 7 respectively.
The other subbatch's execution still overlaps its partner in every steady pair.

Open matched `profile-01/stress/B.nsys-rep`: batch 4 API is 4956.830–4956.853 ms;
its stream 15 copy runs 5253.616–5254.029 ms, after stream 7 background ends
5253.611 ms. API-return-to-GPU-start delay is 296.764 ms. All four B refill delays
are 291–297 ms. B/C report origins differ; compare related activities within each.

Read completion still costs real time: measured C waits 56–61 ms versus B's
348–354 ms. Occupied-slot retirement is separate (roughly 194–200 ms in C).
C has a final `cudaFreeHost` at 2122.953–3189.540 ms while injected default-stream
work drains. It is outside the steady read-copy improvement; the complete pipeline
is not wait-free. `profile-01/natural/C.nsys-rep` is the no-background companion.
Do not infer a general throughput speedup from these controlled/cache-sensitive runs.

Untested: direct GDS, calibration, MPI, bulk-read mode, arbitrary external KvikIO
callers. No global install, upstream publication or push was performed.

Independent implementation review: **PASS**, no blocking findings, on code
`326690fa6761422db7b897a750155aa0c254e619`. See `review-01.json` and
`review-response-01.md` for findings, dispositions and reviewer limitations.
`stream-touchpoint-audit.md` completes the explicit stream-ordering audit.
The identified host-test rerun also passed all 112 tests.

The microprobe's pending-background assertion can fail inconclusively if a
future read itself takes longer than the injected 500 ms. The present captures
passed; actual GPU-copy correlation remains the decisive overlap evidence.
