# Issue 308 DataSource A/B plan

Prepare the same-script, separately installed A/B experiment using real MFX
mfx100848724 run51 Jungfrau data staged at
/pscratch/sd/p/psdatmgr/psdm/mfx/mfx100848724/xtc. Keep A0db670846 and B0df637d1c
from pair-02. No production package changes or source import shims.

Use SerialDataSource(exp/run/dir), detectors=gpu_det=['jungfrau'], batch_size20,
n_gpu_streams2, max_events120. No calibration requested: real raw input and a
uint64 per-event full-image sum publication checked against an independent CPU
DataSource pass. Enable automatic PublicationD2H with explicit64MiB pinned cap.
Keep real KvikIO reads and parser/gather; record actual GDS/fallback status.
Use gpu_bulk_read=False initially to isolate per-datagram admission/read/submit;
report this choice explicitly (grouped bulk path is a separate follow-up).

Configuration metadata confirmed32 segments of512x1024 uint16:32MiB raw/event.
The baseline variable footprint is about64MiB/event (read buffer+dense gather),
plus parser/metadata/alignment. With2 slots and10% admission margin, ~1.4GiB is
the lower bound for10 events/slot. Candidate1.46GiB gives ~672.8MiB/slot before
fixed storage; select/freeze a common value only after actual admission records
show20->[10,10] and successful concurrent reservation without fallback flushes.
Record actual cost components, fixed charge, limit, and planned/observed sizes.

The identical callback computes full-frame sums on the assigned stream and adds
the prior probe's40ms one-block-per-event delay to make overlap visible. Harness
optionally injects independent150ms default-stream work after each slot0 submission
(after publication enqueue), retained through run-end. Label stress explicitly;
this is real-data pipeline concurrency validation, not throughput measurement.
Allow background-ms0 for natural-path follow-up. Both arms use identical settings.

Instrument existing methods only with NVTX/timing/counters, preserving originals:
read issue/wait, manager submit, pool submit, retirement, publication enqueue,
host materialization. Record each submission's slot/batch/event identity. Trace
full event loop; mark first40 events warmup and assess later repeated reuse. Do
not insert flushes, per-pair drains or extra CPU copies between submissions.
Normal ordered consumption reads compact automatic host publications, not raw
images. Retire/end-of-run waits are expected; label and distinguish them from
waits with free slots. Inspect all steady submissions, not first pair alone.

Validation: host syntax/manifest/environment checks; small GPU budget/preflight
and A/B correctness/profile job within existing one-GPU5min shape if feasible;
check allocation balance. Preserve node-local Nsight staging from repaired wrapper.
Fail on mismatched timestamps, sums, unexpected split sizes, pinned fallback, or
cross-install imports. Profile interpretation is separate from mere report existence.
Review plan and final implementation via existing authorized independent Claude
loop (3 implementation rounds). Preserve old logs, no push requested.

## Revised plan after preflight and review

The detailed revisions and evidence in plan-response-01.md supersede the initial
stress timing/hook and output layout above. Freeze config.json at1.46GiB,250ms
per-subbatch work, stress500ms injected immediately before ready slot1 submit,
after its read wait. Also require a separate background0 companion A/B. New
scripts live in issue308_datasource/ and original synthetic scripts are unchanged.
Acceptance includes all8 steady submits,4/4 B within-batch overlap targets,
measured cost window10c<=allowance<11c, identical setup capacity, zero admission
pressure exceptions/trim flushes, no read-buffer growth after first use per slot,
and zero new pinned blocks/fallback after warmup with demonstrated reuse.
Report inconclusive concurrency if timelines miss targets; correctness/provenance
and budget readiness are separate verdicts. Every wait must be attributed to its
phase. Existing process-local wrappers preserve algorithms except the explicitly
identified independent stress launch; no user-visible production behavior changes.
