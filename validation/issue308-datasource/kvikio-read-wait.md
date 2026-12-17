# Recovered issue 308: KvikIO fallback wait investigation

Investigated locally on sdfiana025 on 2026-12-16, using recovered commit
`220dcd070` on `fix/gpu-stream-readiness-308`. No production changes, new
builds, GPU jobs, commits, or pushes were made for this investigation. The
pre-existing untracked `slurm-63258886.out` is untouched.

The original rollout in `~/issue308-recovery/` was read through its final
user/assistant exchanges. The last question concerned the gap from B's
submit3/slot1 to submit4/slot0. No further implementation had been agreed.

## Recovered result

The earlier stages established slot reservations and explicit input readiness,
then removed the unconditional default-stream synchronization in
`EventPool.submit`. FIFO delivery and safe producer/consumer retirement remain.
The real DataSource A/B tested only the final barrier removal: both installs
already included the earlier concurrency work.

MFX `mfx100848724`, run 51, raw Jungfrau sums: 120 events, batch size 20,
two execution streams, 1.46 GiB budget, 64 MiB publication pinned cap,
per-datagram reads and no calibration. Every arm had six [10,10] splits,
matching CPU timestamps/sums, zero publication fallbacks and pinned peak
8192 bytes. This is sum validation, not pixel-by-pixel image validation.

After warmup, stress A had 0/4 same-batch overlaps and ~500 ms submission
joins; stress B had 4/4 overlaps and no such joins. Without default-stream
stress, both arms overlapped 4/4 pairs. The 250 ms task delay and 500 ms
background are artificial scheduling probes. Total loop time is confounded
by first-use compilation/cache differences; these are not throughput results.

## Trace accounting

Input root:
`/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/artifacts/nsight-datasource/`

All four recovered `.nsys-rep` hashes match committed `acceptance.json`.
All four SQLite hashes match `~/issue308-recovery/artifact-sha256.jsonl`.
The adjacent `inspect_refill_waits.py` reads them without modification and
produces `refill-waits.json`, covering all five inter-batch refills per arm.

Times below use the original stress-B report origin, in milliseconds.

| Interval | Duration | Meaning |
| --- | ---: | --- |
| 925.019–926.145 | 1.126 ms | submit3/slot1 |
| 927.717–1145.337 | 217.621 ms | Main-thread `pool/retire_begin` waits for outgoing slot 0 |
| 1145.799–1147.708 | 1.910 ms | Issue next slot-0 reads |
| 1148.294–1460.588 | 312.294 ms | Main-thread `ds/wait/batch4/slot0/n10` collects read futures |
| 1460.686 | — | submit4/slot0 begins |

The gap from submit3 returning to submit4 entering is 534.542 ms. Retirement
(217.621), issue (1.910), read wait (312.294), and other caller work (2.717)
partition that gap. The worker intervals below overlap these caller intervals
and must not be added to them again.

Slot 0's previous `hold_sum` on stream 13 ends at 1145.326740 ms, immediately
before retirement completes. That wait is necessary before overwriting this
slot's input/output buffers under the current two-slot, FIFO policy.

The independent default background on stream 7 runs from 924.935980 to
1424.938754 ms. On the KvikIO worker thread:

1. `posix_device_read()` spans 1147.286610–1425.111337 ms.
2. `cuMemcpyHtoDAsync_v2` is called at 1147.593554–1147.602611 ms
   (correlation ID 3839). It queues a 4,194,304-byte H2D copy on **stream 15**.
3. The associated GPU copy executes at **1424.944802–1425.103842 ms**,
   starting about 6 microseconds after the background ends. The enqueue-to-start
   delay is 277.342191 ms; the copy itself takes 0.159040 ms.
4. On that same worker, `cuStreamSynchronize` spans
   **1147.602952–1425.110525 ms**, or 277.507573 ms (correlation ID 3846).
5. Further read/copy work continues until the caller's read wait returns
   at 1460.588072 ms. That remaining ~35 ms is not another 500 ms barrier.

This differs from A's submission barrier: B's copy **has been queued** but
cannot execute yet, whereas A's main thread waits before launching slot kernels.

Stream metadata in both B captures records stream 15 with CUPTI flag 1
(default/blocking creation), and execution streams 13/14 plus publication
stream 16 with flag 2 (nonblocking). CUPTI's numeric flags are not the numeric
values of `CU_STREAM_DEFAULT`/`CU_STREAM_NON_BLOCKING`. Stream 15 is an explicit
copy stream, not the legacy null stream itself.

| Refill to submit | Stress-B retirement | Stress-B read wait | Worker copy sync | Natural-B read wait |
| --- | ---: | ---: | ---: | ---: |
| 4 | 217.621 ms | 312.294 ms | 277.508 ms | 35.557 ms |
| 6 | 219.345 ms | 310.532 ms | 275.549 ms | 35.126 ms |
| 8 | 218.844 ms | 310.440 ms | 276.238 ms | 34.613 ms |
| 10 | 211.394 ms | 317.740 ms | 283.235 ms | 33.976 ms |

Natural B still has 210–218 ms retirement waits in these refills. Its first
fallback-copy sync costs only about 0.172–0.174 ms, and enqueue-to-GPU-start
latency is below 0.001 ms. Stress A's first refill copies similarly start
promptly because its submit join already consumed the background delay.
Earlier-cycle warmup numbers are retained in JSON, not mixed into this table.

## Code establishes the dependency chain

The report records KvikIO **24.08.02**. Its installed Perlmutter path is not a
usable SDF installation; the external source inspection used the official
matching release tag, not a claim of binary identity with a local package.

- `gpu_events.py:_retire_issue_and_yield` calls `begin_retire_next`, yields
  ordered results, finishes consumer retirement, and then issues new reads.
- `gpu_stream.py:begin_retire_next` synchronizes the outgoing execution stream;
  `finish_retire_next` waits for registered consumer leases before reuse.
- `gpu_kvikio_read.py:_submit_read` passes GPU slices to `CuFile.pread` and
  retains futures and buffer owners. It supplies no copy-stream argument.
- `gpu_kvikio_read.py:wait_batch` calls each future's `get()`, validates byte
  counts, and only then makes the read available to the parser/submission.
- KvikIO's [v24.08.02 posix_io.hpp](https://github.com/rapidsai/kvikio/blob/v24.08.02/cpp/include/kvikio/posix_io.hpp#L71)
  creates its per-context/per-worker copy stream with `CU_STREAM_DEFAULT`.
  [Lines 236–244](https://github.com/rapidsai/kvikio/blob/v24.08.02/cpp/include/kvikio/posix_io.hpp#L236)
  select that stream, perform the POSIX read into a pinned bounce buffer,
  enqueue H2D, and synchronize the copy before the buffer is reused/returned.
- CUDA's [legacy-stream ordering rules](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/stream-sync-behavior.html)
  order blocking-stream operations behind preceding legacy-stream work.
  Nonblocking streams are exempt. The trace's queued-copy timing and stream
  flags agree with that source-level mechanism.

The saved trace establishes the caller/worker distinction, copy stream,
enqueue time, execution time and repeated alignment with background completion.
It does not record a full dependency graph or the worker sync's stream argument;
the sync attribution also uses its same-thread enclosing read and the matching
release source. A controlled copy-stream flag experiment would test causality
directly. We have not yet run that experiment or audited a newer KvikIO release.

There is also a scheduling consequence: slot 1's old kernel finishes at
1186.219 ms, while the main thread is collecting slot 0's reads. The main
thread does not retire/refill slot 1 until after submit4. Changing that policy
is separate work and is not necessary to establish the copy-stream dependency.

## Candidate next experiment, not an implemented fix

Keep psana B, two slots, input sizes, and budget fixed. In an isolated SDF
KvikIO build, compare this release's existing fallback-copy stream against
the same code creating that stream with `CU_STREAM_NON_BLOCKING`. Keep the
copy synchronization, future completion, buffer ownership and byte validation
unchanged. Warm up both cases equally and include a no-background companion.

Acceptance: stream 15's H2D starts and finishes while the independent default
background remains pending; the ~278 ms enqueue delay disappears; output and
read byte counts remain correct; slot retirement still waits until all actual
users finish. Check both early close/error cleanup and raw-buffer reuse before
adopting the change. This predicts removal of unrelated background coupling,
not elimination of necessary copy-completion or two-slot backpressure waits.

Do not simply delete KvikIO's `StreamSynchronize`: the pinned staging buffer
could be overwritten or returned before H2D completes. A Python `with stream`
around `pread` would not select this internally created worker stream either.
An upgrade may be another option, but its behavior must be inspected and tested
before choosing it. No change to user-visible FIFO ordering is proposed here.

Reproduce the offline inspection on sdfiana:

```bash
python3 /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/implementation/validation/issue308-datasource/inspect_refill_waits.py \
  /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/artifacts/nsight-datasource
```
