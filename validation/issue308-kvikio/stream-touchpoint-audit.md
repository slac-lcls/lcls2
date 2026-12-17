# Default/current-stream audit for the isolated C experiment

Read against psana `220dcd070` (unchanged production sources in code review
`326690fa6`). This records the accepted KIO-PLAN-01 audit and response to
KIO-IMPL-01. Locations below are in `psana/psana/gpu/`.

| Touchpoint | Ordering and lifetime classification |
| --- | --- |
| `gpu_input.py:634,661`, `_GpuFieldViewContext` default stream | Lease registered. Entry waits `result_ready` on the selected stream (640); exit records completion and registers it (664–672). Child input leases drain at 675; parent retirement drains registered completions. Recording failure synchronizes the same stream (666). |
| `gpu_input.py:851`, `GpuFieldResult.on_gpu` current stream | Lease registered. The D2D copy runs inside `on_gpu_view(stream)` (852–854), using the preceding event registration. New destination ownership is independent; its consumer must respect the copy's stream ordering. |
| `gpu_input.py:874`, `GpuFieldResult.on_cpu` current stream | Lease registered and host joined. Blocking `value.get()` occurs inside `on_gpu_view(stream)` (875–879); the context also registers completion. |
| `context.py:113`, `_GpuViewContext` default stream | Lease registered. Entry waits producer readiness (116); exit records completion (130–137), and `SlotLease.wait_until_safe_to_reuse` synchronizes ready/consumer events (80–83). Recording failure joins the selected stream (133). |
| `context.py:210`, `GPUResult.on_gpu` current stream | Lease registered when slot backed. Copy is enclosed in `_GpuViewContext` (211–212). The no-lease branch (208) is independently owned and retains the caller's stream-ordering responsibility. |
| `gpu_detector.py:118`, canonical routing upload current stream | Explicit dependency. Ready is recorded on the producer (119); gather waits it when first using each other stream (127). Locator readiness is separately waited at 132–135. Setup uploads with a budget additionally host join in `upload_owned`. |
| `gpu_detector.py:261`, `prepare_batch` default-stream fallback | Requires explicit caller ordering if invoked standalone. In the supported EventPool path, the slot stream is passed explicitly (`gpu_stream.py:297,300`), gather is queued on it, completion recorded at 377, and producer/lease retirement joins at 192/210 before reuse. The tested pipeline does not use the default fallback here. |
| `gpu_allocation.py:112`, `upload_owned` current stream | Host joined in the budgeted path: synchronize after upload (125), also on error (129), quarantine on failed drain (131). The no-budget `cp.asarray` branch (109) does not add a host fence; it needs caller stream/readiness ordering, such as the canonical routing ready event above. |

Example: a default-stream consumer borrows a raw input in `on_gpu_view`, queues
its read, and exits the context. Its completion event is registered before
retirement; the next KvikIO read into that destination is issued only after
retirement drains the event. The C copy stream can therefore ignore unrelated
default-stream work without ignoring this consumer. The real-device microprobe
tests that sequence in both arms with one and four KvikIO workers.

This audit does not authorize escaped borrowed views, work enqueued on a stream
other than the one registered by the view context, or unsynchronized external
KvikIO reads/writes. Those need explicit dependencies. No incidental legacy
default-stream barrier is part of the supported buffer-ownership contract.
