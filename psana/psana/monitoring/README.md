# Opt-in analysis monitoring

`from psana.monitoring import HostResultMetrics, NodeResourceMetrics`

Both helpers use psana's existing Prometheus registry and background push-gateway
publisher. Enable `DataSource(..., monitor=True)` to publish. They do not start a
second publisher, change the publishing cadence, flush on exit, synchronize CUDA,
or measure CUDA kernel execution time. Short runs can finish between publications.
An explicit `registry=CollectorRegistry()` supports custom collection and testing;
the caller is responsible for publishing that registry.

## HostResultMetrics

Create one `HostResultMetrics("analysis_name")` per event loop and use it from one
thread. The stable analysis name is exported as the `example` label for dashboard
compatibility. Multiple instances share counter families within a registry.
Do not use event IDs or other unbounded values as labels.

- Replace a blocking `array.get()` with `metrics.get(array)`.
- Replace a `GPUResult.on_cpu` access with `metrics.on_cpu(result)`.
- Call `metrics.event_done()` once after completing each instrumented event,
  including events with no host result accesses.
- If catching an error and skipping that event, call `metrics.discard_event()`
  before processing the next event. Pending accesses are not published until
  `event_done()`; discard removes them without counting an event.
- Wrap input acquisition in `with metrics.input_access():` and GPU work submission
  in `with metrics.work_submission():`. For batch callbacks, pass
  `events=batch.size`, including partial batches. Scopes on one instance must not
  overlap. Successful scopes count independently of subsequent event completion;
  failed scopes do not count.

Result-access time includes waiting and copying at the wrapped call site. It
excludes framework waits before event delivery. For a completed GPU task, an
`on_cpu` access may only retrieve an already-ready result. Submission time includes
Python, allocations and library calls (which may themselves block), minus result
accesses timed by the same instance within the scope. It is not GPU utilization.
For example, a 10 ms submission scope containing a 3 ms wrapped `get()` contributes
7 ms to submission and 3 ms to result access, even if `event_done()` is inside the
scope. Instrumenting these boundaries has overhead; it is optional.

Counters retain these names:

| Counter | Labels | Meaning |
|---|---|---|
| `psana_user_events_total` | `example` | Completed instrumented events |
| `psana_user_host_result_access_calls_total` | `example` | Host accesses in completed events |
| `psana_user_host_result_access_seconds_total` | `example` | Host access seconds in completed events |
| `psana_user_gpu_stage_events_total` | `example`, `stage` | Events covered by successful scopes |
| `psana_user_gpu_stage_seconds_total` | `example`, `stage` | Scope seconds excluding timed host accesses |

Stages are `input_access` and `work_submission`. Compute time per event as
`rate(seconds_total[1m]) / rate(events_total[1m])` using the matching denominator,
and multiply by 1000 for milliseconds. Stage events may run ahead of delivered
results, so do not divide stage time by `psana_user_events_total`.

## NodeResourceMetrics

All MPI ranks must enter `with NodeResourceMetrics():` **before** constructing
DataSource, process all runs inside it, and leave collectively. Keep the DataSource
object alive until after context exit. One shared-memory node leader registers a
collector; on normal exit it waits for local peers so early-finishing SMD0/EB
ranks continue publishing while BDs work. `PS_PARALLEL=none` is supported without
this helper importing MPI. Context instances may be reused sequentially, not nested.
Use only one active node monitor per process/registry.

The collector runs on psana's existing publisher thread, never in an event loop.
It reads Linux `/proc/meminfo`, `nvidia-smi`, and `ethtool -S` (two-second timeout
per command). Install those tools and grant read access for the desired sources.
Missing sources are logged once and omitted, with no stale cached values or fake
zeros; other sources continue. One failing NIC does not hide another readable
physical port. Probe time can delay a publication when commands are slow.

All metrics have `hostname`. Names below have the prefix `psana_node_`:

| Metric suffix | Additional labels | Meaning |
|---|---|---|
| `memory_total_bytes` | — | Node RAM capacity |
| `memory_available_bytes` | — | Available RAM including reclaimable memory |
| `gpu_memory_used_bytes`, `gpu_memory_free_bytes`, `gpu_memory_total_bytes` | `gpu_uuid` | Whole-device memory reported by nvidia-smi |
| `network_receive_bytes_total`, `network_transmit_bytes_total` | `interface` | Physical port `rx_bytes_phy` / `tx_bytes_phy` counters |
| `resource_sample_timestamp_seconds` | `source` | Successful read time for `memory`, `gpu`, or `network` |

These are whole-node/device/port readings, **not job-exclusive accounting**.
GPU visibility follows `nvidia-smi` and device permissions, not CuPy ordinals or
`CUDA_VISIBLE_DEVICES`. NICs must be physical, up, and expose both physical byte
counters; bonds, virtual interfaces and fallback software counters are excluded.
Use `rate()` for traffic and bytes / 1024^3 for GiB. Available RAM includes file
cache; `total - available` is not the sum of psana process RSS.

Filter dashboards for fresh source timestamps because push-gateway series can
outlive a job. A source timestamp is updated if that source supplies readings;
for network it does not imply every NIC succeeded.

This context supports normal collective completion, not MPI rank-failure recovery.
A body exception skips the normal exit barrier so it can reach psana's existing
uncaught-exception MPI abort handler. Do not catch a rank-local exception outside
the context and continue while other ranks are in collectives. The helpers do not
repair publisher transport errors or add support for psana's HTTP exposer mode.
