# Current GPU pipeline design

The base design was reviewed at `fa40ec52a` on 2026-09-29. This page includes
the subsequent GPU default batch-size change to 20 and issue #308 concurrency
changes through runtime commit `0df637d1c`. External algorithms are unchanged
since `6ba5fa586`. This is the implemented experiment/run path for `RunSerial`
and MPI `RunParallel`.

## Responsibilities and execution flow

A CPU BD process orchestrates each GPU. Smd0 reads small data; EventBuilder
aligns timestamps and constructs coherent CPU SMD and versioned `GPUBAT1`
descriptor packets. GPU kernels do not open files or drive MPI.

```mermaid
flowchart LR
    S[Smd0: small data] --> E[EventBuilder: CPU and GPU packets]
    E --> B[BD: receive and admit]
    B --> R[KvikIO: bigdata into device buffers]
    R --> P[GPU XTC parse and field location]
    P --> I[Prepare declared inputs]
    I --> T[GpuTask: one callback per execution subbatch]
    T --> C[Copy publication groups to host]
    C --> D[Deliver individual Events and named results]
    P --> D
```

The direct parser-to-delivery path supplies input access when there is no task.
No automatic calibration, geometry algorithm or output D2H runs in that case.
User callbacks own science algorithms and their scratch/output allocations.
Psana owns scheduling, input preparation, dependency tracking and output delivery.

MPI uses the common transport:

```text
RunParallel.events -> _events_impl -> BigDataNode.start
  -> _batch_envelopes -> Events -> GpuEventManager.process_batch
  -> EventEnvelope -> RunParallel._materialize_event -> Event
```

`_batch_envelopes` posts a request for the next EB batch before yielding the
current one. `GpuEventManager` does not own MPI communication. It fills available
execution slots with independent subbatch reads before CPU event materialization,
then collects reads and submits GPU work in order. CPU and GPU event identity remains correlated by timestamp
and original batch event index. No separate GPU event loop is required in user
code. In serial mode `RunSerial` owns a `GpuEventManager` iterator fed by the
SMD reader/EventBuilder, and materializes the same public Event interface.

## Routing and setup

`DsParms.resolve_gpu_stream_ids()` routes whole streams. `gpu_det` gives selected
streams exclusive GPU ownership and requires each to contain only the selected
normal detector. `hybrid_det` keeps the same stream in both CPU and GPU packets;
it supports shared streams by reading their complete bigdata twice. A detector
cannot be selected in both modes, nor can exclusive/mirrored stream sets overlap.

MPI assigns each BD worker a device by a least-loaded pass over the visible
PCI ids gathered across the node's GPU workers, then groups ranks by
driver-reported `(hostname, PCI bus id)`. Automatic budgets divide the
discovered device capacity among those true peers, so the count comes from
device identity rather than rank arithmetic. See
[device placement and shared constants](device_placement_and_shared_constants.md).

`GpuEventManager._setup_gpu_pipeline()` creates the shared device budget,
Configure tables, detector bindings, execution pool, parser and reader. It
resolves all configured event fields of selected detectors, excluding Configure
payload fields. Only task-declared dense inputs receive gather buffers; only
requested constants receive task device copies.

The current manager sets canonical segment IDs to the **sorted union of physical
segment IDs in Configure**. Dense rows follow that binding, not child-XTC byte
order. Always use `batch.segment_ids(detector)` to relate dense rows to physical
calibration-array indices. The parser independently resolves each physical field
through stream, NamesId and field identity.

GPU-exclusive detectors skip CPU-derived calibration/geometry preparation.
CPU/hybrid consumers retain their CPU setup. Late geometry variants missing from
node-shared startup caches compute locally instead of entering event-loop MPI
collectives. Requested task constants retain their original values; staging
never implicitly inverts gains or builds masks.

## Read grouping and execution batching

These sizes have different meanings:

| Control or object | Meaning |
| --- | --- |
| `batch_size` | Requested upstream event batching; defaults to 20 with GPU routing, 1000 for CPU-only runs |
| `GpuSubbatchView` | Complete-event slice admitted for one GPU execution |
| `gpu_bulk_target_bytes` | Small-input grouping target/classification, default 1 MiB |
| `InputWindow` | Lifetime owner of a read/parser allocation, possibly used by several executions |
| `n_gpu_streams` | Execution-slot depth, default 2 |
| Publication group | One contiguous output array with selected event-row mapping |

An explicit `batch_size` overrides the default. GPU routing means `gpu_det` or
`hybrid_det`, independently of whether a task is supplied. This is one setting
for the whole DataSource, including CPU detectors in mixed runs. The latest JF
staging and user-kernel scaling campaigns explicitly used 20. Good scaling
requires investigating batch size against the kernel work, scratch/output memory
and GPU/BD layout; other values still need workload-specific validation. The
default is not an automatic memory or performance optimum.

With bulk reads enabled (the default), `GpuFileEpochs` resolves chunk/file
identity from ordered transitions. `gpu_stream_read_plan` and
`gpu_group_schedule` separate small retained groups from execution-bounded
large groups. `InputGroupPool` owns their reader/parser storage and planned uses.
A small input can remain resident for several executions; an execution can use
multiple input windows. Read-group lifetime does not determine callback frequency.

`gpu_read_plan` coalesces adjacent ranges only within compatible stream/file
identity and the admitted window. Logical per-dgram descriptors still locate
individual payloads inside the allocation. Turning `gpu_bulk_read` off uses
per-dgram requests with execution-scoped input storage; it does not disable
batched user callbacks.

`KvikioGpuReader.wait_batch()` waits every submitted future, validates byte counts,
retains errors, and releases pending file references only after draining the
futures. This host join establishes raw-byte readiness before parsing.
Execution submission does not synchronize the CUDA null stream: parser config,
gather routing and input-window producers have explicit readiness events, and
production task constants finish their budgeted setup uploads before use.
Internal unbudgeted `RequestedConstants` callers must establish upload completion
before handing arrays to another stream. Retirement, read completion and blocking
publication fallback still mean the pipeline is not entirely nonblocking on the
host. KvikIO can use direct GDS or CPU fallback; availability
logging is not proof of direct I/O for every read. Accepted measurements use
explicit CPU fallback.

## Task submission and host delivery

`EventPool.submit()` waits on input-window readiness, constructs event views,
and selects rows with both GPU input and a matching CPU delivery envelope.
Requested dense inputs are aligned to exactly those rows; missing detector
segments are zero-filled with false presence. It calls `dispatch_task()` once
for a nonempty selected subbatch on the current producer stream. An empty
selection invokes no callback.

`BatchInputContext` uploads device identity/field metadata only if requested
during the callback. Dense-only callbacks incur no task-metadata upload. The
callback context expires on return. A producer completion event follows all
submitted work; context expiry does not mean the kernels have finished.

`batch.keepalive()` retains scratch; `batch.publish()` retains a device array and
maps its leading rows to selected event indices. The manager queues
`PublicationD2H` immediately after successful submission. Nonempty groups copy
once each on a copy stream that waits for producer completion. One terminal
copy-completion event covers that execution's payload copies. Multiple output
names or disjoint groups can require multiple copies.

Public `Event` delivery still occurs per event. `evt.gpu.get(name).on_cpu` waits
for its host token if needed and caches an independent NumPy row. It neither
invokes the callback nor starts the normal publication copy. Task outputs are
host-delivered; parsed input fields retain separate leased device access.

## Memory ownership and backpressure

The device ledger accounts for participating Configure, raw input, parser,
locator, dense-input, task-metadata and requested-constant allocations. Admission
reserves allocation growth before I/O, including old/new storage overlap during
replacement. Cached buffers remain charged. Aliases retaining participating
allocation owners retain their charges even after a cache is trimmed.

Automatic capacity divides device memory among the counted BD peers; an explicit
`gpu_memory_budget_gb` sets a per-BD GiB limit. The manager keeps 10% admission
headroom and computes a per-execution target using pool depth. Pressure can split
complete-event subbatches, reduce overlap, or trim only safe cached storage. An
indivisible event that cannot fit fails explicitly. User scratch, independent
device copies, CUDA/KvikIO allocations and allocator overhead are outside this
ledger; headroom cannot bound arbitrary user allocation.

The output pinned-memory budget is separate: **64 MiB per BD** by default,
configurable with `gpu_d2h_pinned_bytes`. Page-rounded blocks count, including
cached blocks and those held by result tokens. Zero cap, an oversized group or
insufficient remaining capacity selects a blocking copy to ordinary NumPy memory.
There is no cache eviction during the run. Pinned allocation failure is an error,
not a guaranteed pageable fallback. Input/gather/task metadata pinned allocations
and user-retained NumPy results are outside this output cap.

The owner chain is:

```text
reader/parser allocation -> InputWindow -> execution/input leases
user scratch/publication -> producer lease -> copy completion
public input view        -> input lease    -> external consumer completion
```

Execution retirement first waits for the producer and yields events while input
leases remain live. After delivery, it waits all registered consumers before
releasing storage. `on_gpu_view(stream)` registers completion on context exit;
an escaped raw array is not a snapshot. Failed drains quarantine owners for a
later retry instead of treating Python garbage collection as CUDA completion.
The grouped-input pool separately tracks future planned uses and deferred
consumer completion before returning storage.

## Transitions, close and errors

Before EndRun dispatch, the manager drains executions and idle input-group
consumers. BeginStep does not drain: each subbatch carries its own
`StepScope` (issue #153), so the next step's work may be submitted while the
previous step's is still in flight, which removes the pipeline bubble at
every step boundary.

Transitions are queued rather than dispatched by the manager, and delivered
downstream in record order: a transition goes out after the events it
follows and before the first event recorded after it. The consumer calls
`run._handle_transition()` exactly once per transition envelope. A packet's
transitions are never released before its own events have been submitted or
yielded.

BeginStep increments `step_generation` and does not refresh requested
constants: one constant set per run is the supported model, and BeginStep
does not fetch the calibration database.

End-of-input, max-events and EndRun flush pending deliveries. `finish()` and
`close()` guard repeated cleanup. Close drains pre-issued reads and consumers,
then releases parser/reader/constants and materializes retained host tokens before
releasing the pinned cache. If a join fails, storage stays owned for retry.

Use `with closing(run.events())` for deterministic early exit or loop-body errors.
Closing a started serial GPU iterator is terminal for that run. A retained
iterator is not closed by a bare `break`. MPI close also drains outstanding EB
batch messages; it is not a collective stop request. Fatal pipeline exceptions
abort the psana communicator; ordinary generator close is not treated as fatal.

## Validation

The current runtime passed 608 main CPU tests (173 skips, 7 deselections), 5
explicit `byhand_*` MPI tests, 173 A100 integration tests, and 18 public MPI cases.
These include 2 real-calibration delivery cases, 12 close/break/loop-error cases,
and 4 expected callback-error aborts across exclusive/hybrid and bulk off/on.
Device tests cover task/D2H transition drains, constant refresh, owned-copy
isolation, non-Corrupted damage, tails, pressure and failed-completion retention.

Jobs: CPU **39479129**; completed device/publication phases **39479128**;
final lifecycle matrix **39479943**. Job 39479128 was canceled only after its
accepted phases to revise the remaining harness. Two discarded harness attempts
are described in the [acceptance manifest](performance/evidence/acceptance.json).
Synthetic transition fixtures complement public real-data tests; they do not
claim a live scan changed calibration constants. Performance acceptance and
hardware scope are recorded separately in the two performance reports.

## Source map

| Area | Authoritative implementation |
| --- | --- |
| Parameters/routing | [ds_base.py](../../psexp/ds_base.py) |
| EB packets | [eventbuilder.pyx](../../eventbuilder.pyx), [gpu_batch.py](../gpu_batch.py) |
| MPI/serial entry points | [node.py](../../psexp/node.py), [mpi_ds.py](../../psexp/mpi_ds.py), [run.py](../../psexp/run.py), [events.py](../../psexp/events.py) |
| Orchestration/admission | [gpu_events.py](../gpu_events.py), [gpu_admission.py](../gpu_admission.py) |
| I/O and groups | [gpu_kvikio_read.py](../gpu_kvikio_read.py), [gpu_stream_read_plan.py](../gpu_stream_read_plan.py), [gpu_group_schedule.py](../gpu_group_schedule.py), [gpu_input_group.py](../gpu_input_group.py) |
| Task execution | [gpu_task.py](../gpu_task.py), [gpu_task_batch.py](../gpu_task_batch.py), [gpu_producer.py](../gpu_producer.py), [gpu_stream.py](../gpu_stream.py) |
| Completion/allocations | [context.py](../context.py), [gpu_input_window.py](../gpu_input_window.py), [gpu_allocation.py](../gpu_allocation.py), [gpu_budget.py](../gpu_budget.py) |
| Output delivery | [gpu_d2h.py](../gpu_d2h.py) |

## Submission ownership and concurrent read admission (issue #308)

The controller now represents an admitted subbatch with a `_GpuSubmission` owner.
It captures the subbatch and its `StepScope`, batch identity, grouped-input context,
execution-slot and parser-buffer reservations, admission hold, pending reads and
completed read result.
The owner is registered before I/O and remains live after read completion until
execution submission transfers the inputs into the existing execution leases.

`EventPool.reserve_slot()` claims an empty slot without a CUDA wait. Tokens are
checked by identity; stale or foreign tokens cannot submit or cancel another
owner's slot. Reservations are distinct from occupied executions: `reserved_count`
reports them, while `active_count`, producer retirement and `flush()` describe
submitted executions. The controller drains reserved reads separately before
closing the input-group pool, parser or reader. Direct submission cannot bypass a
reservation, and cancelling the ring head does not advance submission order.

Successful submission consumes the token into its execution slot. A clean
submission failure leaves the token cancellable and the ring unchanged. If CUDA
completion is unknown, the existing failed execution owns the slot in quarantine;
the token is consumed and the controller returns only the unused hold remainder.
Registered consumers and quarantined allocations retain their existing lifetimes.

Pre-I/O admission failure cancels its record before pressure recovery can flush,
trim and recompute a reservation. A failure after any group read starts retains
that record for cleanup and cannot enter the admission retry path, even when the
exception is a memory-pressure error. Read cleanup attempts every outstanding key
before raising; unknown completion retains both the reservation and hold for a
retry. Cache trimming requires no occupied executions, reserved slots or read
records, so it cannot invalidate an outstanding growth estimate.

The controller fills empty execution slots with pending reads before CPU envelope
preparation and before collecting the next read. For an empty two-slot pool and
subbatches A/B/C, it issues A and B, waits/submits A then B, and admits C after
ordered retirement releases slot 0. Each pending record reserves the exact parser
buffer used for its growth estimate and eventual parse; unequal caches cannot make
two records count the same reusable storage. Shared input groups are issued once;
FIFO submission parses an earlier shared group before a later subbatch uses it.

Admission is bounded by execution slots, parser storage, input-group credits and
complete byte-budget holds. Filling never retires work or yields results. On
pre-I/O pressure, it stops filling, submits the earlier pending owners, then retries
through the existing ordered retirement and flush/trim recovery path once no
unsubmitted owners remain. Persistent pressure is an error, not a spin loop.
Parser reservations also prevent direct parser calls or cache trimming from
invalidating admitted work. Parsing transfers the reservation into the window or
the existing failure quarantine; cancellation cannot release a quarantined owner.

No record crosses a normal packet boundary. Interrupted packets with outstanding
owners cannot be reentered; later records after a failed head are drained only by
cleanup. Public delivery, submission and retirement remain ordered. max_events
still controls selected envelopes while every planned subbatch is submitted.

Multiple subbatch reads can be outstanding when multiple slots
are free, notably at startup or after a flush. With a full ring, existing ordered
retirement normally still allows one pending read plus depth-1 executions.
The unconditional null-stream join at execution submission has been removed;
ordered read collection, submission, retirement and public delivery are retained
by agreement for this change. Ready-first scheduling and opportunistic retirement
remain deferred. Real-data Nsight captures demonstrate execution overlap under
the tested conditions; they do not establish a universal throughput improvement.
Debug logs identify admitted batch/subbatch/slot and blocked admission reasons.

Stock KvikIO remains the supported dependency. Its CPU-fallback copies can still
wait for legacy default-stream work; removing the psana submission join does not
remove that dependency. An isolated C experiment changed KvikIO's private copy
stream to nonblocking and demonstrated the source of the delay. That patch is
not adopted: it changes library ordering behavior shared by fallback reads and
writes. The experiment is retained as evidence only. A future change must preserve
explicit buffer dependencies and separately justify its API/compatibility contract.
