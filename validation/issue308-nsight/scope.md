# Issue 308: prepare a small default-stream barrier A/B

Compare real frozen Python sources: A=0db670846 (stage two, barrier present),
B=0df637d1c (stage three, barrier removed). Same native extensions and harness.
No production monkeypatches. Report and verify imported source hashes and paths.
Use the existing tiny synthetic parsed-XTC fixture, two EventPool slots and the
same GpuTask callback. This is an internal submission probe, not DataSource,
file-read admission, publication staging, MPI, GDS or throughput acceptance.

Warm parser, both callback slots, kernels, allocations and metadata before capture.
The callback inherits its assigned stream, publishes one uint32 result, and runs
a one-block clock64 delay kernel (~40 ms). After submitting slot 0, launch an
independent one-block default-stream delay (~150 ms), then submit slot 1. Its
storage is separate, retained and drained; neither slot depends on it. A should
host-wait in slot 1 submission; B should enqueue slot 1 while background work is
still pending. Use NVTX ranges and a CUDA-profiler capture range. Repeat a few
pairs, retire in FIFO order, validate exact outputs while each record is owned.
Copy outputs only after both submissions; no automatic PublicationD2H is used.
Document sufficient reusable pinned capacity for the later full-pipeline test.

Prepare a driver that snapshots pinned source revisions, launches separate nsys
processes, saves JSON provenance/observations and reports, plus a small Perlmutter
batch wrapper and instructions. Default-stream query immediately after submit
and host durations are diagnostics; GPU overlap requires inspecting kernel
intervals on different CUDA stream rows. A default-stream synchronize is a CPU
wait, not a device-wide join of nonblocking streams. Ordinary process code already
inherits the assigned stream; background injection is deliberate test scaffolding.

Acceptance: host syntax/CLI/provenance checks; runnable GPU command and explicit
timeline criteria; independent plan and final implementation review. Do not claim
device correctness, absence of waits or overlap without executing/inspecting the
profiles. This request prepares the experiment; GPU profiling may be left for the
user to launch. No native build, production edits, commit push or large job.

## Review clarifications

Copy each output only inside pool.flush()'s yielded record: flush synchronizes
that record's producer stream before yielding, and the generator remains open
until the check finishes. The kernel writes raw[300]+1 after its delay. Each pair
retires both records and drains its background before the next pair. Scratch is
retained for the entire experiment. Background uses explicit Stream.null.

Pin the legacy-default environment, record stream handles/environment and derive
approximate clock64 ticks from device clockRate (kHz). Actual kernel durations
come from Nsight, not that frequency estimate. Warm both kernels and both slots.
Disable cyclic GC during capture. Use a minimal psana package __path__ source shim
with a named native fallback (same proven isolation method as stage-one tests).
Export every psana source file from Git; verify hashes of every imported psana
Python file and native extension, and require both arms to match except
psana.gpu.gpu_stream. Check the actual submit AST for the null barrier too.
This is explicitly not a test of installed psana package initialization.

For each pair, require background_pending_before_slot1=true and exact results.
A: slot-1 submit contains legacy-stream cudaStreamSynchronize spanning the
remaining background work, and slot-1 kernel starts after background finishes.
B: neither submit contains a host stream/event/device synchronize; slot-1 kernel
starts on a distinct stream before the background ends. Separately require a
positive intersection of the slot-0 and slot-1 kernel intervals to claim overlap.
Match kernel launches to JSON stream handles via CUDA API correlation (Nsight's
stream row IDs are not necessarily the numeric stream pointers).

Check the critical submission interval (slot-0 submit through slot-1 return)
for cudaMalloc/cudaFree/cudaHostAlloc/cuModuleLoad/JIT or other blocking work.
If present, mark the pair inconclusive and investigate; do not call it a barrier
pass. Expected retirement/diagnostic-copy/background-drain waits later in the
capture are allowed and labeled. This deliberately narrows review suggestion
NSIGHT-PLAN-02's whole-capture prohibition: the experiment needs those labeled
terminal joins, but none can occur before slot-1 submission. No elapsed-time
threshold in pytest and no host-duration-only overlap claim.
