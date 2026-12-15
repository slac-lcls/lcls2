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
