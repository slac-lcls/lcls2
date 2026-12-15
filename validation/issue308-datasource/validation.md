# Real DataSource A/B validation

Prepared and executed on Perlmutter; existing independent pair-02 installs:
A0db67084677502afd81e6e2b0eb8809106d8a8cf and
B0df637d1cfd24fdd40307394b27ca716c6bf548c. Harness captured at87f4afd2c60686327f86c1e9ac8bfec7468c1bd8.
Later code adds only offline timeline analysis and explicit post-run admission
window assertions; the captured probe.py hash matches the final probe exactly.

Preflight63261737 passed60events/arm. It measured the1.46GiB budget, and exposed
interference when null-stream stress was injected BEFORE a later KvikIO read.
The final stress injects after read completion, before ready slot1 submit.

Final jobs:63262310 stress completed0:0 in2m03s;63262312 no-background companion
completed0:0 in1m59s. Four reports exist under sibling nsight-datasource/
profile-stress-01 and profile-natural-01. Their sizes/SHA256s are in acceptance.json.
All120events/arm exactly match an independent CPU DataSource timestamp/full-sum
reference. All6batches/arm split20->[10,10], with12submissions,2execution streams.
Every original per-arm JSON/log/report and CPU reference is preserved there.
Compact plans/costs/setup/call/pinned records are committed here.

Fixed charge57344bytes. Per-event cost67200256bytes:
33557176read +33554760prepared +88320parser. Budget1567663063bytes(1.46GiB),
margin156766306, capacity1410839413, allowance705419706/slot.
672002560 <=705419706 <739202816 (10c<=allowance<11c).
Both arms have identical setup/capacity; all120event cost rows match this window.
Every10event subbatch reads335571760bytes, so no later read-buffer growth.
Both arms use pinned cap67108864, peak8192bytes; all8steady publications reuse
existing blocks, with0new blocks,0fallbacks,0pressure breaks and0trim flushes.

CUDA/NVTX SQLite analysis covers all8steady submissions(seq4..11), following
40warmup events. Actual slot kernels are matched via launch correlation IDs,
not merely host timing or Python stream pointer values. Long CUDA calls are
attributed to the innermost same-thread NVTX range when captured.

- Stress A:8pool.submit joins,4slot1 joins500.37-500.41ms;0/4within-batch overlaps.
- Stress B:0pool.submit joins;4/4overlaps203.34-211.32ms.
- Natural A:8near-zero joins(3.5-4.1microseconds);4/4overlaps185.15-192.33ms.
- Natural B:0joins;4/4overlaps201.62-209.46ms.

Stress A also has roughly 200 ms `retire_begin` waits for the previous
slot-1 kernel, whose launch was delayed by the previous submit join. This
increases the slot-0-to-slot-1 submit gap to roughly 257 ms, versus 39 ms
in B. Thus A's 0/4 overlap result includes a cascade of earlier joins,
rather than only the join within each pair. Steady batch periods differ
(A roughly 818 ms; B roughly 576 ms): A is delayed by submit joins and
their retirement effects, while B still encounters KvikIO read waits
on the injected background. Neither arm is a throughput measurement.

Natural A/B parity means overlap counts and wait classes match; durations are
not asserted equal because file/cache/runtime timing varies. Large natural A/B
join or overlap asymmetry would make stress attribution inconclusive pending
investigation. No such asymmetry was observed. These are controlled250ms delay
kernels after real pixel sums, not application throughput measurements.

All data were read using KvikIO CPU-fallback (version/path in acceptance.json).
Normal host read completion and ordered retirement waits remain. In stress B,
KvikIO worker-thread cuStreamSynchronize under posix_device_read waits275-283ms
on the independent legacy background during subsequent reads. That is outside
pool.submit and is explicitly NOT credited as a removed wait. Final shutdown
also includes a238ms cudaFreeHost wait in stress B; it is within loop finalization,
not a steady submission. Natural runs show read/retirement/final-drain waits but
no comparable background-related KvikIO stall. No whole-pipeline wait-free claim.

The new analyzer emits stream metadata flags and GPU memcpy stream identities.
NVTX tracing only attributes captured CUDA calls; it does not infer uncaptured
worker internals or prove absence of all OS scheduling delays. Startup first-use
compilation differs across A/B because they execute sequentially; steady windows
are explicit and no overall-loop speedup is claimed. MPI, grouped bulk input,
calibration and image-sized publications are not tested in this configuration.

Host checks: syntax/compile, whitespace, normal installed provenance, wrong-arm
native libxtc rejection, changed installed Python hash rejection, extra differing
Python module rejection. Explicit budget-window postconditions were additionally
run against every captured plan without another GPU allocation. The analyzer's
first attempt encountered instantaneous NVTX records(end=NULL); filtering to
completed ranges fixed extraction, then all4real reports passed correlation and
steady-submission-count checks. Original reports were never modified.

Plan review02 PASS; earlier DS-PLAN01..05 repaired as documented. Optional
position-weighted checksum deferred; acceptance is exact sums/timestamps, not
pixel-exact full arrays. DS-PLAN09 natural criteria specified above; DS-PLAN10
raw records preserved and compact records committed; DS-PLAN11 explicit budget
window and cross-arm setup/config checks implemented, launch path marked template.
