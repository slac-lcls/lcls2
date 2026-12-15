# Plan review response

DS-PLAN-01 accepted. Preflight63261737 confirmed that injection after slot0 was
absorbed by KvikIO CPU-fallback waits during later reuse (B waits ~173-186ms,
background no longer pending at submit). Revised stress hook injects immediately
BEFORE _submit_gpu for ready slot1, AFTER _wait_gpu_read completed, so no read
wait intervenes. Both arms have the same process-local wrapper and independent
scratch owner. This is explicitly stress workload, distinct from observing
wrappers. Required companion background0 A/B keeps normal read behavior visible.
Any remaining default-stream copy interaction outside submit must be reported,
not credited as removal of the submit barrier. CUDA API correlation identifies
actual copy streams; report whether stream creation flags are captured.

DS-PLAN-02 accepted. Preflight measured ~34-57ms unperturbed read waits, and up to
206ms with the old background contamination. Freeze delay250ms/subbatch with
concurrent one-block-per-event launches, background500ms for the revised stress.
Inspect all8 steady submissions (seq4..11). B: zero host stream/event/device joins
inside pool.submit. Stress A: legacy join with remaining background duration.
Target compute overlap in4/4 steady within-batch pairs (4,5),(6,7),(8,9),(10,11),
for each B run; report count and mark inconclusive if unmet due I/O/other waits.
Classify all read/retirement waits and remaining free-slot stalls; no claim that
normal retirement or read completion is wait-free. Startup remains captured.

DS-PLAN-03 accepted. Both preflight arms have fixed57344 bytes, event cost
67200256 bytes (read33557176 + prepared33554760 + parser88320), capacity1410839413,
per-slot705419706. Thus672002560 <=705419706 <739202816 (10c <=target <11c).
Budget1.46GiB produces3x[10,10] in each60-event arm, no pressure trims.
New counters also count every admission pressure exception, including fill breaks.
Record setup fixed charges and per-slot read sizes; fail if later reads exceed
first-slot allocation (no replacement growth allowed). Full120-event validation
must repeat cost/split checks in both arms. Commit config.json and record its
hash in both arm outputs; compare setup capacities and ranges exactly.

DS-PLAN-04 accepted. Consumer immediately materializes each scalar via on_cpu,
retaining only timestamp/value Python ints. Wrap _destination to count new blocks,
reuse and fallback per submission; require no new blocks/fallback after seq4 and
nonzero steady reuse. Record cap from dsparms. Preflight peak8192bytes in both.

DS-PLAN-05 accepted. Final scripts live in scripts/issue308_datasource/. Original
synthetic files are unchanged. Common manifest/provenance helpers are imported
by file from sibling harness, never from an alternate psana source tree. Outputs
are sibling nsight-datasource/{preflight-01,profile-stress-01,profile-natural-01},
all fresh-only. Preflight's provisional source retained outside Git. Separate
launcher preserves repaired private local staging, copy failure retention and
fresh/dangling-path rejection. CPU reference, config/hash, plans/costs, arm
JSON/logs/reports, commands and summary belong to each run directory.

DS-PLAN-06: require exactly6 full20-event batches,12 ten-event submissions,
all120 Jungfrau events and exact ordered CPU timestamps/sums; no exceptions are
silently accepted. CPU reference is a separate B-installed process outside nsys.
Position-weighted checksum deferred: full-image sum is explicitly not pixel-
exact validation and data ordering within images is not changed by this fix.

DS-PLAN-07: preflight oneGPU/eightCPU/fivemin premium job completed successfully;
use separate five-minute stress and natural jobs to keep runtime bounded.
Check selected account before submissions. No blanket longer allocation.

DS-PLAN-08: same sealed manifest/import/native-map checks, clean subprocess env,
arm module set/hash parity, revision/barrier checks; record kvikio version/path.
The native checker already enumerates all installed extensions and framework
shared libraries, including DataSource additions. Negative checks use the same
helpers with mismatched native/install and Python bytes; repeat on new harness.
