# Implementation review response

Round 1 blocked only on missing compute acceptance evidence while job was running.

- NSR-6 fixed: job 63259487 completed 0:0 in 1m52s. Acceptance JSON records
  nonzero persistent A/B reports, hashes, both correctness flags, profile version,
  and absence of interprocess/importer/copy errors in both arm logs and Slurm log.
  summary.json proves final verify_cases completed. Job log and sacct retained.
- NSI-1 deferred: early failure can leave a fresh empty destination. Existing
  README requires a new output path for each retry; preserving it is acceptable.
- NSI-2 deferred: cleanup failure fails the job, which surfaces incomplete cleanup.
  Runner failures still return nonzero. No operational failure observed.
- NSI-3 fixed: realpath -ms normalizes the absolute path without resolving symlinks,
  so mkdir rejects a dangling output symlink as intended. Actual launcher negative
  check passed; target was not created. This one-flag path-handling change follows
  the successful GPU run. GPU/profiling logic is unchanged; no repeat allocation
  is warranted solely for it. Shell syntax and diff whitespace checks pass.

Both reports are ready. No timeline or overlap claim; user-authorized SDF fallback
was unnecessary because Nsight worked after staging locally.
