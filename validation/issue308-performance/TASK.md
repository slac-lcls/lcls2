# Receiving Perlmutter task: issue308 performance regression

Continue the authorized lcls2 issue308 performance work. Start with `plan.md`
and its independent review/status files in this transfer directory. Do not
reconstruct the rejected experimental C change as the production fix.

Expected transfer directory:

```text
/pscratch/sd/m/monarin/agent-work/lcls2/issue308-performance-20261217/transfer
```

Verify `SHA256SUMS`, then run `bash bootstrap.sh` once. It imports the incremental
bundle into the existing canonical repo and adds new detached source/toolkit
worktrees under shared scratch; it does not check out or modify the canonical
working tree. Canonical untracked `.xx.swp`, `test_mfx.py`, `tmp/`, and `xx` were
observed and must remain untouched. Baseline object availability was verified.
Bootstrap adds objects/FETCH_HEAD and two worktree registrations to canonical
`.git`; it changes no named branch refs or canonical checkout. Detached worktree
HEADs retain the imported candidate/toolkit objects.

Use isolated A/B builds via H's `prepare_runtime.py`; don't reuse old installed
runtime bytes or mutate active dependency environments. Pin stock KvikIO26.10,
matching Python/CuPy/CUDA/Cray MPI. Verify the actual current environment; the
existing `/global/homes/m/monarin/.conda-envs/psana-build/bin/python` is a candidate,
not a qualification receipt. Read personal psana-perlmutter and scratch skills.

Useful verified-existing paths (read-only reuse candidates):

```text
/pscratch/sd/m/monarin/psana2-gpu/datasets/mfx100848724-r0051-pr-regression-20261117-attempt02
/pscratch/sd/m/monarin/agent-work/lcls2/gpu-master-sync-20261119-attempt02
/global/homes/m/monarin/lcls2
```

The earlier private data copy is large; inspect its manifest/completion receipt
and revalidate it on compute instead of making another copy unnecessarily.
No full hashes/benchmarks on login. Existing PR331 captures document historical
Python3.11/KvikIO26.10/CUDA environment choices but do not qualify current H/A/B.

Scope and permissions:

- User accepted the known live-transfer and calibration-cache CPU test failures
  and authorized performance tests, plus this Perlmutter fallback transfer.
- All GPU2055, CPU471, byhand9 tests and 100-event two-GPU smoke evidence is
  preserved in `correctness-evidence.tar.gz`; five existing skips are explicit.
  No new source change is needed to reproduce that acceptance scope.
  The archive is a byte-identical renamed copy of SDF's
  `issue308-correctness-20261217.tar.gz`, SHA256
  `32bb54853032dc66978d5c7f6d34a7224a1baf66a11a75634042191d251c6e45`.
  After extraction its individual logs/results can be checked against
  `results.json`'s `evidence_sha256` map; paths are relative to the original
  correctness artifact root. This archive predates the user's exception and
  performance plan; the current transfer plan/status supply that later decision.
- Keep FIFO read collection/submission/refill/retirement/publication; stock
  KvikIO only. Do not activate `issue308_kvikio` dependency C.
- Continue the previously authorized independent Claude review loop for any
  necessary shared-toolkit implementation changes and for measured conclusions.
  Review evidence is not permission to alter the scientific workload silently.
- Use lcls_g/premium, check Iris balances before jobs, keep everything on shared
  scratch except compact durable records. No new external publication/message.
- No performance job was submitted by the sending task. The SDF Ampere job ID
  from `--test-only` is only an estimate, not a running/queued campaign.

Next steps: bootstrap/verify identities; inspect A/B native observer compatibility;
build/capture matching runtimes; qualify private data, placement/cleanup, native
work and component/overhead observations; freeze honest profile receipts; execute
the reviewed one-stream A/A then A/B. Extend/review the common toolkit separately
for two-stream split/non-split coverage before claiming issue308 concurrency
performance acceptance. Keep all failed cohorts and report limits explicitly.

Final reply should distinguish preparation, qualification and measured performance.
Return exact SHAs/jobs, per-cell sample/order tables and 95% intervals, component
statuses, accepted exceptions, evidence locations and independent review verdict.
