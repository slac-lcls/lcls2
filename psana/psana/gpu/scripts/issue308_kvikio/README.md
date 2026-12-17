# Issue 308: matched SDF B/C fallback-copy experiment

Decision (2026-12-17): retain stock KvikIO. C is a completed experiment, not an
adopted dependency or the normal runtime configuration. The scripts, patch and
reports below preserve the investigation; their commands explicitly opt into
reproducing that experiment. Current refill/submission/retirement order is retained.

C changes KvikIO 24.08.02's private fallback-copy stream to nonblocking.
It preserves copy completion, read futures and psana slot/consumer retirement.
The isolated package also changes the shared fallback-write stream; callers must
complete producers explicitly. It is not installed into a shared environment.

Existing inspectable reports (absolute paths):

```text
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/profile-01/stress/C.nsys-rep
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/profile-01/stress/B.nsys-rep
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/profile-01/natural/C.nsys-rep
```

See `validation/issue308-kvikio/validation.md` in the checkout for time points,
correctness evidence, remaining waits and limitations. The existing DataSource
probe is reused unchanged; `probe.py` adds nonblocking read/background queries
and actual dependency provenance. `micro.py` tests explicit buffer ownership;
`device_failures.py` exercises real read draining. The one-line source patch is
`nonblocking-copy.patch`; `build_dependency.py` rebuilds both matched packages.
Full build commands/hashes are in the attempt's `dependency/build.json`.

To rerun on SDF using the existing validated build, choose a NEW output path:

```bash
export ISSUE308_ROOT=/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01
export ISSUE308_SCRIPTS=/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/implementation/psana/psana/gpu/scripts/issue308_kvikio
export ISSUE308_OUTPUT="$ISSUE308_ROOT/profile-02"
sbatch --output="$ISSUE308_ROOT/logs/profile-02-%j.log" "$ISSUE308_SCRIPTS/run.sbatch"
```

The runner uses lcls:data / normal, one A100, stages Nsight on node-local temporary
storage, and copies reports to shared scratch on exit. Never reuse an output
directory. For device failure checks use `run_checks.sbatch` with its own new output.
For an isolated interactive process, set ISSUE308_ROOT, set ISSUE308_ARM=C (or B),
and source the absolute `env.sh` path above inside an allocation. No global edits.

Offline acceptance (no GPU):

```bash
/sdf/group/lcls/ds/ana/sw/conda2/inst/envs/ps_20241122/bin/python \
  /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/implementation/psana/psana/gpu/scripts/issue308_kvikio/analyze.py \
  /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/profile-01 \
  --output /tmp/issue308-C-acceptance.json
```

Run checks with assertions enabled (no Python `-O`). Local B already includes the
earlier psana EventPool fix; B/C differ only in the isolated KvikIO build/version.
