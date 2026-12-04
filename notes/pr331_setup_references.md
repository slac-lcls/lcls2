# PR331 setup-script references

All five references flagged in Seema's setup-script review now use
`setup_env_ana.sh`: the GPU test README, `run_performance_benchmark.sh`,
`run_mpi_perf_compare.sh`, `submit_mpi_perf_compare.sh`, and
`submit_1000evt_sweep.sh`.

The three MPI wrappers no longer suppress or ignore setup failures. They run
with `set -e`, source setup as a standalone command, then select Python using
`command -v python3`. A failed activation stops before `srun`, even if a later
command in the setup script would otherwise return success. The two batch
wrappers locate the checkout using `PSANA_REPO_ROOT`, then `SLURM_SUBMIT_DIR`,
then their own script location for direct execution. Submit from the checkout
root or set an absolute `PSANA_REPO_ROOT` when submitting elsewhere. The direct
MPI wrapper also accepts that override and uses it for both setup and workload.
The single-process benchmark wrapper now preserves setup diagnostics.

Example: submitting a Slurm copy from another directory with
`PSANA_REPO_ROOT=/path/to/lcls2` selects that checkout's setup and benchmark;
the benchmark runs with Python found after activation. Missing or failing setup
stops the wrapper instead of running against an inherited environment.

The existing environment change is retained: `setup_env_ana.sh` uses the
`conda2-v6` root rather than the deleted script's `conda2-v4` root, and discovers
pip CUDA libraries. It does not add `/usr/local/cuda/bin` or
`/usr/local/cuda/lib64` as the deleted script did. This correction does not
establish system-toolkit-only or broader site portability.

Validation: shell syntax and whitespace checks passed. Fourteen isolated shell
checks passed across the three MPI wrappers: direct execution, explicit
checkout overrides (including paths with spaces), simulated Slurm copies,
missing setup, and failed activation. Stand-ins for `srun` and Python confirmed
that successful launches select the requested checkout and activated Python,
and that setup failures never launch a workload. No GPU jobs were submitted;
benchmark workloads and performance were not requalified. MPI runtime cleanup
code and its previously reviewed tests are unchanged by this follow-up.
