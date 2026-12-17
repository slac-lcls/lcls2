#!/bin/bash
#SBATCH --account=lcls:data
#SBATCH --qos=normal
#SBATCH --partition=milano
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=issue308-byhand
set -euo pipefail
source /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/correctness-20261217-01/harness/env.sh
receipt="$ISSUE308_TEST_ROOT/job-${SLURM_JOB_ID:?}"
mkdir "$receipt"
export TMPDIR="$(mktemp -d /lscratch/monarin-i308-XXXXXXXX)"
export XDG_CACHE_HOME="$TMPDIR/cache" CUPY_CACHE_DIR="$TMPDIR/cupy"
printf '%s\n' "$TMPDIR" > "$receipt/temporary-path.txt"
hostname > "$receipt/host.txt"
cd "$ISSUE308_TEST_SOURCE"
git rev-parse HEAD > "$receipt/revision.txt"
timeout --kill-after=20s 8m python -m pytest -v -rs -p no:cacheprovider -o addopts= -o faulthandler_timeout=180 psana/psana/tests/byhand_* --basetemp="$TMPDIR/byhand" --junitxml="$receipt/byhand.xml" > "$receipt/byhand.log" 2>&1
