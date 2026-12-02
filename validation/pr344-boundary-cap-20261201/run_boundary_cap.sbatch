#!/bin/bash
# PR #344 R1: max_events landing exactly on a step boundary, on an A100.
# The case stateful_run77_capped.py refuses, and the one the cutoff rule
# is decided by. Also the determinism check: varying the stream count varies
# retirement timing, and the step flags must not move.
#SBATCH --account=lcls:prjdat21
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=pr344-boundary
#SBATCH --output=/sdf/scratch/users/s/seema/lcls-step/pr344-boundary-%j.log
set -o pipefail
cd /sdf/scratch/users/s/seema/lcls-step
for f in $(git diff --name-only origin/features/psana2-gpu -- psana/psana | grep -v '/tests/' | sed 's|^psana/||'); do
  d=install/lib/python3.9/site-packages/$f
  [ -f "psana/$f" ] && { [ -e "$d" ] && cmp -s "psana/$f" "$d" || cp "psana/$f" "$d"; }
done
source ./setup_env.sh >/dev/null 2>&1
S=validation/pr344-boundary-cap-20261201/stateful_run77_boundary_cap.py
echo "=== node $(hostname) $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader
echo "=== $(git rev-parse --short HEAD) + working tree ==="

run () {   # cap streams
  echo; echo "########## cap=$1 streams=$2 ##########"
  PS_PARALLEL=none PS_CAP=$1 PS_STREAMS=$2 timeout 10m \
    python3 -u $S 2>&1 | grep -E "BOUNDARY77|Traceback|Error" | tail -14
  echo "CAP${1}_S${2}_EXIT=${PIPESTATUS[0]}"
}

# Boundary of step 1 and of step 2, each at two stream counts. Same data and
# same cap: the step flags must agree across stream counts.
run 1000 2
run 1000 1
run 2000 2
run 2000 1

echo; echo "=== done $(date) ==="
