#!/bin/bash
#SBATCH --account=lcls:data
#SBATCH --qos=normal
#SBATCH --partition=ampere
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --job-name=issue308-C-errors
set -eo pipefail
: "${ISSUE308_ROOT:?}" "${ISSUE308_SCRIPTS:?}" "${ISSUE308_OUTPUT:?}"
mkdir "$ISSUE308_OUTPUT"
export TMPDIR="$ISSUE308_OUTPUT"
for arm in B C; do
    export ISSUE308_ARM="$arm"
    source "$ISSUE308_SCRIPTS/env.sh"
    python "$ISSUE308_SCRIPTS/device_failures.py" --output "$ISSUE308_OUTPUT/$arm.json" > "$ISSUE308_OUTPUT/$arm.log" 2>&1
done
