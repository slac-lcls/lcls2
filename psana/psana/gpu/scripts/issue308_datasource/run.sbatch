#!/bin/bash
#SBATCH -A lcls_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:05:00
#SBATCH -J gpu308-ds-nsys
set -euo pipefail
: "${ISSUE308_REPO:?Export the implementation checkout path before sbatch}"
: "${ISSUE308_BUILDS:?Export the directory created by build_pair.sh}"
: "${ISSUE308_OUTPUT:?Export a new output directory before sbatch}"
cd "$ISSUE308_REPO"
export PATH="/global/u2/m/monarin/.conda-envs/psana-build/bin:$PATH"
module swap cudatoolkit cudatoolkit/12.9
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="/global/u2/m/monarin/.conda-envs/psana-build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPICH_GPU_SUPPORT_ENABLED=0 PS_PARALLEL=none OMP_NUM_THREADS=1
# Nsight needs shared mmap for IPC and report conversion. Compute-node /global
# does not support these operations; stage locally, then copy ordinary files.
report_output=$(realpath -ms -- "$ISSUE308_OUTPUT")
mkdir -p -- "$(dirname -- "$report_output")"
mkdir -- "$report_output"  # Reject an existing destination, including symlinks.
nsys_tmp=$(mktemp -d "/tmp/gpu308-nsys.${SLURM_JOB_ID:-local}.XXXXXX")
finish() {
  local status=$?
  trap - EXIT
  if [[ -d "$nsys_tmp/reports" ]]; then
    if ! cp -a -- "$nsys_tmp/reports/." "$report_output/"; then
      printf 'Report copy failed; local artifacts retained at %s\n' "$nsys_tmp" >&2
      exit 1
    fi
  fi
  if [[ -n "$nsys_tmp" && "$nsys_tmp" == /tmp/gpu308-nsys.* ]]; then
    rm -rf -- "$nsys_tmp"
  fi
  exit "$status"
}
trap finish EXIT
export TMPDIR="$nsys_tmp"
export CUPY_CACHE_DIR="$TMPDIR/cupy"
mkdir -p "$CUPY_CACHE_DIR"
printf 'Job=%s Host=%s\nTMPDIR=%s\nCUPY_CACHE_DIR=%s\nReports=%s\n' \
  "${SLURM_JOB_ID:-local}" "$(hostname)" "$TMPDIR" "$CUPY_CACHE_DIR" "$report_output"
nsys --version
srun --ntasks=1 --cpu-bind=cores python -u \
  psana/psana/gpu/scripts/issue308_datasource/compare.py \
  --builds "$ISSUE308_BUILDS" --output "$nsys_tmp/reports" "$@"
