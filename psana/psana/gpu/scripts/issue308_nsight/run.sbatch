#!/bin/bash
#SBATCH -A lcls_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:05:00
#SBATCH -J gpu308-nsys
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
export TMPDIR="${ISSUE308_OUTPUT}.tmp"
export CUPY_CACHE_DIR="$TMPDIR/cupy"
mkdir -p "$CUPY_CACHE_DIR"
nsys --version
srun --ntasks=1 --cpu-bind=cores python -u \
  psana/psana/gpu/scripts/issue308_nsight/compare.py \
  --builds "$ISSUE308_BUILDS" --output "$ISSUE308_OUTPUT" "$@"
