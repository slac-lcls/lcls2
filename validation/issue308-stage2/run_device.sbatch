#!/bin/bash
#SBATCH -A lcls_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:10:00
#SBATCH -J gpu308-admission
#SBATCH -o /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/stage2/device-%j.log
set -euo pipefail
cd /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/implementation
date -u
hostname
git rev-parse HEAD
git status --short
export PATH="/global/u2/m/monarin/.conda-envs/psana-build/bin:$PATH"
export MPICH_GPU_SUPPORT_ENABLED=0
module swap cudatoolkit cudatoolkit/12.9
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="/global/u2/m/monarin/.conda-envs/psana-build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ISSUE308_SOURCE="$PWD"
export PS_PARALLEL=mpi
export TMPDIR="$PWD/../stage2/tmp"
export CUPY_CACHE_DIR="$TMPDIR/cupy"
export OMP_NUM_THREADS=1
python -u - <<'PY'
import cupy as cp
print('CuPy', cp.__version__, 'runtime', cp.cuda.runtime.runtimeGetVersion())
print('GPU', cp.cuda.runtime.getDeviceProperties(0)['name'])
PY
python -u validation/issue308-stage1/run_installed_tests.py -q -s -m gpu \
 psana/psana/tests/gpu/integration/test_gpu_concurrent_admission_device.py \
 psana/psana/tests/gpu/integration/test_gpu_admission_device.py \
 psana/psana/tests/gpu/integration/test_gpu_group_schedule_device.py \
 psana/psana/tests/gpu/integration/test_gpu_group_ownership_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_lifecycle_device.py \
 psana/psana/tests/gpu/integration/test_gpu_steps_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_worker_device.py
