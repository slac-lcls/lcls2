#!/bin/bash
#SBATCH -A lcls_g
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:10:00
#SBATCH -J gpu308-stream
#SBATCH -o /global/u2/m/monarin/lcls2_worktree/features/psana2-gpu/notes/issue308_stage1_20261214/stage3/device-%j.log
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
export TMPDIR="$PWD/../stage3/tmp"
export CUPY_CACHE_DIR="$TMPDIR/cupy"
export OMP_NUM_THREADS=1
python -u - <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import cupy as cp
repo = Path.cwd()
manifest = {}
for relative in ('gpu_stream.py', 'gpu_producer.py', 'gpu_d2h.py', 'gpu_detector.py',
                 'gpu_task.py', 'gpudgram/batch.py', 'scripts/bulk_phase_timing.py'):
    source = repo / 'psana/psana/gpu' / relative
    installed = repo / 'install_psana/lib/python3.9/site-packages/psana/gpu' / relative
    committed = subprocess.check_output(['git', 'show', 'HEAD:psana/psana/gpu/' + relative])
    assert source.read_bytes() == installed.read_bytes() == committed, relative
    manifest[relative] = hashlib.sha256(committed).hexdigest()
print('source/install/Git identity:', json.dumps(manifest, sort_keys=True))
print('CuPy', cp.__version__, 'runtime', cp.cuda.runtime.runtimeGetVersion())
print('GPU', cp.cuda.runtime.getDeviceProperties(0)['name'])
PY
python -u validation/issue308-stage1/run_installed_tests.py -q -s -m gpu \
 psana/psana/tests/gpu/integration/test_gpu_concurrent_admission_device.py \
 psana/psana/tests/gpu/integration/test_gpu_producer_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_batch_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_device.py \
 psana/psana/tests/gpu/integration/test_batched_gather.py \
 psana/psana/tests/gpu/integration/test_gpu_d2h_device.py \
 psana/psana/tests/gpu/integration/test_gpu_group_schedule_device.py \
 psana/psana/tests/gpu/integration/test_gpu_group_ownership_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_lifecycle_device.py \
 psana/psana/tests/gpu/integration/test_gpu_steps_device.py \
 psana/psana/tests/gpu/integration/test_gpu_task_worker_device.py
