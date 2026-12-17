#!/bin/bash
# Source with ISSUE308_ROOT set to the new attempt and ISSUE308_ARM=B or C.
: "${ISSUE308_ROOT:?}" "${ISSUE308_ARM:?}"
case "$ISSUE308_ARM" in B|C) ;; *) return 2;; esac
source /sdf/group/lcls/ds/ana/sw/conda2-v4/inst/etc/profile.d/conda.sh
conda activate /sdf/group/lcls/ds/ana/sw/conda2/inst/envs/ps_20241122
export CUDA_PATH=/sdf/scratch/users/m/monarin/gpu-validation/pr143-alignment/20261002-cuda126/toolkit
export CUDA_HOME="$CUDA_PATH"
export PATH="$CONDA_PREFIX/bin:$CUDA_PATH/bin:/sdf/group/lcls/ds/tools/nsight-2025.3.1/bin:/opt/slurm/slurm-curr/bin:/usr/bin:/bin"
export PYTHONPATH="$ISSUE308_ROOT/dependency/$ISSUE308_ARM"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_PATH/lib64:/sdf/home/m/monarin/.local/lib/python3.9/site-packages/nvidia/cuda_nvrtc/lib:/sdf/home/m/monarin/.local/lib/python3.9/site-packages/nvidia/cuda_runtime/lib"
source "$ISSUE308_ROOT/psana/install_psana/activate.sh"
export ISSUE308_DEPENDENCY_MANIFEST="$ISSUE308_ROOT/dependency/build.json"
export PS_PARALLEL=none KVIKIO_COMPAT_MODE=ON KVIKIO_NTHREADS=1 KVIKIO_TASK_SIZE=4194304
export CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=0 CUDA_LAUNCH_BLOCKING=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export SIT_PSDM_DATA=/sdf/data/lcls/ds
unset LD_PRELOAD PYTHONNOUSERSITE
