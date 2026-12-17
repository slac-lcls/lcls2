#!/bin/bash
# Source only in this task's test processes; preserve the sealed Nsight install.
export ISSUE308_TEST_ROOT=/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/correctness-20261217-01
export ISSUE308_TEST_SOURCE="$ISSUE308_TEST_ROOT/source"
export ISSUE308_INSTALL=/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/kvikio-c-01/psana/install_psana
export CONDA_PREFIX=/sdf/group/lcls/ds/ana/sw/conda2/inst/envs/ps_20241122
export CUDA_PATH=/sdf/scratch/users/m/monarin/gpu-validation/pr143-alignment/20261002-cuda126/toolkit
export CUDA_HOME="$CUDA_PATH"
export PATH="$CONDA_PREFIX/bin:$CUDA_PATH/bin:/opt/slurm/slurm-curr/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_PATH/lib64:/sdf/home/m/monarin/.local/lib/python3.9/site-packages/nvidia/cuda_nvrtc/lib:/sdf/home/m/monarin/.local/lib/python3.9/site-packages/nvidia/cuda_runtime/lib"
export PYTHONPATH="$ISSUE308_TEST_ROOT/harness/overlay"
source "$ISSUE308_INSTALL/activate.sh"
export PSANA_GPU_TEST_PREFIX="$ISSUE308_INSTALL"
export PS_PARALLEL=mpi PS_EB_NODES=1 PS_SRV_NODES=0
export KVIKIO_COMPAT_MODE=ON KVIKIO_NTHREADS=1 KVIKIO_TASK_SIZE=4194304
export CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=0 CUDA_LAUNCH_BLOCKING=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export SIT_PSDM_DATA=/sdf/data/lcls/ds
export PSANA_GPU_TEST_EXP=mfx100848724 PSANA_GPU_TEST_RUN=51
export PSANA_GPU_TEST_DIR=/sdf/data/lcls/ds/prj/public01/xtc
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_hwloc_default_binding_policy=none
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp
unset LD_PRELOAD PYTHONNOUSERSITE PYTHONHOME
