#!/bin/bash
# setup_legate_env.sh — activate legate_env and expose lcls2 install tree.
#
# Usage:
#   source setup_legate_env.sh        # from the lcls2 checkout root
#
# After sourcing:
#   - legate_env (Python 3.12, cuPyNumeric 26.06.01, legate-profiler 26.06.01) is active
#   - PYTHONPATH points to <checkout>/install_py312/lib/python3.12/site-packages
#   - `legate` and `legate_prof` commands are on PATH
#   - CUDA_ROOT is set if /usr/local/cuda exists

RELDIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-${(%):-%x}}")")" && pwd)"
LEGATE_ENV="${RELDIR}/legate_env"

# Activate the conda base so `conda activate` works
source /sdf/group/lcls/ds/ana/sw/conda2-v4/inst/etc/profile.d/conda.sh

conda activate "${LEGATE_ENV}"

# Prefer the Python 3.12 install tree (built with build_py312.sh under legate_env).
# Falls back to the Python 3.9 pure-Python modules for anything not yet rebuilt.
PY312_SITE="${RELDIR}/install_py312/lib/python3.12/site-packages"
PY39_SITE="${RELDIR}/install/lib/python3.9/site-packages"

if [ -d "${PY312_SITE}/psana" ]; then
    export PYTHONPATH="${PY312_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
else
    export PYTHONPATH="${PY39_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
    echo "WARNING: install_py312 not found — using Python 3.9 pure-Python fallback."
    echo "         Run: bash psana/psana/gpu/scripts/build_py312.sh"
fi

export CUDA_ROOT=/usr/local/cuda
if [ -h "${CUDA_ROOT}" ]; then
    export PATH="${CUDA_ROOT}/bin${PATH:+:${PATH}}"
    export LD_LIBRARY_PATH="${CUDA_ROOT}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

echo "legate_env active: Python $(python --version 2>&1 | awk '{print $2}')"
# Version from package metadata, NOT `import cupynumeric`: that import starts
# a full Legate runtime with default resources, which on a GPU node grabbed
# ~200 GB of host memory and was OOM-killed inside the Slurm allocation -- the
# one oom_kill every Legate job reported (job 48469815 diagnostic).
echo "cuPyNumeric: $(python -c 'import importlib.metadata as m; print(next((m.version(d) for d in ("cupynumeric", "nvidia-cupynumeric") if m.distribution(d)), "?"))' 2>/dev/null || echo unknown)"
echo "legate-profiler: $(legate_prof --version 2>/dev/null || echo 'not found')"
echo "PYTHONPATH: ${PYTHONPATH}"
# psana C extensions in install_py312/ (Python 3.12, legate_env).
# Profiling: legate --profile generates legate_0.prof, view with:
#   legate_prof view /path/to/profile_dir/legate_0.prof
