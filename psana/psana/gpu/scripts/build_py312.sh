#!/bin/bash
# build_py312.sh — Build psana C extensions for Python 3.12 (legate_env).
#
# Usage (from the lcls2 checkout root):
#   bash psana/psana/gpu/scripts/build_py312.sh [--clean]
#
# What it does:
#   1. Activates legate_env (Python 3.12 + meson/cython/ninja/uv).
#   2. Runs meson setup + compile + install into <checkout>/install_py312/.
#   3. The install tree is automatically picked up by setup_legate_env.sh.
#
# Why separate from build_all.sh:
#   - build_all.sh uses the active conda env for both Python and libraries.
#   - For Python 3.12 we need Python from legate_env but system libraries
#     (libcurl, rapidjson, hdf5, etc.) from ps_20241122.
#   - -Dconda_prefix points at ps_20241122 for headers/libs; the Python
#     interpreter comes from the active env (legate_env).
#
# After this build, `source setup_legate_env.sh` will use install_py312/
# and LegateDataSource can call SmdReaderManager/DgramManager directly
# under Python 3.12 — no more Python 3.9/3.12 version split.
#
# Requirements:
#   - legate_env must have meson, cython, ninja, uv installed:
#       source setup_legate_env.sh    # from the lcls2 checkout root
#       pip install meson ninja cython uv
#   - ps_20241122 must be accessible at PSANA_ENV path below.

set -e

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
LEGATE_ENV="${REPO}/legate_env"
BUILDDIR="${REPO}/builddir_py312"
INSTDIR="${REPO}/install_py312"
PSANA_ENV="${PSANA_ENV:-/sdf/group/lcls/ds/ana/sw/conda2/inst/envs/ps_20241122}"
JOBS="${JOBS:-8}"

# ---------------------------------------------------------------------------
# Parse flags
# ---------------------------------------------------------------------------
force_clean=0
for arg in "$@"; do
    case "$arg" in
        --clean|-f) force_clean=1 ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Activate legate_env (Python 3.12 + build tools)
# ---------------------------------------------------------------------------
source /sdf/group/lcls/ds/ana/sw/conda2-v4/inst/etc/profile.d/conda.sh
conda activate "${LEGATE_ENV}"

python_version=$(python --version 2>&1)
echo "Python: ${python_version}"
echo "meson:  $(meson --version)"
echo "cython: $(cython --version 2>&1 | head -1)"
echo "PSANA_ENV: ${PSANA_ENV}"
echo "INSTDIR:   ${INSTDIR}"

if [ ! -d "${PSANA_ENV}" ]; then
    echo "ERROR: PSANA_ENV not found: ${PSANA_ENV}"
    echo "       Set PSANA_ENV=<path to ps_20241122 or equivalent conda env>"
    exit 1
fi

# ---------------------------------------------------------------------------
# Install psana pure-Python deps into legate_env (idempotent — safe to re-run)
# This makes LegateDataSource importable under Python 3.12 without the
# manual copy workaround.  See install_legate_psana_deps.sh for details.
# ---------------------------------------------------------------------------
DEPS_SCRIPT="${REPO}/psana/psana/gpu/scripts/install_legate_psana_deps.sh"
if [ -f "${DEPS_SCRIPT}" ]; then
    echo ""
    echo "=== install psana Python deps ==="
    # The deps script ends with an import check of psana modules, which cannot
    # pass until THIS build has produced install_py312 (and, on a fresh branch,
    # before the Legate modules exist).  The deps themselves are installed by
    # then, so report the check but do not abort the build on it.
    bash "${DEPS_SCRIPT}" || echo "  (deps import check failed — expected before first build; continuing)"
fi

# ---------------------------------------------------------------------------
# Library search paths from psana env
# ---------------------------------------------------------------------------
export LIBRARY_PATH="${PSANA_ENV}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export PKG_CONFIG_PATH="${PSANA_ENV}/lib/pkgconfig:${PSANA_ENV}/share/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export AR=gcc-ar

# CUDA setup
export CUDA_ROOT=/usr/local/cuda
if [ -h "${CUDA_ROOT}" ]; then
    export PATH="${CUDA_ROOT}/bin${PATH:+:${PATH}}"
    export LD_LIBRARY_PATH="${CUDA_ROOT}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# ---------------------------------------------------------------------------
# Clean if requested
# ---------------------------------------------------------------------------
if [ "${force_clean}" -eq 1 ]; then
    echo "Cleaning ${BUILDDIR} and ${INSTDIR} ..."
    rm -rf "${BUILDDIR}" "${INSTDIR}"
fi

# ---------------------------------------------------------------------------
# Meson setup (only if builddir doesn't exist)
# ---------------------------------------------------------------------------
OPTIONS="-Dconda_prefix=${PSANA_ENV} \
         -Dprefix=${INSTDIR} \
         -Depics_base=${EPICS_BASE:-/tmp/fake_epics} \
         -Depics_host_arch=${EPICS_HOST_ARCH:-linux-x86_64} \
         -Dpython.bytecompile=-1 \
         -Dbuildtype=debugoptimized \
         -Dbuild_daq=false"

if [ ! -d "${BUILDDIR}" ]; then
    echo "=== meson setup ==="
    meson setup "${BUILDDIR}" ${OPTIONS}
fi

# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------
echo "=== meson compile (j=${JOBS}) ==="
meson compile -C "${BUILDDIR}" -j"${JOBS}"

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
echo "=== meson install ==="
meson install --only-changed --no-rebuild --quiet -C "${BUILDDIR}"

# ---------------------------------------------------------------------------
# Install pure-Python psana packages via uv pip
# ---------------------------------------------------------------------------
echo "=== uv pip install ==="
cd "${REPO}"
# legate_env may not ship uv; fall back to the psana env's binary, pinned to
# legate_env's interpreter so the install is still a Python 3.12 one.
UV="$(command -v uv || echo "${PSANA_ENV}/bin/uv")"
"${UV}" pip install . --python "$(command -v python)" \
    --no-compile \
    --no-deps \
    --no-build-isolation \
    --prefix="${INSTDIR}" \
    --config-settings setup-args="${OPTIONS}" \
    --config-settings compile-args="-j${JOBS}" \
    --config-settings install-args="--only-changed --no-rebuild"

# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
echo ""
echo "=== smoke test ==="
PYTHONPATH="${INSTDIR}/lib/python3.12/site-packages" python3 - <<'PYEOF'
import sys
print(f"Python {sys.version.split()[0]}")
exts = ['psana.dgram', 'psana.smdreader', 'psana.eventbuilder',
        'psana.dgramlite', 'psana.container', 'psana.parallelreader']
ok, fail = [], []
for mod in exts:
    try:
        __import__(mod)
        ok.append(mod.split('.')[-1])
    except Exception as e:
        fail.append(f'{mod}: {e}')
print(f"  C extensions OK: {ok}")
if fail:
    print(f"  FAILED: {fail}")
    sys.exit(1)

# Check DataSource is importable
try:
    import psana
    print(f"  psana OK: {psana.__file__}")
except Exception as e:
    print(f"  psana import failed: {e}")
    sys.exit(1)

print("  PASS")
PYEOF

echo ""
echo "Done. Python 3.12 install at: ${INSTDIR}"
echo "setup_legate_env.sh will now use this tree automatically."
