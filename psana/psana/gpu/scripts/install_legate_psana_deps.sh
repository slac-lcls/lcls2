#!/bin/bash
# =============================================================================
# install_legate_psana_deps.sh
#
# Installs the psana pure-Python dependencies into legate_env so that
# LegateDataSource (Python 3.12) can import psana.psexp.smdreader_manager,
# psana.psexp.legate_ds, and related modules without the Python 3.9/3.12
# split.
#
# Run once after creating legate_env.  Safe to re-run (conda skips
# already-installed packages).
#
# Context
# -------
# The legate_env was created with only the legate/cuPyNumeric/CuPy stack.
# psana's Python modules import several packages (amitypes, krtc, kafka-python,
# etc.) that ship in ps_20241122 but are absent from legate_env.  Most are
# pure-Python noarch packages from conda-forge or the lcls-ii channel;
# pykerberos is a compiled extension that conda-forge provides for Python 3.12.
#
# Package notes
# -------------
# amityping   -- conda package name; imports as `amitypes`.  From lcls-ii channel.
# krtc        -- LCLS Kerberos ticket helper.  Depends on pykerberos.
# pykerberos  -- C extension for Kerberos auth; conda-forge has a Python 3.12
#                wheel.  The ps_20241122 version is
#                Python 3.9 only, which is why it can't be copied directly.
# All others  -- noarch (pure Python) from conda-forge.
#
# Usage
# -----
#   source setup_legate_env.sh   # activate legate_env first (checkout root)
#   bash psana/psana/gpu/scripts/install_legate_psana_deps.sh
#
# Or without pre-activating:
#   bash psana/psana/gpu/scripts/install_legate_psana_deps.sh
# =============================================================================

set -e

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
LEGATE_ENV="${REPO}/legate_env"

if [ ! -d "${LEGATE_ENV}" ]; then
    echo "ERROR: legate_env not found at ${LEGATE_ENV}"
    echo "Create it first — see psana/psana/gpu/docs/legate.md"
    exit 1
fi

# ---------------------------------------------------------------------------
# Activate legate_env
# ---------------------------------------------------------------------------
source /sdf/group/lcls/ds/ana/sw/conda2-v4/inst/etc/profile.d/conda.sh
conda activate "${LEGATE_ENV}"

echo "============================================================"
echo "  install_legate_psana_deps.sh"
echo "============================================================"
echo "  legate_env: ${LEGATE_ENV}"
echo "  Python:     $(python --version)"
echo ""

# ---------------------------------------------------------------------------
# 1. psana Python deps from conda-forge and lcls-ii
#    --freeze-installed  — do not upgrade anything already in legate_env
#    --no-deps           — install only the listed packages (their deps are
#                         already satisfied by legate_env or will be pulled
#                         in by the packages themselves)
# ---------------------------------------------------------------------------
echo "Step 1: install psana Python deps (conda-forge + lcls-ii) ..."
conda install \
    -c conda-forge \
    -c lcls-ii \
    --freeze-installed \
    --no-deps \
    --yes \
    "amityping" \
    "bson" \
    "certifi" \
    "charset-normalizer" \
    "idna" \
    "kafka-python" \
    "krtc" \
    "mypy_extensions" \
    "prometheus_client" \
    "pykerberos" \
    "python-dateutil" \
    "requests" \
    "six" \
    "urllib3" \
    2>&1 | grep -E "^\s+(amityping|bson|certifi|charset|idna|kafka|krtc|mypy|prometheus|pykerberos|dateutil|requests|six|urllib3|INSTALLED|already|ERROR|error)" \
  || true     # grep exits 1 if no lines match; that is OK

echo ""

# ---------------------------------------------------------------------------
# 2. Additional Python deps installed via conda (not on conda-forge as
#    clean noarch packages or require version compatibility with legate_env)
# ---------------------------------------------------------------------------
echo "Step 2: install pyzmq and h5py via conda-forge ..."
# Use conda (not uv pip) so that h5py links against the same HDF5 version
# that conda built into legate_env.  uv pip installs a wheel built against
# a different HDF5 and causes "ValueError: Not a datatype" at import time.
conda install \
    -c conda-forge \
    --freeze-installed \
    --no-deps \
    --yes \
    "h5py" \
    "pyzmq" \
    2>&1 | grep -E "^\s+(h5py|pyzmq|INSTALLED|already|ERROR|error)" || true

echo ""

# ---------------------------------------------------------------------------
# 2b. kvikio — GPU Direct Storage bindings (rapidsai channel).
#     Requires both the Python wheel (kvikio) and the native library
#     (libkvikio).  Version is pinned to match legate/cuPyNumeric 26.06.
#     KVIKIO_COMPAT_MODE=1 is set at runtime so the CPU-fallback path is
#     used on Lustre/GPFS filesystems where cuFile is unavailable.
# ---------------------------------------------------------------------------
echo "Step 2b: install kvikio 26.06.00 (rapidsai) ..."
conda install \
    -c rapidsai \
    -c conda-forge \
    --freeze-installed \
    --yes \
    "kvikio=26.06.00" \
    "libkvikio=26.06.00" \
    2>&1 | grep -E "^\s+(kvikio|libkvikio|libcufile|rapids|INSTALLED|already|ERROR|error)" || true

echo ""

# ---------------------------------------------------------------------------
# 3. Smoke test: verify all key imports work under Python 3.12
# ---------------------------------------------------------------------------
echo "Step 3: smoke test imports ..."

PY312_SITE="${REPO}/install_py312/lib/python3.12/site-packages"
PY39_SITE="${REPO}/install/lib/python3.9/site-packages"

if [ -d "${PY312_SITE}/psana" ]; then
    PYPATH="${PY312_SITE}:${PY39_SITE}"
else
    PYPATH="${PY39_SITE}"
    echo "  WARNING: install_py312 not found — C extension imports will fail."
    echo "  Run build_py312.sh first, then re-run this script."
fi

python - <<PYEOF
import sys, os
os.environ.setdefault('PYTHONPATH', '')
sys.path = '${PYPATH}'.split(':') + sys.path

results = {}
tests = [
    # (module,             description)
    ('amitypes',                       'lcls-ii amityping package'),
    ('krtc',                           'Kerberos ticket (pykerberos py312)'),
    ('kafka',                          'kafka-python'),
    ('bson',                           'bson'),
    ('prometheus_client',              'Prometheus client'),
    ('kvikio',                         'GPU Direct Storage bindings (26.06)'),
    ('psana.psexp.smdreader_manager',  'SmdReaderManager (needs C exts)'),
    ('psana.psexp.legate_ds',          'LegateDataSource'),
    ('psana.psexp.legate_tasks',       'bd_task_b_index'),
]
all_ok = True
for mod, desc in tests:
    try:
        __import__(mod)
        loc = sys.modules[mod].__file__ if hasattr(sys.modules[mod], '__file__') else '(built-in)'
        short = loc.replace('${REPO}/', '').replace('${LEGATE_ENV}/', 'legate_env/')
        print(f'  OK   {mod.split(".")[-1]:26s}  {desc}')
    except ImportError as e:
        print(f'  FAIL {mod:40s}  -> {e}')
        all_ok = False

print()
if all_ok:
    print('  PASS — all imports OK under Python 3.12')
else:
    print('  FAIL — see above; run build_py312.sh if C extensions are missing')
    sys.exit(1)
PYEOF

SMOKE_RC=$?
echo ""

if [ ${SMOKE_RC} -eq 0 ]; then
    echo "============================================================"
    echo "  DONE — legate_env is ready for LegateDataSource"
    echo "============================================================"
    echo ""
    echo "Next steps (if not done yet):"
    echo "  1. Build psana C extensions for Python 3.12:"
    echo "     bash psana/psana/gpu/scripts/build_py312.sh"
    echo ""
    echo "  2. Activate the full environment:"
    echo "     source setup_legate_env.sh   (from the lcls2 checkout root)"
    echo ""
    echo "  3. Check it against MPI on the same data:"
    echo "     sbatch psana/psana/gpu/scripts/run_fly_bin_mpi_vs_legate.sh"
else
    echo "============================================================"
    echo "  FAIL — some imports failed (see above)"
    echo "============================================================"
    exit 1
fi
