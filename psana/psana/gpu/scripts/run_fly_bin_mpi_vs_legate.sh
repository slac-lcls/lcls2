#!/bin/bash
# =============================================================================
# run_fly_bin_mpi_vs_legate.sh — bursty FlyBinCube, MPI (2 BD) vs Legate
# (2 ranks), same node, same staged r77 copy, cache state verified per sample.
#
# For cache_slots in CACHE_LIST, cache in warm/cold, 2 repetitions in
# alternating order: one MPI and one Legate run, each validated exactly
# against the CPU reference (FLY_BIN_PASS) and timed (FLY_RATE: total events
# / slowest worker, after WARMUP events per worker).
#
#   sbatch psana/psana/gpu/scripts/run_fly_bin_mpi_vs_legate.sh [events] [bins]
# =============================================================================
#SBATCH -p ampere
#SBATCH -A lcls:prjdat21
#SBATCH -N 1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -o psana/psana/tests/gpu/fly_bin_mpi_vs_legate_%j.out
#SBATCH -J fly_mpi_legate

# Under sbatch this script is read from the submit directory, so resolve the
# checkout from the script's own path and keep SLURM_SUBMIT_DIR only as a hint.
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
REPO="${SLURM_SUBMIT_DIR:-${REPO}}"
EVENTS="${1:-2000}"
BINS="${2:-8}"
BS="${BATCH_SIZE:-20}"
SCRIPTS="${REPO}/psana/psana/gpu/scripts"
V="${SCRIPTS}/fly_bin_validate.py"
STAGE="/lscratch/${USER}/r77-${SLURM_JOB_ID:-$$}"
TMP="${TMPDIR:-/tmp}/fly_cmp_${SLURM_JOB_ID:-$$}"
BURST_NS=$(( ${BURST_EVENTS:-30} * 8388611 ))
export STAGE_RUN=mfx100852324-r0077
export PSANA_CALIB_SSL_NOVERIFY=1 KVIKIO_COMPAT_MODE=1 KVIKIO_NTHREADS=8
# r77 has 8 GPU streams
export PS_LEGATE_GPU_VIEW_BYTES=$(( 88 + BS*40 + BS*8*56 + 1024 )) PS_LEGATE_WINDOW="${LEGATE_WINDOW:-8}"
F='UserWarning|warnings.warn|KvikioGpuReader: kvikio|self.reader = Kvikio|shmem:|create_and_attach|PMIx|Framework:|Component:'
trap '[ -d "${STAGE}" ] && rm -rf "${STAGE}"' EXIT
echo "job=${SLURM_JOB_ID} node=$(hostname) events=${EVENTS} bins=${BINS} bs=${BS} burst_ns=${BURST_NS} window=${PS_LEGATE_WINDOW}"

( cd "${REPO}" && source setup_env.sh >/dev/null 2>&1
  python "${SCRIPTS}/stage_r51_prefix.py" stage --dest "${STAGE}" --events "${EVENTS}" ) | tail -1 || exit 1
cache () { ( cd "${REPO}" && source setup_env.sh >/dev/null 2>&1
             python "${SCRIPTS}/stage_r51_prefix.py" "$1" --dest "${STAGE}" ) | tail -1; }

run_mpi () {   # out extra...
    local out=$1; shift
    ( cd "${REPO}" && source setup_env.sh >/dev/null 2>&1
      export PS_PARALLEL=mpi PS_EB_NODES=1 PS_SRV_NODES=0 OMPI_MCA_btl='^smcuda'
      srun --ntasks=4 --ntasks-per-node=4 --cpus-per-task=12 --gres=gpu:a100:2 --gpu-bind=none \
           --mpi=pmix --export=ALL bash -c '
        R=${SLURM_PROCID:-0}
        if [ "$R" -gt 1 ]; then export CUDA_VISIBLE_DEVICES=$((R-2)); else export CUDA_VISIBLE_DEVICES=""; fi
        exec python '"${V}"' gpu --out '"${out}"' '"$*" ) 2>&1 | grep -avE "${F}" | grep -aE "Traceback|Error" | head -3
}
run_legate () {   # out extra...
    local out=$1; shift
    ( cd "${REPO}" && source setup_legate_env.sh >/dev/null 2>&1
      export PYTHONPATH="${REPO}/install_py312/lib/python3.12/site-packages"
      export LD_LIBRARY_PATH="/usr/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      export OMPI_MCA_btl="^openib" OMPI_MCA_btl_base_warn_component_unused=0
      unset CUDA_VISIBLE_DEVICES LEGATE_CONFIG
      export PS_PARALLEL=legate PS_LEGATE_RANKS=2
      timeout -s INT 1800 legate --ranks-per-node 2 --launcher mpirun --gpu-bind 0/1 --gpus 1 \
          --omps 0 --cpus 4 --utility 4 --fbmem 24576 --zcmem 2048 --sysmem 8192 \
          "${V}" gpu --out "${out}" "$@" ) 2>&1 | grep -avE "${F}" | grep -aE "Traceback|Error" | head -3
}
merge () {   # out tag extra...
    local out=$1 tag=$2; shift 2
    ( cd "${REPO}" && source setup_env.sh >/dev/null 2>&1
      PS_PARALLEL=none python "${V}" merge --out "${out}" "$@" ) 2>&1 | grep -avE "${F}" \
      | grep -aE "FLY_RATE|FLY_BIN|FLY_STATS" | sed "s/^/[${tag}] /"
}

for k in ${CACHE_LIST:-0 2}; do
    # EXTRA_ARGS lets the same harness compare the REAL-bin path, e.g.
    #   EXTRA_ARGS="--bin-detector gasdet --bin-field raw.f11ENRC"
    # With binning declared --burst-ns is ignored (it only shapes the hash bins).
    ARGS=(--bins "${BINS}" --events "${EVENTS}" --batch-size "${BS}" --burst-ns "${BURST_NS}"
          --cache-slots "${k}" --dir "${STAGE}" --warmup "${BS}" --ref-cache "${TMP}/ref.npz"
          ${EXTRA_ARGS:-})
    for rep in 1 2; do
        for c in warm cold; do
            if [ $((rep % 2)) = 1 ]; then order="mpi legate"; else order="legate mpi"; fi
            for mode in ${order}; do
                out="${TMP}/k${k}_${c}_r${rep}_${mode}"
                cache "${c}"
                echo "######## k=${k} cache=${c} rep=${rep} mode=${mode}"
                if [ "${mode}" = mpi ]; then run_mpi "${out}" "${ARGS[*]}"; else run_legate "${out}" "${ARGS[@]}"; fi
                merge "${out}" "k=${k} ${c} r${rep} ${mode}" "${ARGS[@]}"
            done
        done
    done
done

echo "== Summary (timed kHz; median of reps; every sample must be FLY_BIN_PASS) =="
python3 - "${SLURM_JOB_ID:-$$}" <<'PYEOF'
import re, sys, statistics as st, collections
import glob, os
# glob by job id: a hardcoded path (or an -o override) makes the
# summary read a file that does not exist and the job look FAILED.
_c = glob.glob(f"psana/psana/tests/gpu/*{sys.argv[1]}.out")
out = max(_c, key=os.path.getmtime) if _c else ""
rate, ok = collections.defaultdict(list), collections.defaultdict(list)
for line in open(out, errors="replace"):
    m = re.match(r"\[k=(\d+) (\w+) r(\d) (\w+)\] (FLY_RATE|FLY_BIN_PASS|FLY_BIN_FAIL)(.*)", line)
    if not m:
        continue
    key = (m.group(1), m.group(2), m.group(4))
    if m.group(5) == "FLY_RATE":
        rate[key].append(float(re.search(r"timed_kHz=([\d.]+)", m.group(6)).group(1)))
    else:
        ok[key].append(m.group(5) == "FLY_BIN_PASS")
print(f"  {'k':>2} {'cache':5} {'MPI kHz':>18} {'Legate kHz':>18} {'MPI/Legate':>10}  all PASS")
for k in sorted({x[0] for x in rate}):
    for c in ("warm", "cold"):
        m, l = rate.get((k, c, "mpi"), []), rate.get((k, c, "legate"), [])
        if not m and not l:
            continue
        mm = st.median(m) if m else float("nan"); ll = st.median(l) if l else float("nan")
        p = all(ok.get((k, c, "mpi"), [False])) and all(ok.get((k, c, "legate"), [False]))
        print(f"  {k:>2} {c:5} {mm:7.3f} {str([round(x,3) for x in m]):>10} "
              f"{ll:7.3f} {str([round(x,3) for x in l]):>10} {mm / ll if ll else float('nan'):9.2f}x  {p}")
PYEOF
