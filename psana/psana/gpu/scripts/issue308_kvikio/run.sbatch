#!/bin/bash
#SBATCH --account=lcls:data
#SBATCH --qos=normal
#SBATCH --partition=ampere
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=issue308-C
set -eo pipefail
: "${ISSUE308_ROOT:?}" "${ISSUE308_SCRIPTS:?}" "${ISSUE308_OUTPUT:?}"
mkdir "$ISSUE308_OUTPUT"
stage=$(mktemp -d /tmp/issue308-C-XXXXXXXX)
finish() {
    status=$?
    trap - EXIT
    if cp -a "$stage/." "$ISSUE308_OUTPUT/"; then
        rm -rf -- "$stage"
    else
        echo "Copy failed; retaining $stage" >&2
        exit 1
    fi
    exit "$status"
}
trap finish EXIT
export TMPDIR="$stage/tmp" CUPY_CACHE_DIR="$stage/cupy-cache"
mkdir "$TMPDIR" "$CUPY_CACHE_DIR"
ulimit -c 0
nvidia-smi > "$stage/nvidia-smi.txt"
export ISSUE308_ARM=B
source "$ISSUE308_SCRIPTS/env.sh"
nsys --version > "$stage/nsys-version.txt"
for arm in B C; do
    export ISSUE308_ARM="$arm"
    source "$ISSUE308_SCRIPTS/env.sh"
    for workers in 1 4; do
        mkdir "$stage/micro-$arm-$workers"
        KVIKIO_NTHREADS=$workers nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            -o "$stage/micro-$arm-$workers/trace" \
            python "$ISSUE308_SCRIPTS/micro.py" --output "$stage/micro-$arm-$workers/result.json" \
            > "$stage/micro-$arm-$workers/log.txt" 2>&1
    done
done
export ISSUE308_ARM=B
source "$ISSUE308_SCRIPTS/env.sh"
common=(--manifest "$ISSUE308_ROOT/B-build-manifest.json" --directory /sdf/data/lcls/ds/mfx/mfx100848724/xtc)
python "$ISSUE308_SCRIPTS/probe.py" "${common[@]}" --reference-only --output "$stage/cpu-reference.json" > "$stage/cpu-reference.log" 2>&1
for mode in stress natural; do
    background=500
    [[ "$mode" == natural ]] && background=0
    mkdir "$stage/$mode"
    for arm in B C; do
        export ISSUE308_ARM="$arm"
        source "$ISSUE308_SCRIPTS/env.sh"
        nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop -o "$stage/$mode/$arm" \
            python "$ISSUE308_SCRIPTS/probe.py" "${common[@]}" --reference "$stage/cpu-reference.json" \
            --background-ms "$background" --output "$stage/$mode/$arm.json" > "$stage/$mode/$arm.log" 2>&1
        nsys export --type=sqlite --output="$stage/$mode/$arm.sqlite" "$stage/$mode/$arm.nsys-rep" \
            > "$stage/$mode/$arm-export.log" 2>&1
    done
done
