#!/bin/bash
#SBATCH --account=lcls:data
#SBATCH --qos=normal
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=issue308-tests
set -euo pipefail
source /sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/correctness-20261217-01/harness/env.sh
receipt="$ISSUE308_TEST_ROOT/job-${SLURM_JOB_ID:?}"
mkdir "$receipt"
mkdir "$receipt"/{logs,results,tmp,cache}
export TMPDIR="$receipt/tmp" XDG_CACHE_HOME="$receipt/cache"
export CUPY_CACHE_DIR="$receipt/cache/cupy" CUDA_CACHE_PATH="$receipt/cache/cuda"
cd "$ISSUE308_TEST_SOURCE"
hostname > "$receipt/results/host.txt"
nvidia-smi > "$receipt/results/nvidia-smi.txt"
df -h . "$TMPDIR" > "$receipt/results/storage.txt"
printf 'stage\texit_code\tseconds\n' > "$receipt/results/stages.tsv"
failed=0
run_stage() {
    local name=$1 limit=$2 started=$SECONDS status
    shift 2
    printf '%q ' "$@" > "$receipt/logs/$name.command"
    printf '\n' >> "$receipt/logs/$name.command"
    set +e
    timeout --kill-after=20s "$limit" "$@" > "$receipt/logs/$name.log" 2>&1
    status=$?
    set -e
    printf '%s\t%s\t%s\n' "$name" "$status" "$((SECONDS-started))" >> "$receipt/results/stages.tsv"
    echo "$name: exit=$status seconds=$((SECONDS-started))"
    if [[ $status -ne 0 ]]; then failed=1; fi
    return "$status"
}
run_stage provenance 2m python "$ISSUE308_TEST_ROOT/harness/provenance.py"
tests="$ISSUE308_TEST_SOURCE/psana/psana/tests"
args=(-v -rs -p no:cacheprovider -c "$tests/pytest.ini" -o addopts= -o faulthandler_timeout=180)
run_stage collection 3m python -m pytest "${args[@]}" --collect-only "$tests" || true
run_stage gpu-all 30m python -m pytest "${args[@]}" "$tests/gpu" --basetemp="$TMPDIR/gpu" --junitxml="$receipt/results/gpu.xml" || true
# Isolate historically hanging cases; these are executed below, not waived.
run_stage cpu-all 25m python -m pytest "${args[@]}" "$tests" --ignore="$tests/gpu" --ignore="$tests/test_live_transfer.py" --ignore="$tests/test_calib_prefetch_cache_shmem.py" --basetemp="$TMPDIR/cpu" --junitxml="$receipt/results/cpu.xml" || true
for file in byhand_bd_cleanup byhand_geometry_cache byhand_mpi byhand_run_steps test_live_transfer test_calib_prefetch_cache_shmem; do
    run_stage "$file" 8m python -m pytest "${args[@]}" "$tests/$file.py" --basetemp="$TMPDIR/$file" --junitxml="$receipt/results/$file.xml" || true
done
run_stage multi-gpu 5m bash "$ISSUE308_TEST_SOURCE/psana/psana/gpu/scripts/run_multi_gpu_test.sh" --max-events 100 --batch-size 5 || true
git status --short > "$receipt/results/source-status-after.txt"
exit "$failed"
