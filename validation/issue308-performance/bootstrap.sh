#!/bin/bash
# Run after transferring this directory to verified shared Perlmutter scratch.
# Imports objects and adds detached worktrees; does not submit or measure jobs.
set -euo pipefail
transfer_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
task_root=$(dirname -- "$transfer_dir")
repo=/global/homes/m/monarin/lcls2
baseline=ad27ccad866b4f2b6c11e3b8a60522a83854d4de
candidate=8a560b9f03f2afc8b75254ce96500390b5f35a4e
toolkit=aa9d283d758e42bc68d65aaac22fbae77a9d3559
test "${SCRATCH:?}" = /pscratch/sd/m/monarin
test "$task_root" = "$SCRATCH/agent-work/lcls2/issue308-performance-20261217"
cd "$transfer_dir"
sha256sum -c SHA256SUMS
git -C "$repo" cat-file -e "$baseline^{commit}"
git -C "$repo" bundle verify "$transfer_dir/issue308-runtime-toolkit.bundle"
test ! -e "$task_root/toolkit"
test ! -e "$task_root/candidate-source"
git -C "$repo" fetch --no-tags "$transfer_dir/issue308-runtime-toolkit.bundle" HEAD refs/remotes/origin/results/psana2-gpu-scaling
git -C "$repo" cat-file -e "$candidate^{commit}"
git -C "$repo" cat-file -e "$toolkit^{commit}"
git -C "$repo" worktree add --detach "$task_root/toolkit" "$toolkit"
git -C "$repo" worktree add --detach "$task_root/candidate-source" "$candidate"
printf 'Toolkit: %s\nCandidate source: %s\n' "$task_root/toolkit" "$task_root/candidate-source"
printf 'Read TASK.md and plan.md; qualify with the common toolkit before measuring.\n'
