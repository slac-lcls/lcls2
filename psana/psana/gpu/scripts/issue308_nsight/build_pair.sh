#!/bin/bash
# Run on a login node after activating the psana-build development environment.
set -euo pipefail
: "${1:?Usage: bash build_pair.sh REPO NEW_BUILD_PAIR_DIRECTORY}"
: "${2:?Usage: bash build_pair.sh REPO NEW_BUILD_PAIR_DIRECTORY}"
repo=$(cd "$1" && pwd -P)
mkdir "$2"  # Refuse reuse/overwrite of an earlier build pair.
pair=$(cd "$2" && pwd -P)
harness=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
for arm in A B; do
  if [[ "$arm" == A ]]; then
    revision=0db67084677502afd81e6e2b0eb8809106d8a8cf
  else
    revision=0df637d1cfd24fdd40307394b27ca716c6bf548c
  fi
  git -C "$repo" worktree add --quiet --detach "$pair/$arm" "$revision"
  git -C "$pair/$arm" status --porcelain > "$pair/$arm-status-before.txt"
  test ! -s "$pair/$arm-status-before.txt"
  (
    cd "$pair/$arm"
    unset PYTHONPATH
    ./build_psana.sh -j 8 -t debugoptimized
    git status --porcelain > "$pair/$arm-status-after.txt"
    test ! -s "$pair/$arm-status-after.txt"
    python "$harness/build_manifest.py" --checkout "$PWD" --revision "$revision" --arm "$arm"
  ) > "$pair/build-$arm.log" 2>&1
  echo "Built $arm at $revision: $pair/$arm/install_psana/activate.sh"
done
