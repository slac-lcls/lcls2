Plan PASS at 32e0865775c4efe0c3db59557575d64bf0874f2f.

NSIGHT-BUILD-07: implemented fail-on-error with each pinned build_psana.sh;
activation presence/hash is required. git status --porcelain excludes ignored
build/install/pycache files; an empty result also excludes untracked directories.
Both fresh final worktrees recorded empty before/after status.
NSIGHT-BUILD-08: site-packages is derived from the actual build interpreter's
major.minor. Python version and realpath are required to match across arms.
