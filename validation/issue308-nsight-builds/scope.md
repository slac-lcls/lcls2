# Installed-build A/B correction

User explicitly wants the same profiling script against two separately built
revisions, with the runner sourcing A, collecting a report, then sourcing B.
Supersedes the source-shim runtime selection in issue308-nsight. Keep the same
small EventPool experiment and same revisions: A=0db67084677502afd81e6e2b0eb8809106d8a8cf,
B=0df637d1cfd24fdd40307394b27ca716c6bf548c. No production change or GPU job.

Create detached worktrees, full native/Python builds with separate builddir_psana
and install_psana directories. Use the repository build_psana.sh and its generated
install_psana/activate.sh. Build on login node with the existing psana-build env.
Record source SHA, compiler/Python environment and installed Python/native hashes;
verify installed Python files match the pinned source. Native binary hashes may
legitimately differ due to separate build paths; record them, do not require equal.

Runner starts a fresh bash per arm, clears inherited PYTHONPATH, sources that arm's
activation script and invokes the identical probe under Nsight. Probe imports real
psana normally (including __init__), with no sys.modules shim or sys.path fallback.
Check every imported psana module path/hash against that arm's install manifest,
check loaded barrier AST and matching harness/fixture hashes. Provide one common
small fixture alongside the harness, extracted from the unchanged gather fixture;
no need to import tests from either checkout. Require distinct install roots.

Retain exact correctness checks, warmup, NVTX and timeline criteria. Distinguish
successful host import verification from unrun GPU measurement. Update launch
instructions and wrapper. Host checks exercise both fresh builds, AB/BA, wrong
activation/prefix/barrier and source/install provenance failures. Independent plan
and final implementation reviews, three rounds per phase. Existing reviewer egress
authorization persists. No push, production modification or throughput claim.
