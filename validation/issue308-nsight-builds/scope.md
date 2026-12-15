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

## Review clarifications

Each fresh detached checkout runs its own pinned build_psana.sh with identical
`-j 8 -t debugoptimized`, no --with-cuda, under the same activated psana-build
Conda/Python/compiler environment. Record clean full porcelain status and HEAD
before/after, plus complete Meson build options normalized only for the checkout
prefix. Require build option/environment parity. No shared build/install dirs.

Retain equal imported module-name sets, equal Python hashes except gpu_stream,
and equal native extension-name sets; binary hashes are per-install evidence.
Map installed site-packages/psana/*.py recursively to tracked psana/psana/*.py;
require exact bytes at clean pinned HEAD. No generated Python exceptions are
currently needed. Ignore pycache and place manifests outside the worktrees.
Record unchanged origin fixture blob at both SHAs and extraction of imports and
_setup/_xtc/_input (source lines 2-100, dropping pytest/GPU-availability helpers).

Clear PYTHONPATH and LD_LIBRARY_PATH before activation, remove install_psana/bin
entries from PATH, then retain fixed Conda paths plus a recorded CUDA library
allowlist from CUDA_HOME. Source the arm's own activate.sh, which prepends its lib.
Record/check /proc/self/maps after normal psana/fixture imports and again after
GPU execution, before final success. All imported psana native modules and loaded
libraries whose basename matches the built install/lib libraries must resolve
inside this arm and match its manifest. This includes libxtc, libpsalg etc.
Reject objects from another install_psana tree. Native dependencies provided by
the same Conda/CUDA/system environment are outside the psana-owned library set.

Keep PS_PARALLEL=none and record mpi4py import state. All normal initialization,
manifest checks and loaded-object checks happen outside capture. Add negative
checks for pre-seeded wrong LD_LIBRARY_PATH, wrong activation/prefix/barrier,
a second differing Python module, and source/install mismatch. GPU profiling
is still not run. Existing earlier source-shim evidence is historical only.
