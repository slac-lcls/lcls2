# Installed-build preparation validation

Final build pair: ../nsight-builds/pair-02 (relative to implementation).
A=0db67084677502afd81e6e2b0eb8809106d8a8cf;
B=0df637d1cfd24fdd40307394b27ca716c6bf548c.

- Both full independent native/Python builds succeeded using their own pinned
  build_psana.sh, -j 8 -t debugoptimized, existing psana-build environment.
  Fresh detached worktrees, separate Meson/install directories; empty status
  before/after; 719 installed Python/native files verified per arm.
- Matching compiler (GCC 14), Python 3.9.20, Conda prefix, normalized Meson options,
  build command and fixture-origin blob. Meson option-list order differed, so
  comparison sorts the list (option values are unchanged). Build-script blobs
  also match. Full build logs/manifests retained with hashes in compact evidence.
- Normal installed import preflights passed AB and BA. Each arm verified 129
  psana module paths/hashes and 12 mapped framework native objects, including
  libxtc/libshmemcli. mpi4py was not imported. Only gpu_stream Python hash differs.
- BA was launched with A's bin/PYTHONPATH/LD_LIBRARY_PATH pre-seeded in the parent;
  fresh-shell sanitation plus B activation selected only B's framework files.
- Final AB and BA repeated under CUDA toolkit 12.9 as used by run.sbatch. Earlier BA
  host import check used login CUDA 13.2 paths; neither check initialized a GPU.
- Seven negative checks passed (check_host.py): second differing Python module,
  wrong activation, different build options, wrong barrier, wrong prefix,
  installed-Python manifest mismatch, and a foreign A libxtc.so explicitly loaded
  inside the B process. These only mutate copied manifests, not either install.
- Python syntax, both shell syntax checks, and git diff --check passed.
- Independent plan review PASS. Final implementation review PASS at c0110085835861be540454143cf4974682ef100b; no blockers.

No GPU job submitted; this turn prepares the two installed builds and runner.
Kernel correctness, pending queries, hidden submission stalls, capture behavior,
and physical overlap remain unverified for this harness. The EventPool experiment
is unchanged; installed initialization/provenance run outside the capture range.

Artifacts: ../nsight-builds/pair-02, preflight-AB-final,
preflight-BA-final (contaminated parent environment), negative-01. Compact evidence is committed here.
The earlier source-shim validation is historical and is superseded by this runner.

Post-review evidence: shared fixture function ASTs (_setup/_xtc/_input) match both pinned Git revisions exactly; see fixture-origin-check.json.
