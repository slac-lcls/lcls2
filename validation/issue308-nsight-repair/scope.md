# Nsight launcher repair

User requested repair and resubmission of failed job 63258886, with an SDF script
bundle/handoff if Nsight cannot run on Perlmutter. Preserve pinned A/B builds and
identical probe. No production GPU changes or rebuilds. Continue authorized plan
and implementation review. Three implementation review rounds maximum.

Diagnostic 63259245 reproduced startup failure on nid001041 with home TMPDIR:
shared mmap of the NSys-create-agent file returned ENOSYS. Node-local TMPDIR
passed startup, but direct report conversion to /global failed with errno 524;
nsys misleadingly returned zero and retained only qdstrm. Therefore stage both
IPC/cache and entire report collection locally, then copy ordinary files back.
The persistent destination must be fresh. Preserve partial artifacts and the
original runner status; fail on copy errors and retain local artifacts. Clean
only the directory created by mktemp. Forced termination may bypass cleanup.

Acceptance: shell syntax, diff check, compute A/B job 0:0; both nonempty reports,
correctness and provenance checks; no startup/importer errors. Timeline overlap
remains uninspected unless separately analyzed. If remaining environmental
failure cannot be repaired here, transfer source scripts, revision pins, and
failure evidence to sdfiana with instructions to build both arms locally; never
transfer Perlmutter install trees as portable binaries.
