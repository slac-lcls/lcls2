# PR331 target refresh and changelog resolution

Merged target `features/psana2-gpu` at
`08e1fbfe5626d7f3b246eec0a65c01722111114c` (PR #344, stateful GPU tasks)
into PR331 head `1b53cec1ca4b71acb06b96a5be079d0b276e86c4`.
This updates the PR branch; it does not merge PR331 into its target or change
its draft status.

`CHANGELOG.md` was the only textual conflict. The resolution keeps all existing
entries and adds the target's stateful-task entry under Added. All nonblank
lines from both parent changelogs were retained. The other 27 incoming files
match the target byte-for-byte; no manual runtime resolution was needed.
The MPI cleanup in `node.py` remains unchanged from the reviewed correction.

The task-private Python install was refreshed using the existing native build.
Installed GPU worker/events modules and node.py were compared against the
merged source before testing.

| Check | Result |
|---|---|
| Full `psana/psana/tests/` | 1,922 passed, 563 skipped, 8 deselected |
| Explicit `psana/psana/tests/byhand_*` | 9 passed |
| Merge integrity and whitespace | Passed; no unresolved files |

These results apply to the combined source with PR344 included. The earlier
cleanup review remains scoped to the unchanged cleanup implementation; it is
not a new independent review of all stateful GPU functionality. GPU hardware
and performance were not rerun in this target refresh. Historical hardware
and performance evidence retains its original commit scope.
