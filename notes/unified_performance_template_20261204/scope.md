# Unified common performance template

Consolidate the maintained toolkit on results/psana2-gpu-scaling at base
2dea3b922c5163f7cb4b59f5d6fb9c1ed1fc6f13. Keep one maintained controller and
one canonical campaign guide; replace duplicated handoff policy with links.
Future integration into features/psana2-gpu is separate from this task.

Carry forward PR331 lessons as generic capabilities: a predeclared A/A policy
(default required; omitted with a reason), batch/interactive allocation support,
and explicitly pinned writable compilation-cache locations. Keep correctness,
complete pairs, immutable inputs, placement and allocation checks. Move changing
queue, deadline, case selection, failure/retry and acceptance decisions to the
Markdown campaign plan, not PR-specific executable policy modules. Do not import
historical controller/launcher variants or rewrite measured PR331 provenance.

Document compact publication: code in lcls2, timing samples/results and lightweight
reproduction notes in psana-performance, bugs/follow-ups in lcls2 issues. Raw
working logs and review transcripts are not a wholesale publication requirement.
The current psana-performance validator still enforces the old bundle schema;
record this migration dependency without pretending the new format is accepted.

Acceptance: focused and existing toolkit offline tests pass; changed local links
resolve; no contradictory maintained handoff/publication policy; independent
Claude review passes on the latest implementation commit. No hardware jobs,
performance remeasurement, production psana changes, scratch cleanup or archive
rewrites. Native adapter remains scoped to qualified run51/A100 settings; this
task does not qualify arbitrary workloads or changing private runtime APIs.

Codex implements; Claude reviews in a detached worktree. Up to three rounds,
15-minute reviewer timeout, no model or monetary override. Preserve compact
review records and separate reviewed implementation SHA from evidence commit.
