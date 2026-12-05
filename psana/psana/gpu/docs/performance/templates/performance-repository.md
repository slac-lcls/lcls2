# Performance source and compact results

Maintain one execution toolkit and its common guide in **lcls2**, currently on
`results/psana2-gpu-scaling`, for later integration into `features/psana2-gpu`.
Publish measurements and lightweight reproduction/interpretation notes in
**psana-performance**. Track bugs and follow-up work as **lcls2 GitHub issues**.
Historical source snapshots remain history, not alternative maintained runners.

## Pin the code that actually ran

Record full toolkit SHA H independently of runtime baseline A and candidate B.
Make reusable changes in the common lcls2 toolkit and review them before a new
campaign. Variable cases, noise-check decisions, queues, deadlines and retry
plans belong in the [campaign guide and per-campaign plan](pr-regression.md).
Do not duplicate the controller for a PR or silently use each runtime's own
benchmark implementation. Qualification depends on both actual runtime APIs.

During execution, freeze the controller, adapter and dependency files in the
campaign workspace. The controller's artifact copier does not discover imports,
copy itself or preserve arbitrary directory hierarchies. Verify complete imports
against H and the intended runtime. Hashes and detailed receipts are useful for
working checks; they are not a mandate to publish the entire workspace.

## Publish the minimum useful record

Select an explicit psana-performance checkout and verify its origin and status.
A compact campaign record should contain:

- A short report: question, conclusions, limitations, failed-attempt summary and
  links to lcls2 issues. Distinguish implementation review from results review.
- Original per-sample timing data (CSV/JSON), with case, revision, pair/order,
  metric definitions and units; retain the values needed to recompute summaries.
- Summary results and the analysis command/source revision, uncertainty method
  and acceptance criteria. Reuse code in lcls2 instead of copying it per report.
- Reproduction notes: immutable H/A/B links, commands, resolved settings, data
  selection/identity and access instructions, relevant hardware/placement and
  software versions. Small machine-readable configuration is useful when prose
  would be ambiguous. No public credentials or unrestricted environment dumps.
- A small manifest/index when supported by the results repository, with source
  identities and hashes for the files actually published.

Retain extra diagnostic excerpts only when they substantiate a conclusion or
help reproduce a bug. Raw per-rank logs, full scheduler/agent transcripts,
temporary checkouts, installed environments, caches, large XTC inputs and
profiler traces are not blanket archive requirements. Keep needed working files
until the campaign review and compact publication are complete; cleanup follows
the task's retention policy and authorization. Record data-access/reconstruction
limits honestly instead of claiming that a source commit alone recreates data.

Verify published links and sample counts, replay numerical summaries, and run
appropriate checks for the supported record format. This is archive/numerical
verification, not a new native qualification or scientific approval. Preserve
failed/inconclusive outcomes and the exact revisions they describe.

## Existing archive format and migration

At psana-performance commit `000753e6aedff6888402f6a791d97833443edb2c`, its
`docs/record-format.md` and `tools/check_records.py` still require full `bundle/`
and prepared-receipt exports for new `type: campaign` records. Legacy wrapper
directories permit only their manifest. **The compact policy above does not yet
make a report-only record pass that validator.** Update the destination schema
and checker in a separately reviewed change before indexing a compact record;
do not fabricate bundle files, downgrade validation or add unrecognized files to
a legacy wrapper. Track this dependency in [lcls2#390](https://github.com/slac-lcls/lcls2/issues/390);
it is separate from template correctness.

Do not rewrite byte-frozen legacy imports or their old manifests to claim raw
retention was completed. A current policy note can explain that the former raw
archive requirement is superseded, once the destination format supports it.
PR331's compact results already exist; only its reproduction/policy closeout is
pending. Current template commits must not replace its measured source pins.
