# lcls2 toolkit -> psana-performance record

The maintained templates and complete execution toolkit stay in lcls2. The
psana-performance repository stores reports, evidence and immutable execution
bundles. This replaces the old instruction to add new results to lcls2's
`docs/performance/campaigns` and `scripts/campaigns` trees. Existing records and
source files remain available; no old branch is frozen or deleted by this change.

## Pin the source independently of the measured revisions

Once this migration is merged, use the current reviewed toolkit from
`features/psana2-gpu`; do not assume master contains it. Until then, continue
using `results/psana2-gpu-scaling` at merged handoff commit
`2dea3b922c5163f7cb4b59f5d6fb9c1ed1fc6f13` or a reviewed successor.
See [migration status and interim use](../toolkit-migration.md). Develop campaign-specific
changes on an lcls2 task branch. After review and checks, commit all script,
profile and helper changes and record the full toolkit SHA H. Preserve source
repository, H and source path for every bundled file. Helpers under `notes/` are
included in this inventory wherever used; directory naming does not exempt them.

Baseline A and candidate B are independent runtime SHAs, built in isolated
installations. H need not equal A or B. Use the same reviewed measurement and
observer code for both runtimes. A changed private API requires a reviewed
compatibility adjustment, not automatic selection of each side's own benchmark.
Retain existing numerical, component, cache, placement and A/A qualification gates.

## Prepare and freeze the execution bundle

Use a fresh owner-controlled campaign directory in site storage. Resolve and
hash the explicitly listed artifact files before `campaign.py prepare`. For the
maintained raw adapter these include the adapter, `native_worker.py`,
`native_contract.py`, and `sdf_rank.py` for SDF, plus all actual extra dependencies.
Retain required qualification/reference/runtime receipts and resolved configuration.

The controller copies listed artifact files to names based on artifact keys and
rewrites matching command arguments. It does not discover dependencies, preserve
arbitrary directory hierarchies automatically, or copy itself. Explicitly freeze
`campaign.py` and execute that exact copy for preparation and all phases. Check
its hash agrees with `plan.json`. For a hierarchical custom bundle, prepare and
review its import/path handling explicitly; the existing flat copier is not a
general packaging system. Do not add unrelated source trees to PYTHONPATH to make
an incomplete bundle run. Validate with mutable toolkit checkouts absent from the
import path, while the selected A/B installation supplies psana.

Run the established implementation review and correctness -> A/A -> A/B procedure
inside authorized compute allocations. Do not infer execution readiness from
this documentation change or a profile's qualification booleans.

## Export into psana-performance

Set `PERFORMANCE_RECORDS_ROOT` to an explicit checkout of psana-performance. Verify
its `git remote get-url origin` identifies `slac-lcls/psana-performance`
(HTTPS or SSH), and check its branch and status; do not assume a sibling path
or create a nested results tree inside lcls2 by accident. Read that checkout's
`docs/record-format.md` and use its current supported record schema.

Create `campaigns/<site>/pr-regression/<date>-pr<number>/` there with:

- `README.md`: question, methods, results, timing/component verdicts and limitations.
- `manifest.json`: independently pinned H/A/B sources, separate lifecycle states,
  original profile/plan/runtime receipt references, and bundle/artifact hashes.
- `bundle/`: exact controller and complete helper bundle that actually ran.
- `evidence/`: prepared profile/plan, both runtime receipts, source-to-bundle origin
  mapping, compact measurements, qualification and independent review receipts.

The copy is an archival export. Do not rewrite internal receipt paths, patch old
scripts, or change old source hashes to make it executable in its new location.
Manifest paths describe exported files; the retained prepared receipts describe
original execution paths. Large raw logs, native installs, inputs and profiler
traces stay in retained site storage with paths, sizes, hashes and availability.

Add the record to the top-level catalog and run, from the results checkout:

```bash
python3 -B tools/check_records.py
python3 -B -m unittest discover -s tests -v
```

These checks verify archive integrity, not native performance acceptance. Run the
independent results review and publish within the task's authorization. Avoid
writing the new result into both repositories. Keep runner changes in lcls2 and
link their exact commit in the result. Never treat the latest results-repository
commit as the runtime or toolkit revision that was measured.
