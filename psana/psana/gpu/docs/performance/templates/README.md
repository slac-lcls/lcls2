# Campaign templates

Start a PR comparison with the [performance handoff](pr-performance-handoff.md),
then follow the [regression requirements](pr-regression.md) and
[two-repository procedure](performance-repository.md).

Maintained templates, runners, profiles, adapters and tests belong in lcls2.
Reports and exact frozen execution bundles belong in
[slac-lcls/psana-performance](https://github.com/slac-lcls/psana-performance).
Use that repository's [current record format](https://github.com/slac-lcls/psana-performance/blob/main/docs/record-format.md)
and archive checker when exporting results. The legacy lcls2 manifest template
is intentionally not copied here: its schema and local catalog paths describe
historical records. Do not use it to create a new psana-performance record.
The current new-record schema supports paired regression campaigns; other study
kinds require an explicitly reviewed record/checker extension before publication.

Pin the reviewed toolkit commit H separately from the baseline A and candidate B.
Make campaign-specific toolkit changes in an lcls2 task branch, then freeze the
exact controller and all dependencies used for both runtimes. Never copy historical
approvals or mark the shipped placeholder profile qualified without receipts.

The historical [dataset guide](https://github.com/slac-lcls/psana-performance/blob/9eb15c8d83484637b658e39d70187c1f0d217365/archives/legacy/328d46f57dbed910e44fd3d06ce85c65469ac282/psana/psana/gpu/docs/performance/datasets.md)
is a starting point for discovery only. Revalidate access, identity and retention
for the new campaign. Sim10 requires its explicit experiment/run, adapter,
stream subset and calibration identity; changing only an input directory is not
a valid conversion of the run-51 workload.

See the [migration and interim workflow](../toolkit-migration.md). Until the
feature-branch migration is merged, use the reviewed results-branch toolkit and
publish new records only to psana-performance.
