# PR performance campaign handoff

The reusable template implementation and overhead-recording task is complete.
The agent owns one integrated campaign for the supplied PR: select exact
builds, prepare its contracts/receipts, run the existing gated phases, and report
results. No additional generic overhead experiment is required by this handoff.
This is a task handoff, not a claim that the shipped placeholder profile is
execution-ready or that every PR component has already been qualified.

## Give this handoff to an agent

Supply this document and the PR URL. Include a preferred baseline or allocation
if needed; otherwise the agent should establish the intended comparison from the
PR and existing project instructions, and record the exact baseline and candidate
SHAs. Default to the cluster hosting the task: SDF (including sdfiana login
hosts) or Perlmutter. Detect it first with the maintained selector:

```bash
python -B psana/psana/gpu/scripts/performance/regression/select_site.py
```

Announce the detected cluster and chosen execution path before preparation.
An explicit instruction to run on another cluster overrides this default; use
`--site sdf` or `--site perlmutter`, connect to that cluster, and recheck identity
there. `remote_required: true` is a routing instruction, not authorization to
execute on the current host. The selector never connects or submits jobs.
Unknown or conflicting identity requires clarification; do not infer the cluster
from a shared dataset path or the placeholder profile's `site` field.
Sdfiana is a login host: launch tests in an SDF Ampere A100 allocation, never on
the login node. Follow [site execution](../../../scripts/performance/regression/SDF.md)
for the SDF-specific setup and required NIC evidence.

Suggested task instruction:

> Check the performance of PR <URL> using this handoff. Detect and announce the
> cluster, use its execution path unless I specify another cluster, and prepare the campaign,
> reuse and revalidate applicable inputs and evidence, follow the independent
> review loop, run correctness -> A/A -> A/B, and report a performance verdict
> with timing and component evidence. Preserve all results and state limitations.

The agent handles readiness checks and campaign preparation; the user does not
manually manage the profile's `qualification` flags. Those flags record verified
prerequisites, backed by receipts: data retention/identity/access, event reference
and adapter compatibility. Calibration-specific flags apply only to calibrated
cases. Revalidate applicable evidence and set flags in the new campaign profile
only when supported; do not mark the reusable placeholder profile qualified.

Return a scoped performance verdict: pass, regression, or inconclusive. Report
improvements explicitly when supported. Missing required evidence or an
inconclusive A/A check prevents a pass. The agent must assess component evidence
as well as the controller's timing result; this is not overall PR merge approval.

## Repository ownership

The maintained template, controller, runners, adapters, preparation helpers and
unit tests stay together in **lcls2**. **psana-performance** stores each completed
campaign's report, evidence and exact frozen execution bundle. Do not start a new
campaign from a historical bundle in either repository.

Follow [the two-repository procedure](performance-repository.md). Pin the lcls2
**toolkit commit H** separately from runtime baseline **A** and candidate **B**.
Campaign-specific script/template changes belong in an lcls2 task branch; review
and commit them before freezing H. The same reviewed toolkit runs both sides.
Select an explicit psana-performance checkout and verify its origin before export.

## Starting point

- Maintained destination: `slac-lcls/lcls2`, `features/psana2-gpu`, once this
  migration is merged. While review is pending, use `results/psana2-gpu-scaling`
  at `2dea3b922c5163f7cb4b59f5d6fb9c1ed1fc6f13` or a reviewed successor.
  Record the exact toolkit commit H used. See [interim use](../toolkit-migration.md).
  New result records always go to `slac-lcls/psana-performance`.
- Runner: [scripts/performance/regression](../../../scripts/performance/regression/README.md).
  Keep campaign-specific frozen profiles, scripts and results in a new campaign
  directory; preserve prior study sources and captures.
- Workload: raw Jungfrau `mfx100848724`, run 51, 10k events, separate 200-event
  warmup, six CPU/GPU cases, with the settings in the maintained profile.
  Do not expand to full-node, calibrated, D2H or multi-stream cases by default.
- Perlmutter input specification:
  `/pscratch/sd/m/monarin/psana2-gpu/pr-regression-accounting-20261118/inputs-01.json`,
  SHA256 `8c8ff73085849969c8f162a7a1f5b13ff03e6419dd6dd7a93f811414daf0fbdd`.
  It points to the prepared private run-51 copy. Revalidate its manifest/stat/hash
  receipts and compute-node access; do not copy the dataset again unless needed.
- The installed `1995752058bb9aaa3f16ccd86c22e84153257538` runtime used for harness
  qualification is an API fixture, **not automatically the PR baseline**.
  Select and pin both actual PR revisions before building.
- Site scope: the shared adapter supports Perlmutter/Cray MPICH and SDF/Open MPI
  on A100 compute nodes. Site selection covers launch, placement, dataset root and
  physical NIC backend. Perlmutter receipts and paths do not qualify SDF. Validate
  the actual runtime APIs and site evidence for both selected revisions.
- SDF inputs: discover and verify run51 under `/sdf/data/lcls/ds/prj/public01/xtc`;
  use a verified owner-private copy for cache conditioning. Reuse an existing
  compatible private copy if available. Do not substitute the promoted Sim10
  `prjdatpsana` dataset for run51 or copy Perlmutter absolute paths into SDF.
  Pin the actual SDF root and manifests in the new campaign.

## Agent workflow for each PR

1. Pin the baseline and candidate commit SHAs for the supplied PR, state the
   comparison being made, and build isolated installations using [RUNTIME.md](../../../scripts/performance/regression/RUNTIME.md).
   Check both against the adapter's required APIs. Reuse existing relevant
   unit/device correctness tests; do not recreate them in the campaign.
2. Freeze the campaign's [component contract](component-regression.md) and input,
   runtime, adapter-review and qualification receipts before candidate measurement.
   Reuse verified historical evidence only within its actual scope. Derive bounds
   from algorithm/workload semantics or qualified baseline-only observations;
   never invent limits or tune them after candidate results. The existing
   `profile` phase runs **both** revisions, so it cannot serve as baseline-only
   bound calibration before the contract is frozen. Record unavailable metrics;
   a required unavailable bound remains unqualified.
3. Prepare allocation-local placement with [SITE.md](../../../scripts/performance/regression/SITE.md),
   validate the frozen profile's blockers, and use one reviewed orchestration of
   correctness -> A/A -> A/B. The controller enforces those dependencies. Run
   separate diagnostics when needed; never pool diagnostic timings into A/A or
   A/B. Preserve all samples, cache/NIC evidence, exact observer code/settings
   and scheduler outcomes. Use the existing scope's independent review loop.
4. Publish one PR report and its exact frozen bundle in **psana-performance**,
   following [the export procedure](performance-repository.md). Include timing results, per-sample NIC RX/TX byte deltas and
   RX/selected-byte ratios, physical interface/backend identity, component pass/breach/unavailable,
   correctness receipts, exact revisions/configuration, overhead limitation and
   any unresolved acceptance gates. Include physical per-interface rates from the
   saved counter intervals; do not interpret whole-node traffic as storage-only
   attribution or pool A/B samples across clusters. A controller loop-time label alone is not
   full PR acceptance. Do not report performance acceptance if required evidence
   is missing or the A/A gate remains inconclusive.

The existing commands for a **prepared, qualified** profile, run in the same
approved compute allocation with the exact prepared controller, are:

```bash
set -euo pipefail
python -B /frozen/source/campaign.py execute /scratch/campaign correctness
python -B /frozen/source/campaign.py execute /scratch/campaign aa
python -B /frozen/source/campaign.py execute /scratch/campaign ab
python -B /frozen/source/campaign.py summarize /scratch/campaign ab
```

These placeholders illustrate sequential orchestration; they are not a runnable
campaign supplied by this handoff. No new all-in-one CLI was added. Runtime/site
preparation, honest receipt generation and component-bound selection remain
campaign-specific work. Do not flip the shipped qualification flags to make the
sequence run. Budget the full six-cell A/A and A/B workload separately from the
recent one-cell overhead job; do not reuse its six-hour allocation estimate.

## Carry forward the overhead limitation

The [completed A/B/C observer study](https://github.com/slac-lcls/psana-performance/blob/9eb15c8d83484637b658e39d70187c1f0d217365/archives/legacy/328d46f57dbed910e44fd3d06ce85c65469ac282/psana/psana/gpu/notes/pr_regression_abc_20261119/README.md)
finished job 61610523 with six preflight and 36 main samples; all mechanical,
cache, NIC and scheduler checks passed. B/A, C/A and C/B timing intervals were
all inconclusive at +/-5%. Earlier [two-mode results and retry](https://github.com/slac-lcls/psana-performance/blob/9eb15c8d83484637b658e39d70187c1f0d217365/archives/legacy/328d46f57dbed910e44fd3d06ce85c65469ac282/psana/psana/gpu/notes/pr_regression_overhead_20261118/README.md)
are retained too. No more overhead jobs are planned in the template task.

Use identical observer source/settings on both PR builds and report measured
performance under that instrumentation. Equal observer code does not prove equal
cost across configurations or runtime behavior; do not subtract the uncertain
point estimates or claim the overhead cancels. Do not label the full-detail
observer low-overhead or the native adapter fully qualified solely on this study.
If the campaign's acceptance policy requires demonstrated observer overhead,
record that requirement as unresolved for results review rather than silently
waiving it. Existing gates remain unchanged.

Production MPI request cleanup remains explicitly deferred and is not part of
this handoff.

The maintained SDF `prepare_runtime.py capture`, `prepare_site.py`/`site_probe.py`,
`run_smoke.py`/`accounting_probe.py` and `native_worker.py` paths have not yet
executed on SDF hardware. Native launch evidence used a notes-only probe sharing
`launch()` and `sdf_rank.py`; the maintained cleanup driver did run successfully.
The first SDF campaign must qualify these remaining entry points before accepting
performance results. Small launch/NIC checks do not replace those qualifications.
