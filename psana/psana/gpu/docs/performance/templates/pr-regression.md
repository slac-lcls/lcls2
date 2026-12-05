# Common performance campaign guide

Use this guide and the [maintained toolkit](../../../scripts/performance/regression/README.md)
for new campaigns. There is one current template in lcls2, on
`results/psana2-gpu-scaling` until it is integrated into `features/psana2-gpu`.
Extend that toolkit when an execution capability is missing; do not maintain a
PR-specific controller, policy module or alternative handoff. Git history pins
old implementations without making them future execution entry points.

## Write the campaign plan first

Keep a short Markdown plan with the campaign. Resolve these choices from the
question and the actual site, before measuring the candidate:

| Choice | What to record |
| --- | --- |
| Question and identity | PR/question, runtime baseline A, candidate B, and independent lcls2 toolkit commit H; all full SHAs |
| Workload | DataSource/iterator/detector work, raw or calibrated, input event/step/stream selection and logical identity, access/reconstruction instructions |
| Cases and placement | Selected cases, EB/BD/GPU counts, actual CPU affinity, site and MPI stack; state excluded coverage |
| Settings | Batch/chunk/stream/read sizes, GDS/fallback, memory budget, output/D2H, calibration policy, environment and dependency versions |
| Measurement | Warmup, cache policy, timing brackets and denominators, pair count/order, margin and uncertainty method |
| Noise check | A/A required (default), or predeclared omission with its reason and resulting uncertainty |
| Acceptance | Correctness and component checks relevant to the changed path, unavailable metrics, criteria and limits on the conclusion |
| Execution | Allocation shape/time budget, launch commands, stop/timeout/cleanup procedure and incomplete-cohort handling |
| Publication | Compact results location in psana-performance; lcls2 source links and issue links |

Run51, 10k events, six pairs, +/-5%, one/two BDs and an A100 are useful historical
examples, not mandatory choices for every study. The shipped JSON is a blocked
example, not execution-ready configuration. The current native raw adapter is
still limited to its explicitly checked run51/A100/settings contract. Selecting
another workload in Markdown does not make that adapter support it: update and
review the common implementation, then qualify it for both runtimes.

Detect the current cluster with `select_site.py`; an explicit task destination
takes precedence. Connect and verify that destination before running. Do not
infer execution readiness from a login host, a shared path or the JSON example's
`site` field. Use the [site preparation](../../../scripts/performance/regression/SITE.md)
and [SDF details](../../../scripts/performance/regression/SDF.md) as applicable.

## Prepare once for the declared comparison

1. Build isolated A/B installs and pin H separately. Use the same reviewed
   observer/adapter code for both sides, checking private runtime APIs against
   each. Verify actual imports, compiler/MPI/CUDA/Python/library identities and
   source/build state. Reuse the [runtime helper](../../../scripts/performance/regression/RUNTIME.md).
2. Verify input identity, event counts/byte denominators, readability, detector
   mapping and meaningful work. For calibrated work, pin constants, masks and
   numerical-reference policy; reject empty/all-bad/nonfinite witnesses. A raw
   screen establishes no calibrated-performance result. Data access is a
   prerequisite, not a requirement to publish experiment XTC files in Git.
3. Reuse applicable unit/device correctness evidence and perform the campaign's
   own revision/input/work/placement preflight. Select relevant
   [component checks](component-regression.md) in the plan, before candidate
   results; distinguish required bounds from diagnostic observations. Do not
   infer native qualification from synthetic controller tests.
4. Resolve a new profile from the example and the plan. Select `cases` explicitly;
   do not fork scripts to remove an unwanted case. The controller accepts a
   subset; native adapter constraints still apply. Fill artifact paths/hashes
   and qualification evidence honestly. Existing qualification flags describe
   input retention/identity/access and adapter correctness, not a full raw-log
   archive. A single-site study must describe its actual source/staging identity
   evidence; a flag named `cross_site_identity` is not proof of a second-site run.
5. Freeze the controller and required helper dependencies at H in a new campaign
   workspace, including untracked edits only after committing/reviewing them.
   `prepare` copies explicitly listed artifacts, but neither discovers imports
   nor copies the controller. Preserve dependency names/paths and verify imports
   without relying on a mutable toolkit checkout. Prepare a fresh directory after
   configuration changes; never alter a prepared profile or accepted receipt.

Qualification receipts, rank observations and logs support execution and review
in the campaign workspace. They need not all become permanent result-repository
files. Distill the evidence behind a conclusion into the published record.

## Execute the common controller

From a qualified frozen toolkit, inside the chosen compute allocation:

```bash
python -B campaign.py prepare "$PROFILE" "$CAMPAIGN_ROOT"
python -B campaign.py execute "$CAMPAIGN_ROOT" correctness
# Run this when aa_policy is required (the default):
python -B campaign.py execute "$CAMPAIGN_ROOT" aa
python -B campaign.py execute "$CAMPAIGN_ROOT" ab
python -B campaign.py summarize "$CAMPAIGN_ROOT" ab
```

These command shapes require a prepared environment and real artifact records;
they do not submit jobs. For a deliberately narrower screen, set
`"aa_policy": "omitted"` and a nonempty `"aa_omission_reason"` in the profile
**before preparation**, and omit the `aa` command. The controller still requires
correctness, complete balanced A/B pairs, the frozen allocation and placement,
and unchanged artifacts. Its summary explicitly reports the omission. Numerical
loop equivalence without A/A is not a passed noise check or full PR acceptance.
Never change this choice after inspecting noisy A/A results; document any new
study separately and retain the earlier outcome in the report.

Site preparation and the campaign controller support batch and interactive
allocation shells; site preparation rejects nested numeric workload steps.
The smoke, cleanup, accounting and overhead qualification drivers still require
a batch shell. Complete those applicable qualifications there before using an
interactive campaign; site capture alone does not qualify a workload. Check
actual CPU/GPU reservation and affinity. Select account, queue/QoS, walltime,
allocation sizing and concurrent-job policy from the task and site's current
rules. They vary by campaign and belong in the plan, not hard-coded user-wide
queue checks. Do not cancel unrelated jobs. Check sufficient remaining walltime
before starting a sample, reserve cleanup time, and verify no sample-owned MPI
steps remain before treating execution as complete.

Use explicit writable scratch cache directories when needed. The runtime
preparation environment JSON accepts optional `CUPY_CACHE_DIR` and
`CUDA_CACHE_PATH` alongside its six required runtime keys. The same pinned shared
environment is used for A/B; ambient overrides are stripped. Record whether
compilation caches were reused and the warmup policy. Do not repurpose HOME or
confuse compilation caches with input page-cache conditioning. Cache paths are
validated, but their changing contents are not a reproducibility guarantee.

Retain every attempted cohort's outcome during the work. If a cohort fails or
runs out of walltime, diagnose and prepare a new cohort; never pool its partial
pairs with a later allocation or drop slow samples after seeing timings. Keep a
short failure/retry account in the result and move unresolved bugs to lcls2
issues, with a minimal reproducer or useful diagnostic excerpt.

## Interpret and publish

Analyze each matched workload/topology/site independently. Report individual
sample timings and pairing/order, metric definitions, uncertainty and secondary
timings. Positive paired percentage means candidate slower. An overlapping
interval is inconclusive, not equivalent or a confirmed regression. Do not sum
independently maximized phases or pool profiling timings with clean runs.

Same observer code does not prove equal overhead. The earlier observer study
was inconclusive; do not subtract its point estimates or assume cancellation.
Node-wide NIC traffic is not storage-only traffic, and cold client pages do not
prove cold server/media caches. Report missing measurements as unavailable.

Review implementation and results separately. Publish compact results using
[the repository ownership and publication policy](performance-repository.md):
code and source history in lcls2, results/sample tables and lightweight notes in
psana-performance, bugs/follow-ups in lcls2 issues. Keep a current-run/source link
separate from historical runtime measurements. No new benchmark is implied by a
documentation change or numerical replay.

## PR331 lessons carried into the common template

PR331 used a narrower A/B screen, interactive allocations and task-local caches.
Those needs are now ordinary profile/runtime choices and allocation support in
the shared toolkit. Its queue checks, deadlines, recovery sequence and
campaign-specific numeric thresholds become the plan/review guidance above;
there is no new `screen_policy.py` or PR331 runner to maintain.

The new toolkit is **not** the historical controller that produced PR331's
numbers. That record keeps measured A/B commits and template anchor
`9f809fb08468c232e208dcfeb4d8a1a745f5fc96`, with its documented local adaptations.
Use the consolidated toolkit for future campaigns and explicitly distinguish a
methodological rerun from byte-for-byte historical controller replay. The one-off
CPU-steps crash remains [lcls2#387](https://github.com/slac-lcls/lcls2/issues/387);
successful retries and this consolidation do not establish a fix.
