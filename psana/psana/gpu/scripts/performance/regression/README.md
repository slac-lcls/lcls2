# Common performance toolkit

Start with the [common campaign guide](../../../docs/performance/templates/pr-regression.md).
It owns the campaign policy, plan, variable choices and compact publication
requirements. There is one maintained toolkit in lcls2; historical campaign
copies are not alternative runners. The shipped `profile.json` is a blocked
run51 example, not a mandatory six-case plan or an execution-ready profile.

This controller handles profile freezing, balanced paired scheduling, process
isolation/timeouts, receipt checks and statistical summaries. The native raw
adapter has an explicitly limited run51/A100 contract. Different detectors,
private APIs, settings or sites require verified support in this common toolkit;
Markdown choices alone cannot qualify them.

## Commands and frozen configuration

Requires Python 3.9+ and its standard library. From this directory:

```bash
python -B select_site.py
python -B campaign.py prepare /absolute/profile.json /new/scratch/campaign
```

Use the detected cluster unless the task requests another. Recheck identity at
the destination; the example's `site` is not a routing default. See [SDF.md](SDF.md).

`prepare` refuses an existing destination, copies explicitly listed artifacts,
resolves relative artifact paths against the submitted JSON, and records profile,
controller and schedule identities. It does not copy the controller or discover
transitive imports. Freeze the full needed toolkit at an immutable lcls2 commit
and execute the identical controller throughout. The adapter command is an argv
array with absolute executable/script paths and standalone `{request}` and
`{result}` tokens; there is no shell interpolation. Prepare again in a new
directory after changing configuration.

Inside a qualified compute allocation, using that frozen controller:

```bash
python -B campaign.py execute /scratch/campaign correctness
python -B campaign.py execute /scratch/campaign aa
python -B campaign.py execute /scratch/campaign ab
python -B campaign.py summarize /scratch/campaign ab
```

The controller never submits jobs. `aa_policy` defaults to `required` for old and
new profiles: passing correctness precedes A/A, and equivalent A/A precedes A/B.
A scoped study may instead predeclare `aa_policy: omitted` plus a nonempty
`aa_omission_reason`; omit the `aa` command in that case. The plan has no A/A
samples and executing/summarizing A/A is rejected, not reported as passed. A/B
still requires correctness, a complete cohort and unchanged allocation/placement.
The numerical summary includes the A/A policy and omission reason; an equivalent
loop interval does not certify an omitted noise check. Every selected case and
pair is required. `profile` is diagnostic after correctness and is not clean
performance timing. Choose the `cases` list in configuration rather than forking
the scheduler; unsupported native cases still fail explicitly.

Each phase gets a new directory. Failed or interrupted execution cannot be
silently overwritten/resumed. Each native process receives a request and returns
a result; argv, exit code and external wall time remain in the working directory.
The controller checks exact settings, input identity, finite positive timing,
local distinct evidence files, accepted hashes, cache state and stable placement.
A new allocation requires a new cohort. These integrity checks do not establish
the truth of arbitrary adapter assertions; review and native qualification do.

## Analysis and publication

The summary reports primary loop time and secondary setup/first-batch/process
comparisons separately. Positive paired percentage means candidate slower.
It uses mean paired percentage changes and a two-sided 95% Student-t interval
with rounded tabulated critical values and a predeclared symmetric margin.
Inside the margin is equivalent; entirely above/below is regression/improvement;
overlap is inconclusive. Overall `not-equivalent` does not imply regression.
Do not pool different cells/sites, sum independently maximized phases or claim
that six pairs establish universal performance. `network_samples` retain per-case
RX/TX and selected-byte ratios; node-wide traffic is not storage-only attribution.

Publish results, individual samples and lightweight reproduction notes in
psana-performance, linking immutable lcls2 toolkit and runtime commits. Follow
[the compact publication policy](../../../docs/performance/templates/performance-repository.md),
including its explicit destination-schema migration dependency. Full working
logs, exact copied bundles and every review transcript are not default exports.
A new toolkit revision does not relabel historical benchmark provenance.

## Native preparation references

The same raw adapter dispatches to Perlmutter/Cray MPICH and SDF/Open MPI; its
historical `perlmutter_adapter.py` filename is not a reason to duplicate it.
Hardware qualification is specific to the measured runtime pair/site. Earlier
receipts do not automatically qualify current code. In particular, the maintained
SDF runtime/site capture, smoke/accounting and worker paths still need full
native campaign qualification beyond the earlier launch/NIC and cleanup probes.

- [NATIVE.md](NATIVE.md): supported raw workload and adapter/result checks.
- [PREPARE.md](PREPARE.md): input identity and private staging.
- [RUNTIME.md](RUNTIME.md): isolated builds, explicit runtime/cache environment.
- [SITE.md](SITE.md): batch/interactive site capture and placement checks; campaign
  execution supports either shell, while the qualification drivers below still
  require a batch shell.
- [CLEANUP.md](CLEANUP.md): bounded disposable launcher/cleanup checks.
- [SMOKE.md](SMOKE.md) and [ACCOUNTING.md](ACCOUNTING.md): native work and input/cache/traffic checks.
- [OVERHEAD.md](OVERHEAD.md): observer diagnostics, whose recorded estimates remain inconclusive.

Use [component guidance](../../../docs/performance/templates/component-regression.md)
to select required bounds in the plan. The controller does not automatically gate
all component counters; its loop verdict is only part of a campaign conclusion.

Run offline toolkit tests from this directory:

```bash
python -B -m unittest discover -s . -p 'test_*.py'
```

Synthetic tests and mocked scheduler probes are not real MPI/GPU qualification.
