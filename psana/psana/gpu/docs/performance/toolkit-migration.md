# Toolkit migration and interim campaigns

The maintained destination is `slac-lcls/lcls2:features/psana2-gpu`. This migration
is proposed for human review; do not assume it is merged merely because this file
is present in a task checkout. PR [363](https://github.com/slac-lcls/lcls2/pull/363)
has merged into `results/psana2-gpu-scaling` and already enables the two-repository
publication workflow.

## Start a campaign while migration review is pending

1. Use the results-branch toolkit at full commit
   `2dea3b922c5163f7cb4b59f5d6fb9c1ed1fc6f13`, or an explicitly reviewed successor.
   Read its `psana/psana/gpu/docs/performance/templates/pr-performance-handoff.md`.
2. Develop needed template/runner changes on an lcls2 task branch based on that
   toolkit. Review and commit them, then pin that final toolkit SHA H independently
   of runtime baseline A and candidate B. Apply the same frozen toolkit to both.
3. Follow the existing site qualification and correctness -> A/A -> A/B gates.
   A campaign needs its own workload, PR/revisions and compute authorization.
4. Export the exact executed bundle and evidence to an explicit checkout of
   `slac-lcls/psana-performance`, following its record format and archive checks.
   Do not add the new campaign record to the lcls2 results branch.

The pending migration does not block this procedure. A campaign already frozen
at H continues with H even if the feature migration merges during execution.
Do not silently switch scripts halfway through a comparison.

## Merge and later transition

Before merging this migration, compare any toolkit changes made on the results
branch since the source snapshot and port applicable fixes with their review/test
evidence. Future campaign-specific changes should name their source H so reviewers
can identify these updates. Revalidate the final migration against the then-current
feature head. This PR must not overwrite concurrent toolkit work.

Once adopted, start new toolkit changes from `features/psana2-gpu`. Keep existing
results-branch scripts and records intact; retirement should be a separate explicit
step after active campaigns and outstanding toolkit changes are accounted for.
There is no deletion, branch freeze or automatic migration-PR merge here.

## Extraction scope and validation

Source: merged results commit `2dea3b922c5163f7cb4b59f5d6fb9c1ed1fc6f13`.
Target baseline: `546764e0338225d026faa29627297a4a390d3396`.
The [source inventory](toolkit-migration/source.json) records the extracted paths, source and imported hashes, and deliberate edits
after extraction.
All 26 regression Python files and the default profile are byte-identical to that
source. Existing benchmark families already match and are not recopied. The toolkit
uses local sibling helpers and the selected installed psana runtime; its tests also
read the existing `psexp/transitionid.py`. No executable helper under `notes/` is
required by this toolkit. Historical notes referenced by documentation link to the
pinned psana-performance archive instead of being imported into the feature branch.

The legacy manifest scaffold, campaign archives, result catalog and archive-analysis
tools are excluded. Publication schemas and offline archive checks belong to
psana-performance. The shipped profile's qualification flags remain false; migration
tests establish tooling behavior, not native or scientific acceptance. Hardware/site
limitations in the handoff remain in force.

The toolkit documents Python 3.9+ support; this migration was validated on
Python 3.11 only. Run its CPU-only tests from the repository root:

```bash
python3 -B -m unittest discover -s psana/psana/gpu/scripts/performance/regression -p 'test_*.py' -v
```

The campaign toolkit, handoff templates and migration review evidence are
source-checkout assets. Meson excludes `gpu/scripts/performance`,
`gpu/docs/performance/templates` and `gpu/docs/performance/toolkit-migration`
from the installed Python package. Run campaigns from the pinned lcls2 checkout.
The [packaging check](toolkit-migration/packaging-validation.json) executes the
actual `install_subdir` statement against the full Python source tree in temporary
prefixes: only these directories are removed and all retained files are
byte-identical. This checks installation selection, not a native or wheel build.
The adjacent `verify_install_exclusions.py` records the one-off verification;
its before/after comparison uses the same current source tree with the old and
new install statements, so evidence file counts depend on when it is run.
