# I/O decoupling follow-up evidence, 2026-11-28

Compact reference copies for the report update. Original campaign evidence and execution scripts are unchanged. No new GPU jobs were run for this report. Large native results, traces and input remain at source paths and are subject to retention.

- [B results](B-results.md) and [C results](C-results.md): accepted rates, correctness, placement and qualifications. Historical next-step statements are preserved as originally written; the new follow-up report is current.
- D*: [one-node summary](D-n01-summary.json), [two-node summary](D-n02-summary.json), [two-node verification](D-n02-verification.json). User dropped D after these passed runs; no four-node run. D/B is not an isolated MPI-overhead estimate.
- SDF: [reviewed source report](SDF-results.md), [48 sample rows](SDF-runs.csv), [summary](SDF-summary.json), [local import verification](SDF-import-verification.json), [provenance](SDF-provenance.json), [source review](SDF-source-review.json). All2073 packet hashes and48rates/12cells/9anchors/112cachegates were previously reconciled. Source review is distinct from the new report review.
- [Source paths and SHA256](sources.json) bind each unmodified copied source. Copied Markdown retains original-layout links; use its source path in this manifest for navigation. SDF absolute source paths describe another host and need not exist on Perlmutter. The SDF packet is a reference snapshot; execute no archived launchers.

B accepted jobs62014312/62016270/62017087. A/C accepted jobs62044904/62051653/62052765. D* jobs62168516/62172454; exact host-controller CV-rounding fix reviewed at244a6e284849ee66b7d8bb85e66a4d4ac9ce26ce; frozen GPU executable91601d9570c1e2c9e86d9eba1bbf5bbcf9a88d86. SDF jobs47288926/47313914/47358696, source-reviewed reportab2554cd574889f7e53faea50964d7ab9ffaaba2. All accepted allocations completed0:0. Primary throughput excludes acceptance, warmup, profiling and setup.
