# Review round 1 response

Reviewed commit: a21b379a79501ac0009610f457215b876a80e4d2.
Claude requested changes. All five findings are accepted and corrected in the
next documentation-only commit; no finding is disputed or deferred.

| Finding | Correction and example |
| --- | --- |
| UPT-R1-F1 | NATIVE.md now links the six required environment keys and optional pinned cache directories, including equal A/B environment and mutable-cache limitations. A pinned CUPY_CACHE_DIR is no longer described as an invalid seventh key. |
| UPT-R1-F2 | Narrowed the support claim: site preparation and campaign execution support interactive shells, while smoke/cleanup/accounting/overhead qualification still require batch. For example, an interactive site capture is not evidence that run_smoke can run there. No untested qualification-driver change was added. |
| UPT-R1-F3 | RUNTIME.md documents capture's deliberate local CuPy-cache override. A successful capture does not mean the separately pinned workload cache was warmed; CUDA_CACHE_PATH remains pinned. |
| UPT-R1-F4 | SITE.md lists all seven prepare_site.SOURCES helpers, including sdf_rank.py. |
| UPT-R1-F5 | Component guidance defers the equivalence margin to the plan; +/-5% is a historical example, not a second fixed policy. |

Validation: local Markdown targets and diff whitespace checked. Runtime/test
sources are unchanged from the reviewed implementation; previous 151-test suite
and 16-test runtime follow-up remain applicable. Re-review is requested for the
corrected documentation and prior findings.
