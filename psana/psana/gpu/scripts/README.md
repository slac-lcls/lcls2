# GPU tools

| Family | Role |
| --- | --- |
| [performance/regression](performance/regression/README.md) | Maintained campaign controller, adapters, preparation helpers and unit tests |
| [jf_scaling](jf_scaling/) | Scaling harness and CPU contract tests |
| [stage1_regression](stage1_regression/) | Stage-1 validation harness |
| [stage5c](stage5c/) | Experimental harness |
| [feespec_bulk_benchmark](feespec_bulk_benchmark/) | Feespec benchmark tools |

Use the [campaign handoff](../docs/performance/templates/pr-performance-handoff.md)
and [migration guide](../docs/performance/toolkit-migration.md) for new campaigns.
Maintained tools stay in lcls2; reports and frozen historical execution packages
live in [psana-performance](https://github.com/slac-lcls/psana-performance).
Existing results-branch records remain available during the transition.

Read-only diagnostics such as preview_stream_read_plan.py and complexity_inventory.py
remain tools, not throughput tests. Public examples stay in [examples](../examples/).
