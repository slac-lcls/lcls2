# Plan response

- NSIGHT-PLAN-01: accepted. Flush synchronizes producer before yielding; copy and
  exact input-derived check occur inside that ownership window, after both submits.
- NSIGHT-PLAN-02: accepted with clarified scope. Fixed per-pair API/kernel timing
  criteria and contamination checks in the critical submission interval. Expected
  retirement/copy/drain waits after both submits are permitted and labeled.
  Device results remain unverified until profiles are actually run and inspected.
- NSIGHT-PLAN-03: accepted. FIFO drain plus default-stream drain every pair.
- NSIGHT-PLAN-04: accepted. Explicit null context, pinned default-stream environment,
  recorded handles/env, both kernels warm. clockRate yields approximate durations;
  actual device kernel durations must be read from the timeline (DVFS can vary).
- NSIGHT-PLAN-05: accepted. Full Git source snapshot, explicit source package shim
  with same native fallback, import hashes, runtime submit AST barrier check.
