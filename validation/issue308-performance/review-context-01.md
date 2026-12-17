Review the issue308 performance plan/handoff at the supplied commit, not a new
runtime implementation. Scope: validation/issue308-performance/{plan.md,TASK.md,
bootstrap.sh}, and consistency with validation/issue308-correctness and the PR
draft. Baseline source for this documentation change is 8a560b9f0. No performance
measurements or executed native qualification are claimed.

User now accepts the two known CPU slow failures and authorizes performance
testing plus a Perlmutter transfer if no suitable SDF resources. They previously
authorized this independent Claude review loop and source/context sharing.
Stock KvikIO, no adoption of experimental C, and FIFO refill/delivery are fixed.

Read the common toolkit at this separate frozen worktree as needed:
/sdf/scratch/users/m/monarin/agent-work/lcls2/issue308-recovery/performance-toolkit-aa9d283
Toolkit SHA aa9d283d758e42bc68d65aaac22fbae77a9d3559. Especially review its common
campaign guide, NATIVE.md, RUNTIME.md, SITE.md, native_contract.py and component
guidance for mismatched assumptions. Files are under psana/psana/gpu/{docs,
scripts}/performance. The native guard is limited to one stream/8GiB/run51/A100.

Independent facts established by the coordinator: Ampere exclusive 4h test-only
estimate starts 2026-12-18 00:55:47 Pacific; no actual job submitted. Ada L40S is
not supported by current H. SSH to Perlmutter worked; SCRATCH and parent ownership
verified; canonical repo has baseline commit; prior private run51 directory and
build Python exist. Canonical unrelated untracked files must remain untouched.
No full input hashes, Iris balance or native test were run there yet.

Check that the proposed first screen and two-stream extension distinguish scope,
qualification and acceptance honestly; statistical/cache/cleanup semantics agree
with H; no hidden runtime/data mutation is authorized by bootstrap; baseline,
candidate and H identity are distinct and reproducible; pending resource and
component evidence cannot accidentally be asserted passed. Evaluate whether the
handoff is adequate for the next task to proceed without reviving C or inventing
an issue-specific controller. Do not demand new runtime tests for a doc-only
handoff or treat missing performance evidence as claimed success.

Give concise concrete examples for substantive findings within existing schema
fields. Distinguish a current error from a proposed change and actual evidence
from unexecuted reasoning. Do not prime toward approval; report blockers and
uncertainties. Do not edit files, launch jobs or delegate another review.
