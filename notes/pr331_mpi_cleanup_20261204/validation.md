# PR331 cleanup integration validation

Port both distinct-rank cleanup fixes without importing unrelated master code.
Keep `unchecked_ebs`/`unchecked_bds` separate from `owed_requests`: the first
tracks peers still needing a transition check, the second tracks follow-ups
expected after nonempty final-transition replies.

Example: A receives final transitions and sends A-again before B first requests.
A-again consumes A's owed request but does not count as checking B. B still gets
its final transitions, B-again is consumed, then A and B each get one terminator.
The EB case also covers a BD whose final transitions arrived in normal batching.

PR #331 requires every nonempty EB reply to retain the two-packet SMD/GPU
envelope. Cleanup wraps repacked transitions with an empty GPU packet, as before;
zero-byte termination remains empty. The regression decodes using the actual
BD decoder and independently checks the envelope so legacy compatibility cannot
silently accept an unwrapped packet.

| Check | Result |
|---|---|
| Fresh native build and installed/source node.py comparison | Passed |
| Focused cleanup tests | 288 passed: 72 SMD0, 216 EB |
| Full `psana/psana/tests/` | 1,869 passed, 561 skipped, 8 deselected |
| Explicit `psana/psana/tests/byhand_*` | 9 passed |
| Original PR331 node.py negative control | 35 failed, 253 passed (expected) |
| Missing cleanup envelope negative control | 54 failed, 234 passed (expected) |

The deterministic tests exercise the real start methods and transition packing
with controlled request timing, 1–4 peers, queued/eager/delayed/reverse arrival,
empty/data/final batches, ordinary/explicit destinations, and two runs. They
assert final transitions, exactly one terminator per peer and no leftover
requests. The new real MPI byhand tests use 1 EB and 1–4 BDs over two runs,
stagger requests and assert final EndStep/EndRun on every BD and ten total events.

Native build and all required suites completed successfully. GPU hardware
execution was not performed; existing suite skips/deselections remain visible.
This correction changes MPI cleanup bookkeeping, not CUDA kernels, GPU batch
ABI, routing, allocation or lifetimes. It does not establish that all of PR331
is ready for merge. Separate protocol findings remain tracked in #379–#383.
The standalone master version is PR #385; its seven calibration-fixture test
failures are a separate, explicitly documented baseline limitation.

The coordinator ran these checks; the restricted independent reviewer receives
this evidence but cannot run tests or recompute artifact hashes. Raw output is
kept separately; validation-receipts.json records its XML hashes and counts.

## Reproduction

After building and activating this checkout:

```bash
python -m pytest -q psana/psana/tests/test_smd0_cleanup.py psana/psana/tests/test_eb_cleanup.py
python -m pytest -q psana/psana/tests/
python -m pytest -q psana/psana/tests/byhand_*
```

For the first negative control, substitute node.py from the PR331 base
`b36935d895c796f100fb97516ff5da97c53c3dd9` in memory before running the focused
tests. For the second, substitute only `repacked` for
`self.pack(repacked, bytearray()) if repacked else repacked` in EB cleanup.
Neither control changes the tested production checkout.

Observed failures with original cleanup include `Receive would block: no EB
can send a request`, `Response without received request`, and missing final
transitions on BDs. Without the envelope, the explicit assertion that the
second outer packet is empty fails (a second transition is misread as GPU data).
