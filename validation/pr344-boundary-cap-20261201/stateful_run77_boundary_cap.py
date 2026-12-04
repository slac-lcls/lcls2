"""Run 77 with max_events landing EXACTLY on a step boundary (PR #344, R1).

The case no existing check covers. `stateful_run77_capped.py` refuses it --

    if CAP % PER_STEP == 0:
        sys.exit(f'PS_CAP={CAP} lands on a step boundary; ...')

-- so the configuration where the cutoff rule is actually decided has never
run on real data.

Why it is the deciding case. The cap is detected only when the NEXT event is
attempted, so when it lands on a step's last event the following
transition-only packet (EndStep k, BeginStep k+1) is processed while the run
still looks live, and those controls can reach the consumer. Two rules were
possible:

  blanket     a cut run takes completion from the event frontier alone, so
              step k is truncated and step k+1 gets nothing.
  per control count a control if it was delivered before the cut was noticed,
              which would report step k complete.

Per-control was rejected because a control's release time depends on when GPU
submissions retire -- retirement is itself a release site -- so the same data
and cap gave step k either flag depending on device scheduling. The host test
`test_a_cut_runs_step_flags_do_not_depend_on_gpu_retirement` pins that. This
is the same property on real data and a real device.

Expected, for CAP = k * 1000 on run 77's three steps of 1000:

    steps 1 .. k-1   delivered whole      -> hooks, record, complete
    step  k          the frontier step    -> hooks, record, TRUNCATED
    steps k+1 ..     never eligible       -> no hooks, no record
    run_status                            -> incomplete

and that must not change with the stream count, which is what varies the
retirement timing.

  PS_CAP      cap, must be a multiple of 1000 (default 1000)
  PS_STREAMS  execution streams (default 2)
"""
import os
import sys
from functools import partial

from psana import DataSource
from psana.gpu import GpuTask, GpuTaskWorker

CAP = int(os.environ.get('PS_CAP', '1000'))
STREAMS = int(os.environ.get('PS_STREAMS', '2'))
PER_STEP = 1000
FIRST_STEP = 1
N_BINS = 8
RESULTS = {}
SINK = []

if CAP % PER_STEP != 0 or CAP <= 0:
    sys.exit(f'PS_CAP={CAP} must be a positive multiple of {PER_STEP}: this '
             f'check is only about the boundary case')


class StepCounter(GpuTaskWorker):
    def __init__(self, results):
        self.results = results
        self.counts = None
        self.hooks = []

    def begin_run(self, ctx, stream):
        import cupy as cp
        self.counts = ctx.state.zeros((N_BINS,), cp.uint64)

    def begin_step(self, ctx, stream):
        self.hooks.append(('begin_step', ctx.step_scope.index))

    def process(self, batch, stream):
        self.counts[batch.step_scope.index] += batch.size

    def end_step(self, ctx, stream):
        k = ctx.step_scope.index
        self.hooks.append(('end_step', k))
        ctx.emit('cube', key='events', count=self.counts[k:k + 1])

    def end_run(self, ctx, stream):
        import cupy as cp
        self.results[ctx.stream_index] = (ctx.run_status,
                                          cp.asnumpy(self.counts).tolist(),
                                          self.hooks)

    def close(self):
        self.counts = None


ds = DataSource(exp='mfx100852324', run=77,
                dir='/sdf/data/lcls/ds/prj/public01/xtc',
                detectors=['jungfrau', 'timing'], gpu_det='jungfrau',
                gpu_fn=GpuTask(factory=partial(StepCounter, RESULTS),
                               inputs=['jungfrau.raw'],
                               state_bytes_per_stream=1 << 20,
                               aggregate_outputs={'cube': {'count': 'sum'}},
                               aggregate_sink=SINK.append),
                n_gpu_streams=STREAMS, max_events=CAP)
run = next(ds.runs())
n_events = sum(1 for _ in run.events())

# The cap fills steps FIRST_STEP .. frontier_step entirely; the frontier step
# is the last one with eligible events, and it is the truncated one.
frontier_step = FIRST_STEP + CAP // PER_STEP - 1

print(f'BOUNDARY77 cap={CAP} streams={STREAMS} events={n_events} '
      f'instances={len(RESULTS)} frontier_step={frontier_step}', flush=True)

scopes_hooked = set()
status_ok = True
for i in sorted(RESULTS):
    status, counts, hooks = RESULTS[i]
    print(f'BOUNDARY77 stream={i} status={status} counts={counts[:5]}', flush=True)
    print(f'BOUNDARY77 stream={i} hooks={hooks}', flush=True)
    scopes_hooked |= {k for _, k in hooks}
    status_ok &= status == 'incomplete'

steps = [r for r in SINK if r.begin_ts is not None]
flags = [(r.fields['count'].tolist(), r.complete, r.truncated) for r in steps]
print(f'BOUNDARY77 n_step_records={len(steps)} step_records={flags}', flush=True)

failures = []
if n_events != CAP:
    failures.append(f'delivered {n_events} events, expected exactly {CAP}')
if not status_ok:
    failures.append('a capped run must finalize as incomplete on every stream')

# One record per eligible step, and no more: a step past the frontier getting
# hooks or output is the original R1 defect.
want_records = frontier_step - FIRST_STEP + 1
if len(steps) != want_records:
    failures.append(f'{len(steps)} step records, expected {want_records} '
                    f'(steps {FIRST_STEP}..{frontier_step})')
beyond = {k for k in scopes_hooked if k > frontier_step}
if beyond:
    failures.append(f'hooks ran for ineligible scopes {sorted(beyond)}')

# The frontier step is truncated; every step before it is complete.
if steps:
    if steps[-1].truncated is not True:
        failures.append(f'the frontier step (scope {frontier_step}) must be '
                        f'truncated under a cap landing on its last event; '
                        f'got truncated={steps[-1].truncated}')
    if steps[-1].complete is not False:
        failures.append(f'the frontier step must not be reported complete; '
                        f'got complete={steps[-1].complete}')
    if not all(r.complete for r in steps[:-1]):
        failures.append('every step before the frontier must be complete: '
                        f'{[r.complete for r in steps[:-1]]}')
    total = sum(r.fields['count'].tolist()[0] for r in steps)
    if total != CAP:
        failures.append(f'step records account for {total} events, expected {CAP}')

if failures:
    print(f'BOUNDARY77 FAIL ({len(failures)})', flush=True)
    for x in failures:
        print(f'BOUNDARY77   {x}', flush=True)
    sys.exit(1)
print('BOUNDARY77_PASS', flush=True)
