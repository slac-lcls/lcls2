"""Real MFX DataSource pipeline probe, common to independent A/B installations."""
import argparse
import ast
from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

import numpy as np
from support import imported_sources, loaded_native_objects, support_hash

EXP = 'mfx100848724'
RUN = 51
DIRECTORY = '/pscratch/sd/p/psdatmgr/psdm/mfx/mfx100848724/xtc'
DELAY = r'''
extern "C" __global__ void hold_sum(unsigned long long* out,
                                  unsigned long long ticks) {
    unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
    out[blockIdx.x] += 0ULL;
}
'''
BACKGROUND = r'''
extern "C" __global__ void default_background(unsigned int* out,
                                            unsigned long long ticks) {
    unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
    out[0] = 73;
}
'''


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--directory', default=DIRECTORY)
    p.add_argument('--events', type=int, default=120)
    p.add_argument('--budget-gib', type=float, default=1.46)
    p.add_argument('--pinned-mib', type=int, default=64)
    p.add_argument('--slot-ms', type=float, default=250)
    p.add_argument('--background-ms', type=float, default=500)
    p.add_argument('--reference', type=Path)
    p.add_argument('--reference-only', action='store_true')
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    assert a.budget_gib == config['gpu_memory_budget_gb']
    assert a.pinned_mib << 20 == config['gpu_d2h_pinned_bytes']
    assert a.slot_ms == config['slot_ms']
    assert a.background_ms in (config['stress_background_ms'], config['natural_background_ms'])
    if not (60 <= a.events <= 200 and a.events % 20 == 0 and
            0 < a.budget_gib <= 4 and 1 <= a.pinned_mib <= 256 and
            0 <= a.slot_ms <= 1000 and 0 <= a.background_ms <= 1000):
        p.error('require 60..200 events in batches of20, budget (0,4]GiB, pinned1..256MiB, delays0..1000ms')
    return a


def ds_kwargs(a):
    return dict(exp=EXP, run=RUN, dir=a.directory, detectors=['jungfrau'],
                max_events=a.events, batch_size=20, skip_calib_load='all', log_level='WARNING')


def reference(a):
    from psana import DataSource
    ds = DataSource(**ds_kwargs(a))
    run = next(ds.runs())
    detector = run.Detector('jungfrau')
    values = []
    for evt in run.events():
        raw = detector.raw.raw(evt)
        assert raw is not None and raw.shape == (32, 512, 1024)
        values.append([int(evt.timestamp), int(np.sum(raw, dtype=np.uint64))])
    assert len(values) == a.events and len({v[0] for v in values}) == a.events
    a.output.write_text(json.dumps(dict(exp=EXP, run=RUN, directory=a.directory,
        events=a.events, shape=[32,512,1024], dtype='uint16', values=values,
        install=json.loads(a.manifest.read_text())['install']), indent=2)+'\n')


class Trace:
    """NVTX plus host observations; wrappers never change pipeline scheduling."""
    def __init__(self, a, cp):
        self.a, self.cp = a, cp
        self.sequence = 0
        self.planned_events = 0
        self.plans, self.submissions, self.calls, self.managers = [], [], [], []
        self.fallbacks = self.peak_pinned = self.pressure_trims = self.pressure_breaks = 0
        self.destinations, self.setup = [], []
        self.active = None
        self.originals = []
        self.background = cp.RawKernel(BACKGROUND, 'default_background')
        self.scratch = cp.empty(1, dtype=cp.uint32)
        self.background_ticks = np.uint64(a.background_ms * cp.cuda.runtime.getDeviceProperties(0)['clockRate'])
        self.background.compile()

    @contextmanager
    def mark(self, name):
        self.cp.cuda.nvtx.RangePush(name)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - start
            self.cp.cuda.nvtx.RangePop()
            self.calls.append(dict(name=name, host_ms=elapsed/1e6))

    def patch(self, cls, name, factory):
        original = getattr(cls, name)
        self.originals.append((cls, name, original))
        setattr(cls, name, factory(original))

    def install(self):
        from psana.gpu.gpu_events import GpuEventManager as Manager
        from psana.gpu.gpu_stream import EventPool
        from psana.gpu.gpu_d2h import PublicationD2H, HostResult
        def setup(original):
            @functools.wraps(original)
            def call(manager, *args, **kwargs):
                result = original(manager, *args, **kwargs)
                self.managers.append(manager)
                self.setup.append(dict(fixed_bytes=manager._gpu_budget.committed(),
                    capacity=manager._admission_capacity, budget_bytes=manager._gpu_budget.limit(),
                    pinned_cap=manager.dsparms.gpu_d2h_pinned_bytes))
                return result
            return call
        self.patch(Manager, '_setup_gpu_pipeline', setup)
        def split(original):
            @functools.wraps(original)
            def call(manager, view, *args, **kwargs):
                with self.mark('ds/plan'):
                    result = original(manager, view, *args, **kwargs)
                parser = manager.gpu_xtc_parser.estimate_batch_bytes(1)
                events = manager._event_memory(view)
                costs = [dict(read=sum(n for _,n in e.streams), prepared=e.detector_bytes,
                              parser=len(e.streams)*parser) for e in events]
                self.plans.append(dict(batch=int(manager._input_batch_id), events=view.header.n_events,
                    first_event=self.planned_events, sizes=[s.n_events for s in result], costs=costs,
                    budget_bytes=manager._gpu_budget.limit(), committed=manager._gpu_budget.committed(),
                    held=manager._gpu_budget._held, admission_capacity=manager._admission_capacity,
                    per_slot_target=manager._subbatch_budget_bytes))
                self.planned_events += view.header.n_events
                return result
            return call
        self.patch(Manager, '_split_subbatches', split)
        for method, label in (('_issue_gpu_read','issue'),('_wait_gpu_read','wait')):
            def factory(original, label=label):
                @functools.wraps(original)
                def call(manager, owner, *args, **kwargs):
                    sb = owner if label=='issue' else owner.subbatch
                    slot = args[0] if label=='issue' else owner.slot.slot_id
                    name=f'ds/{label}/batch{manager._input_batch_id}/slot{slot}/n{sb.n_events}'
                    from psana.gpu.gpu_budget import GpuMemoryPressureError
                    try:
                        with self.mark(name):
                            return original(manager, owner, *args, **kwargs)
                    except GpuMemoryPressureError:
                        self.pressure_breaks += 1
                        raise
                return call
            self.patch(Manager, method, factory)
        def submit(original):
            @functools.wraps(original)
            def call(manager, sb, owner, envelopes):
                seq = self.sequence
                # All reads for this submission have already completed. Inject
                # immediately before slot1's submit so KvikIO cannot absorb the
                # intended barrier before it reaches EventPool.submit.
                assert owner.ready
                if owner.slot.slot_id==1 and self.a.background_ms:
                    with self.mark(f'inject/default_background/before_submit{seq}'), self.cp.cuda.Stream.null:
                        self.background((1,), (1,), (self.scratch, self.background_ticks))
                row = dict(seq=seq, phase='warmup' if seq<4 else 'measure',
                    batch=int(owner.batch_id), slot=owner.slot.slot_id, events=sb.n_events,
                    read_bytes=sb.total_read_bytes,
                    active_slots=manager.event_pool.active_count,
                    reserved_slots=manager.event_pool.reserved_count,
                    background_pending_before=not self.cp.cuda.Stream.null.done)
                name=f'{row["phase"]}/submit{seq}/batch{row["batch"]}/slot{row["slot"]}/n{sb.n_events}'
                self.active = row
                with self.mark(name):
                    result = original(manager, sb, owner, envelopes)
                row['stream'] = result.stream.ptr
                row['background_pending_after'] = not self.cp.cuda.Stream.null.done
                row['host_ms'] = self.calls[-1]['host_ms']
                self.submissions.append(row)
                self.active = None
                self.sequence += 1
                return result
            return call
        self.patch(Manager, '_submit_gpu', submit)
        for cls, method, label in ((EventPool,'submit','pool/submit'),
                (EventPool,'begin_retire_next','pool/retire_begin'),
                (EventPool,'finish_retire_next','pool/retire_finish'),
                (PublicationD2H,'enqueue','d2h/enqueue'), (HostResult,'get','d2h/host_get')):
            def factory(original, label=label):
                @functools.wraps(original)
                def call(obj, *args, **kwargs):
                    with self.mark(label):
                        return original(obj, *args, **kwargs)
                return call
            self.patch(cls, method, factory)
        def destination(original):
            @functools.wraps(original)
            def call(delivery, shape, dtype, nbytes):
                before = delivery.pinned_bytes
                result = original(delivery, shape, dtype, nbytes)
                self.destinations.append(dict(seq=None if self.active is None else self.active['seq'],
                    nbytes=nbytes, new_block=delivery.pinned_bytes>before,
                    fallback=bool(nbytes) and result[1] is None,
                    reuse=bool(nbytes) and result[1] is not None and delivery.pinned_bytes==before))
                self.peak_pinned = max(self.peak_pinned, delivery.pinned_bytes)
                self.fallbacks += int(bool(nbytes) and result[1] is None)
                return result
            return call
        self.patch(PublicationD2H, '_destination', destination)
        def trim(original):
            @functools.wraps(original)
            def call(manager, *args, **kwargs):
                self.pressure_trims += 1
                return original(manager, *args, **kwargs)
            return call
        self.patch(Manager, '_trim_gpu_caches', trim)

    def restore(self):
        for cls, name, original in reversed(self.originals):
            setattr(cls, name, original)


def main():
    a = arguments()
    manifest = json.loads(a.manifest.read_text())
    import psana
    from psana import DataSource
    # Check normal installed import bytes before any instrumenting wrappers.
    imported_sources(manifest)
    loaded_native_objects(manifest)
    if a.reference_only:
        reference(a)
        return
    assert a.reference is not None
    expected = json.loads(a.reference.read_text())
    assert (expected['exp'],expected['run'],expected['events'],expected['directory']) == (EXP,RUN,a.events,a.directory)
    import cupy as cp
    import kvikio
    from psana.gpu import GpuTask
    from psana.gpu.gpu_stream import EventPool
    tree = ast.parse(textwrap.dedent(inspect.getsource(EventPool.submit)))
    barrier = any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr=='synchronize' and isinstance(n.func.value,ast.Name)
        and n.func.value.id=='null' for n in ast.walk(tree))
    assert barrier == manifest['expected_null_barrier']
    cp.cuda.Device(0).use()
    props = cp.cuda.runtime.getDeviceProperties(0)
    delay = cp.RawKernel(DELAY, 'hold_sum')
    delay.compile()
    ticks = np.uint64(a.slot_ms * props['clockRate'])
    trace = Trace(a, cp)
    trace.install()
    def process(batch, stream):
        assert cp.cuda.get_current_stream().ptr == stream.ptr
        with trace.mark(f'user/process/n{batch.size}'):
            raw = batch.input('jungfrau.raw')
            assert raw.shape == (batch.size,32,512,1024)
            sums = raw.sum(axis=(1,2,3), dtype=cp.uint64)
            batch.publish('raw_sum', sums)
            delay((batch.size,), (1,), (sums, ticks))
    settings = dict(ds_kwargs(a), gpu_det=['jungfrau'], n_gpu_streams=2,
        gpu_memory_budget_gb=a.budget_gib, gpu_d2h_pinned_bytes=a.pinned_mib << 20,
        gpu_bulk_read=False, gpu_d2h_chunk_size=0)
    values = []
    ds = DataSource(**settings, gpu_fn=GpuTask(process, ['jungfrau.raw']))
    run = next(ds.runs())
    cp.cuda.runtime.deviceSynchronize()
    cp.cuda.profiler.start()
    try:
        with trace.mark('datasource/full_event_loop'):
            for evt in run.events():
                with trace.mark('cpu/consume'):
                    values.append([int(evt.timestamp), int(evt.gpu.get('raw_sum').on_cpu)])
        with trace.mark('harness/final_background_drain'):
            cp.cuda.Stream.null.synchronize()
    finally:
        cp.cuda.profiler.stop()
        trace.restore()
    assert values == expected['values'], 'GPU output timestamps/sums differ from CPU DataSource'
    assert trace.managers and all(m._closed for m in trace.managers)
    assert all(m.event_pool.active_count==0 and m._gpu_budget._held==0 for m in trace.managers)
    assert all(p['sizes']==[10,10] for p in trace.plans), trace.plans
    assert all(s['events']==10 for s in trace.submissions)
    assert len(trace.submissions)==a.events//10
    assert trace.fallbacks==0, 'publication fell back to blocking copy'
    assert trace.pressure_trims==trace.pressure_breaks==0, 'budget pressure interrupted admission'
    assert all(not d['new_block'] and not d['fallback'] for d in trace.destinations if d['seq']>=4)
    assert any(d['reuse'] for d in trace.destinations if d['seq']>=4)
    for slot in (0,1):
        sizes=[s['read_bytes'] for s in trace.submissions if s['slot']==slot]
        assert all(n<=sizes[0] for n in sizes), 'read buffer requires replacement growth'
    result = dict(revision=manifest['revision'], null_barrier=barrier, install=manifest['install'],
        psana=psana.__file__, settings=settings, slot_ms=a.slot_ms, background_ms=a.background_ms,
        reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        support_sha256=support_hash(), config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
        imports=imported_sources(manifest), native_imports=loaded_native_objects(manifest),
        device=str(props['name']), cupy=cp.__version__, kvikio=dict(version=kvikio.__version__, path=kvikio.__file__), cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        io_paths=[m.gpu_reader.io_path for m in trace.managers],
        plans=trace.plans, submissions=trace.submissions, calls=trace.calls,
        setup=trace.setup, destinations=trace.destinations, pressure_breaks=trace.pressure_breaks,
        peak_publication_pinned_bytes=trace.peak_pinned, blocking_publication_fallbacks=trace.fallbacks,
        pressure_trims=trace.pressure_trims, values=values, correctness_passed=True,
        timeline_verdict='uninspected; distinguish warmup, I/O, retirement and default-stream barrier',
        environment={k:os.environ.get(k) for k in ('PS_PARALLEL','CUPY_CUDA_PER_THREAD_DEFAULT_STREAM',
            'CUDA_LAUNCH_BLOCKING','CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH')})
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('imports','native_imports','calls','values','plans')},indent=2))


if __name__ == '__main__':
    main()
