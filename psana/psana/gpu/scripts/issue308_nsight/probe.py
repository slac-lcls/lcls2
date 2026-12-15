"""Two-slot EventPool probe; invoked against a frozen source tree by compare.py."""
import argparse
import ast
from contextlib import contextmanager, closing
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import textwrap
from types import ModuleType, SimpleNamespace as NS

import numpy as np


SLOT_CODE = r'''
extern "C" __global__ void slot_work(const unsigned short* raw,
    unsigned int* out, unsigned long long ticks) {
    unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
    out[0] = (unsigned int)raw[300] + 1;
}
'''
BACKGROUND_CODE = r'''
extern "C" __global__ void default_background(unsigned int* out,
    unsigned long long ticks) {
    unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
    out[0] = 73;
}
'''


class UserCallback:
    """Host-only construction; CUDA work/allocation happens in the callback."""

    def __init__(self, ticks):
        self.ticks = np.uint64(ticks)
        self.kernel = None

    def __call__(self, batch, stream):
        import cupy as cp
        assert cp.cuda.get_current_stream().ptr == stream.ptr
        if self.kernel is None:  # First warmup invocation, outside capture.
            self.kernel = cp.RawKernel(SLOT_CODE, 'slot_work')
        raw = batch.input('camera.raw')
        assert batch.size == 1
        out = cp.empty((batch.size,), dtype=cp.uint32)
        batch.publish('value', out)  # Register ownership before launching.
        self.kernel((1,), (1,), (raw, out, self.ticks))  # Inherits slot stream.


def bootstrap(runtime, native):
    """Source isolation shim, not an installed-package/DataSource test."""
    sys.path.insert(0, str(native))
    package = ModuleType('psana')
    package.__path__ = [str(runtime / 'psana/psana'), str(native / 'psana')]
    sys.modules['psana'] = package
    os.environ['PS_PARALLEL'] = 'none'


def imported_sources(runtime, native, manifest):
    result = {}
    for name, module in sorted(sys.modules.items()):
        if not (name == 'psana' or name.startswith('psana.') or
                name == 'test_batched_gather'):
            continue
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix == '.py':
            relative = str(path.relative_to(runtime))  # Reject another source tree.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if manifest['files'].get(relative) != digest:
                raise RuntimeError(f'unverified source: {name}: {path}')
        else:
            path.relative_to(native)  # Native fallback must use the named prefix.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result[name] = dict(path=str(path), sha256=digest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pairs', type=int, default=3)
    p.add_argument('--slot-ms', type=float, default=40)
    p.add_argument('--background-ms', type=float, default=150)
    p.add_argument('--imports-only', action='store_true')
    a = p.parse_args()
    if not (1 <= a.pairs <= 20 and 0 < a.slot_ms < a.background_ms <= 1000):
        p.error('require 1..20 pairs and 0 < slot-ms < background-ms <= 1000')
    runtime, native = a.runtime.resolve(), a.native.resolve()
    manifest = json.loads((runtime / 'manifest.json').read_text())
    bootstrap(runtime, native)
    import cupy as cp
    from psana.gpu import GpuTask
    from psana.gpu.gpu_budget import _GpuBudget
    from psana.gpu.gpu_detector import DenseInputPreparer
    from psana.gpu.gpu_input_window import InputWindow
    from psana.gpu.gpu_stream import EventPool
    submit_ast = ast.parse(textwrap.dedent(inspect.getsource(EventPool.submit)))
    has_null_barrier = any(isinstance(node, ast.Call) and
        isinstance(node.func, ast.Attribute) and node.func.attr == 'synchronize' and
        isinstance(node.func.value, ast.Name) and node.func.value.id == 'null'
        for node in ast.walk(submit_ast))
    if has_null_barrier != manifest['expected_null_barrier']:
        raise RuntimeError('loaded submit barrier does not match the pinned arm')
    sys.path.insert(0, str(runtime / 'psana/psana/tests/gpu/integration'))
    from test_batched_gather import _setup, _input
    result = dict(revision=manifest['revision'], scope=__doc__,
                  source_shim=True, native=str(native), python=sys.executable,
                  cupy=cp.__version__, pairs=[], null_barrier=has_null_barrier,
                  environment={key: os.environ.get(key) for key in (
                      'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM', 'CUDA_VISIBLE_DEVICES',
                      'CUDA_LAUNCH_BLOCKING', 'CUDA_MODULE_LOADING')},
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    result['imports'] = imported_sources(runtime, native, manifest)
    if a.imports_only:
        result['imports_only'] = True
        a.output.write_text(json.dumps(result, indent=2) + '\n')
        return

    cp.cuda.Device(0).use()
    properties = cp.cuda.runtime.getDeviceProperties(0)
    # clockRate is kHz: ticks/ms. DVFS makes these durations approximate.
    ticks_per_ms = properties['clockRate']
    result.update(device=str(properties['name']), clock_khz=ticks_per_ms,
                  cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  cuda_driver=cp.cuda.runtime.driverGetVersion(),
                  slot_ms=a.slot_ms, background_ms=a.background_ms,
                  default_stream_handle=cp.cuda.Stream.null.ptr,
                  topology='one process, CUDA device 0, two nonblocking slots',
                  fixture='one event, camera uint16 shape (3,3,100), repeated input',
                  warmup_pairs=2, automatic_publication_d2h=False,
                  file_io=False, gds='not exercised')
    budget = _GpuBudget(16 * 1024**2)
    parser, initial, dtype = _setup(cp, budget=budget)
    producer = cp.cuda.Stream(non_blocking=True)
    batch, events, expected = _input(cp, parser, producer, [(0,)], dtype)
    window = InputWindow(7, 0, batch, batch._test_descriptors)
    specs = tuple(event.event for event in events)
    envelopes = [NS(dgrams=[NS(timestamp=lambda: 100)])]
    preparer = DenseInputPreparer(initial.det_shape, initial.binding,
                                 n_slots=2, budget=budget)
    preparer.configure_gather(parser.handle_indices)
    pool = EventPool(n=2, budget=budget)
    callback = UserCallback(a.slot_ms * ticks_per_ms)
    task = GpuTask(callback, ['camera.raw'])
    background = cp.RawKernel(BACKGROUND_CODE, 'default_background')
    scratch = cp.empty((1,), cp.uint32)
    background_ticks = np.uint64(a.background_ms * ticks_per_ms)
    reference = int(expected[0].reshape(-1)[300]) + 1

    @contextmanager
    def mark(name):
        cp.cuda.nvtx.RangePush(name)
        try:
            yield
        finally:
            cp.cuda.nvtx.RangePop()

    def submit():
        return pool.submit(NS(iter_events=lambda: iter(specs)), None, envelopes,
            {'camera.raw': preparer}, input_windows=(window,), batch_id=7,
            task=task, detector_bindings={'camera': initial.binding})

    def pair(label):
        sample = dict(label=label, submit_ms=[], streams=[], outputs=[])
        with mark(label):
            with mark('submit/slot0'):
                start = time.perf_counter_ns()
                record = submit()
                sample['submit_ms'].append((time.perf_counter_ns() - start) / 1e6)
                sample['streams'].append(record.stream.ptr)
            # Independent harness work, not an input dependency or user callback.
            with mark('inject/default_background'), cp.cuda.Stream.null:
                background((1,), (1,), (scratch, background_ticks))
            sample['background_pending_before_slot1'] = not cp.cuda.Stream.null.done
            with mark('submit/slot1'):
                start = time.perf_counter_ns()
                record = submit()
                sample['submit_ms'].append((time.perf_counter_ns() - start) / 1e6)
                sample['streams'].append(record.stream.ptr)
            sample['background_pending_after_slot1'] = not cp.cuda.Stream.null.done
            assert len(set(sample['streams'])) == 2 and 0 not in sample['streams']
            # Diagnostic copies intentionally start only AFTER both submissions.
            with mark('retire/ordered_and_check'), closing(pool.flush()) as records:
                for record in records:
                    value = int(cp.asnumpy(record.publications_by_ts[100]['value'].array))
                    assert value == reference, (value, reference)
                    sample['outputs'].append(value)
            assert len(sample['outputs']) == 2
            with mark('drain/default_background'):
                cp.cuda.Stream.null.synchronize()
                assert int(scratch.get()[0]) == 73
        return sample

    # Warm both kernels, allocations, gathers and dispatch before profilerStart.
    cp.cuda.runtime.deviceSynchronize()
    for i in range(2):
        pair(f'warmup/{i}')
    cp.cuda.runtime.deviceSynchronize()
    gc_enabled = gc.isenabled()
    gc.disable()
    cp.cuda.profiler.start()
    try:
        for i in range(a.pairs):
            result['pairs'].append(pair(f'measure/pair{i}'))
    finally:
        # Normal pair drains already preserve ownership. Also drain on failure.
        with closing(pool.flush()) as records:
            for _ in records:
                pass
        cp.cuda.Stream.null.synchronize()
        window.close()
        cp.cuda.profiler.stop()
        if gc_enabled:
            gc.enable()
    result['imports'] = imported_sources(runtime, native, manifest)
    result['correctness_passed'] = True
    result['timeline_verdict'] = 'uninspected: inspect nsys-rep; no overlap claim'
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'imports'}, indent=2))


if __name__ == '__main__':
    main()
