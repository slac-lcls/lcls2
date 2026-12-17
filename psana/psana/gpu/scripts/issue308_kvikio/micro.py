"""Device byte correctness, copy/background experiment, and registered-consumer reuse."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

import cupy as cp
import kvikio
import numpy as np
from provenance import dependency


@contextmanager
def mark(name):
    cp.cuda.nvtx.RangePush(name)
    try:
        yield
    finally:
        cp.cuda.nvtx.RangePop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    provenance = dependency()
    root = a.output.parent
    data = np.arange((32 << 20) + 17, dtype=np.uint8)
    path = root/'input.bin'
    if not path.exists():
        with path.open('xb') as out:
            out.write(data.tobytes())
    assert path.read_bytes() == data.tobytes()
    buf = cp.empty(32 << 20, dtype=cp.uint8)
    scratch = cp.zeros(1, dtype=cp.uint32)
    delay = cp.RawKernel(r'''
    extern "C" __global__ void default_background(unsigned int* out, unsigned long long ticks) {
      unsigned long long start=clock64(); while(clock64()-start<ticks){} out[0]=73;
    }''', 'default_background')
    consume = cp.RawKernel(r'''
    extern "C" __global__ void delayed_consumer(const unsigned char* in, unsigned int* out,
                                               unsigned long long ticks) {
      unsigned long long start=clock64(); while(clock64()-start<ticks){} out[0]=in[123];
    }''', 'delayed_consumer')
    ticks = np.uint64(500 * cp.cuda.runtime.getDeviceProperties(0)['clockRate'])
    delay.compile(); consume.compile()
    cp.cuda.runtime.deviceSynchronize()
    results = []
    with kvikio.CuFile(str(path), 'r') as f:
        assert f.pread(buf, size=buf.nbytes, file_offset=7).get() == buf.nbytes
        cp.testing.assert_array_equal(buf.get(), data[7:7+buf.nbytes])
        cp.cuda.profiler.start()
        try:
            for i in range(4):
                stress = i % 2 == 0
                with mark(f'micro/{i}/background{int(stress)}'):
                    if stress:
                        with cp.cuda.Stream.null:
                            delay((1,), (1,), (scratch, ticks))
                    pending_before = not cp.cuda.Stream.null.done
                    with mark('micro/pread'):
                        future = f.pread(buf, size=buf.nbytes, file_offset=7)
                    with mark('micro/future_get'):
                        assert future.get() == buf.nbytes
                    pending_after = not cp.cuda.Stream.null.done
                    results.append(dict(stress=stress, pending_before=pending_before,
                                        pending_after=pending_after))
                    cp.cuda.Stream.null.synchronize()
                    cp.testing.assert_array_equal(buf.get(), data[7:7+buf.nbytes])
        finally:
            cp.cuda.profiler.stop()
        # A real psana registered default-stream consumer must complete before reuse.
        from psana.gpu.context import GPUResult, SlotLease
        ready = cp.cuda.Event(); ready.record(); ready.synchronize()
        lease = SlotLease(ready)
        result = GPUResult(buf, lease=lease)
        with result.on_gpu_view() as view:
            with cp.cuda.Stream.null:
                consume((1,), (1,), (view, scratch, ticks))
        assert not cp.cuda.Stream.null.done
        lease.wait_until_safe_to_reuse()
        assert int(scratch.get()[0]) == int(data[130])
        assert f.pread(buf, size=buf.nbytes, file_offset=0).get() == buf.nbytes
        cp.testing.assert_array_equal(buf.get(), data[:buf.nbytes])
        # Explicit producer completion before fallback writing.
        producer = cp.cuda.Stream(non_blocking=True)
        with producer:
            buf.fill(91)
        producer.synchronize()
        with kvikio.CuFile(str(root/'write.bin'), 'w') as w:
            assert w.pwrite(buf).get() == buf.nbytes
        assert (root/'write.bin').read_bytes() == bytes([91])*buf.nbytes
        # Multiple in-flight reads drain before file/destination release.
        for cycle in range(3):
            left, right = cp.empty_like(buf), cp.empty_like(buf)
            futures = [f.pread(left, file_offset=0), f.pread(right, file_offset=7)]
            for future in futures:
                assert future.get() == buf.nbytes
            cp.testing.assert_array_equal(left.get(), data[:buf.nbytes])
            cp.testing.assert_array_equal(right.get(), data[7:7+buf.nbytes])
    assert dependency() == provenance
    if provenance['arm'] == 'C':
        assert all(r['pending_after'] for r in results if r['stress']), results
    else:
        assert all(not r['pending_after'] for r in results if r['stress']), results
    assert all(r['pending_before'] for r in results if r['stress'])
    a.output.write_text(json.dumps(dict(dependency=provenance, cases=results,
        bytes_correct=True, registered_consumer_reuse=True, fallback_write=True,
        repeated_reads=True, workers=os.environ.get('KVIKIO_NTHREADS')), indent=2)+'\n')


if __name__ == '__main__':
    main()
