"""Real-device reader close, short-read and partial-submission draining checks."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from provenance import dependency


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    provenance = dependency()
    from psana.gpu.gpu_kvikio_read import KvikioGpuReader
    from psana.gpu.gpu_read_plan import ReadRange, ResolvedFile
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        path = Path(temp)/'input.bin'
        size = 8 << 20
        expected = np.arange(size, dtype=np.uint8)
        path.write_bytes(expected.tobytes())
        identity = ResolvedFile(str(path), 0)
        desc = np.array([[0,0,1,0,size,0]], dtype=np.uint64)
        ranges = [ReadRange(identity, 0, size, 0)]
        reader = KvikioGpuReader(n_slots=1, bulk_read=False)
        pending = reader._submit_read(desc, ranges, size, 0, None)
        reader.close()  # No explicit get beforehand: close must drain the pending read.
        assert pending.completed and pending.error is None and not reader._pending
        np.testing.assert_array_equal(pending.data_gpu.get(), expected)

        reader = KvikioGpuReader(n_slots=1, bulk_read=False)
        small = np.array([[0,0,1,size-8,32,0]], dtype=np.uint64)
        pending = reader._submit_read(small, [ReadRange(identity,size-8,32,0)], 32, 0, None)
        try:
            reader.wait_batch(pending)
        except RuntimeError as error:
            assert 'EOF' in str(error) or 'short read' in str(error), str(error)
        else:
            raise AssertionError('short read succeeded')
        assert pending.completed and reader._failure is not None and not reader._pending
        reader.close()

        reader = KvikioGpuReader(n_slots=1, bulk_read=False)
        original = reader._file_for_identity
        calls = []
        def fail_second(file):
            calls.append(file)
            if len(calls) == 2:
                raise OSError('controlled second-request failure')
            return original(file)
        reader._file_for_identity = fail_second
        half = size//2
        desc = np.array([[0,0,1,0,half,0],[1,0,2,half,half,half]], dtype=np.uint64)
        ranges = [ReadRange(identity,0,half,0), ReadRange(identity,half,half,half)]
        try:
            reader._submit_read(desc,ranges,size,0,None)
        except RuntimeError as error:
            assert 'controlled second-request failure' in str(error), str(error)
        else:
            raise AssertionError('partial submission unexpectedly succeeded')
        assert not reader._pending and reader._failure is not None
        # The first real asynchronous copy was drained before the error returned.
        np.testing.assert_array_equal(reader._slot_bufs[0][:half].get(), expected[:half])
        reader.close()
    assert dependency() == provenance
    a.output.write_text(json.dumps(dict(dependency=provenance, close_pending=True,
        short_read_drained=True, partial_submission_drained=True),indent=2)+'\n')


if __name__ == '__main__':
    main()
