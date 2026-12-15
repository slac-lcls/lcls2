"""Shared synthetic fixture from test_batched_gather.py at 0db670846/0df637d1c.

Kept beside the common probe so neither installed build imports source-tree tests.
"""
import struct
from types import SimpleNamespace

import numpy as np

from psana.gpu import gpu_detector as gd
from psana.gpu.gpu_input import GpuDetectorBinding, GpuEventDgrams
from psana.gpu.gpudgram.batch import GpuXtcBatchPool
from psana.gpu.gpudgram.config import GpuStreamConfigTable
from psana.gpu.gpu_kvikio_read import (
    DESC_NCOLS, DESC_EVENT_INDEX, DESC_STREAM_ID, DESC_DEVICE_OFFSET, DESC_READ_SIZE,
    DESC_TIMESTAMP,
)


def _setup(cp, passthrough=False, budget=None, parser_slots=1):
    dtype = np.float32 if passthrough else np.uint16

    def entry(segment, names, det="camera"):
        return dict(det_name=det, det_type="test", det_id=det, segment=segment,
                    alg_name="raw", alg_version=(1, 0, 0), names_id_value=names,
                    fields=[dict(name="counter", type=2, element_size=4, rank=0,
                                 field_index=0, shape_index=-1),
                            dict(name="pixels", type=8 if passthrough else 1,
                                 element_size=np.dtype(dtype).itemsize, rank=2,
                                 field_index=1, shape_index=0)])

    configs = GpuStreamConfigTable({0: [entry(4, 10)],
                                    1: [entry(9, 10), entry(8, 11)],
                                    2: [entry(0, 10, "other")]})
    binding = GpuDetectorBinding("camera", canonical_segment_ids=(9, 4, 8),
                                field_handles_by_segment={
                                    s: configs.resolve("camera", s, "raw", "pixels")
                                    for s in (9, 4, 8)})
    # Handle order deliberately differs from both stream and canonical order.
    pool = GpuXtcBatchPool(configs, field_handles=tuple(reversed(configs.field_handles())),
                           n_slots=parser_slots, budget=budget)
    detector = gd.DenseInputPreparer((3, 3, 100), binding, dtype=dtype,
                                     n_slots=1, budget=budget)
    detector.configure_gather(pool.handle_indices)
    cp.cuda.get_current_stream().synchronize()
    return pool, detector, dtype


def _xtc(kind, payload=b"", src=0):
    return struct.pack("<IHHI", src, 0, kind, 12 + len(payload)) + payload


def _input(cp, pool, producer, selections, dtype, base_shift=0):
    pieces, descriptors, events, expected = [], [], [], []
    offset = 0
    for i, streams in enumerate(selections):
        first = len(descriptors)
        canonical = np.zeros((3, 3, 100), dtype=dtype)
        for stream in streams:
            nodes = b""
            for segment, names in ({0: [(4, 10)], 1: [(8, 11), (9, 10)],
                                    2: [(0, 10)]}[stream]):
                values = (np.arange(300).reshape(3, 100) + i * 400 + segment).astype(dtype)
                shape = _xtc(2, struct.pack("<5I", 3, 100, 0, 0, 0))
                data = _xtc(3, struct.pack("<I", i) + values.tobytes())
                nodes += _xtc(1, shape + data, names)
                if segment in (9, 4, 8):
                    canonical[(9, 4, 8).index(segment)] = values
            payload = struct.pack("<QI", 100 + i, 12 << 24) + _xtc(0, nodes)
            row = np.zeros(DESC_NCOLS, dtype=np.uint64)
            row[[DESC_EVENT_INDEX, DESC_STREAM_ID, DESC_DEVICE_OFFSET, DESC_READ_SIZE]] = (
                i * 3 + 7, stream, offset, len(payload))
            row[DESC_TIMESTAMP] = 100 + i
            descriptors.append(row)
            pieces.append(payload)
            offset += len(payload)
        events.append(SimpleNamespace(first_desc=first, n_desc=len(streams),
                                      timestamp=100 + i, batch_event_index=i * 3 + 7))
        if set(streams) & {0, 1}:
            expected.append(canonical)
    with producer:
        data = cp.asarray(np.frombuffer(bytes(base_shift) + b"".join(pieces),
                                        dtype=np.uint8))[base_shift:]
    # Keep the host upload source alive until the copy finishes in this fixture.
    producer.synchronize()
    desc = np.asarray(descriptors, dtype=np.uint64).reshape(-1, DESC_NCOLS)
    batch = pool.parse(0, data, desc, producer)
    batch._test_descriptors = desc
    return batch, tuple(GpuEventDgrams(e, batch) for e in events), expected

