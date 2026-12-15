"""Parser estimates must name the exact buffer eventually used by a read owner."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from psana.gpu.gpudgram.batch import GpuXtcBatchPool, _GpuXtcSlotBuffers
from psana.gpu.gpu_budget import _GpuBudget, allocation_growth_bytes
from psana.gpu.gpu_allocation import owned_empty
from test_gpu_input_window import Stream, Token


@pytest.fixture
def parser():
    p = GpuXtcBatchPool.__new__(GpuXtcBatchPool)
    p.cp, p._budget, p.n_slots = np, _GpuBudget(10000), 2
    p._owners, p._reservations = [None, None], {}
    p._slots = [_GpuXtcSlotBuffers(np, p._budget) for _ in range(2)]
    p.field_handles, p.max_shapes_per_dgram = (), 1
    p._failed_inputs, p._next_window_id = [], 0
    slot = p._slots[0]
    slot.dgram_records = owned_empty(np, (4, 10), np.uint64, p._budget, 'parser')
    slot.shape_counts = owned_empty(np, (4,), np.uint64, p._budget, 'parser')
    slot.shape_refs = owned_empty(np, (4, 1, 5), np.uint64, p._budget, 'parser')
    slot.input_bases = owned_empty(np, (4, 3), np.uint64, p._budget, 'parser')
    return p


@pytest.mark.parametrize('groups', [False, True])
def test_estimates_distinguish_cached_and_empty_reserved_buffers(parser, groups):
    a, b = parser.reserve_slot(), parser.reserve_slot()
    assert a.slot_id == 0 and b.slot_id == 1
    assert parser.reserve_slot() is None
    assert allocation_growth_bytes(parser.allocation_requirements(4, groups=groups, reservation=a)) == 0
    growth = allocation_growth_bytes(parser.allocation_requirements(4, groups=groups, reservation=b))
    assert growth == (512 + (96 if groups else 0))
    with pytest.raises(RuntimeError, match='no free'):
        parser.allocation_requirements(4)
    before = list(parser._slots)
    parser.trim_free_buffers()
    assert parser._slots == before  # admission estimates cannot become stale
    with pytest.raises(RuntimeError, match='reserv'):
        parser.close()
    parser.cancel_reservation(a)
    parser.cancel_reservation(b)
    replacement = parser.reserve_slot()
    with pytest.raises(RuntimeError, match='reservation'):
        parser.cancel_reservation(a)
    assert parser.reservation_active(replacement)
    parser.cancel_reservation(replacement)
    parser.close()


@pytest.mark.parametrize('unknown', [False, True])
def test_parser_failure_consumes_reservation_and_preserves_quarantine(parser, unknown):
    a = parser.reserve_slot()
    releases = []
    read = NS(retain_input=lambda: lambda: releases.append(True),
              data_gpu=np.zeros(4, np.uint8), desc_table=np.zeros((1, 6), np.uint64))
    def fail(*args, **kwargs):
        raise RuntimeError('parse failed')
    parser.parse = fail
    class MaybeUnknown(Stream):
        def synchronize(self):
            if unknown:
                raise RuntimeError('completion unknown')
    stream = MaybeUnknown()
    with pytest.raises(RuntimeError, match='parse failed|completion unknown'):
        parser.parse_window(read, stream, batch_id=0, reservation=a)
    assert not parser.reservation_active(a)
    assert bool(parser._owners[0]) == unknown
    assert releases == ([] if unknown else [True])
    with pytest.raises(RuntimeError, match='reservation'):
        parser.cancel_reservation(a)
    if unknown:
        stream.synchronize = lambda: None
    parser.close()
    assert releases == [True] and parser._owners == [None, None]
