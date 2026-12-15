"""Fast CPU-only invariants for the psana GPU event path."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import psana.gpu.gpu_events as gpu_events_module
from psana.tests.gpu.calibration_reference import _compute_calib_constants_cpu
from psana.gpu.context import GpuEventState
from psana.gpu.gpu_events import GpuEventManager
from psana.gpu.gpu_stream import EventPool
from psana import utils
from psana.event import Event, EventEnvelope
from psana.psexp import TransitionId
from psana.psexp.ds_base import DsParms
from psana.psexp.packet_footer import PacketFooter


def test_public_gpu_api_exports_result_types():
    import psana.gpu as gpu

    # Check supported imports without freezing the API against future additions.
    required_exports = {
        "GPUResult",
        "GpuEventState",
        "GpuFieldData",
        "GpuFieldResult",
    }
    assert required_exports.issubset(gpu.__all__)
    for name in required_exports:
        assert callable(getattr(gpu, name))


@pytest.mark.parametrize("argument", ["gpu_det", "hybrid_det"])
def test_single_file_datasource_rejects_gpu_mode(argument):
    from psana.psexp.singlefile_ds import SingleFileDataSource

    with pytest.raises(
        NotImplementedError,
        match="supported only by RunSerial and RunParallel",
    ):
        SingleFileDataSource(files=[], **{argument: "jungfrau"})


def _routing_dsparms(
    gpu_det,
    ids_table,
    stream_owners,
    hybrid_det=None,
    smd_callback=0,
):
    dsparms = DsParms(
        batch_size=1,
        max_events=0,
        max_retries=0,
        live=False,
        timestamps=None,
        intg_det="",
        intg_delta_t=0,
        use_calib_cache=False,
        cached_detectors=[],
        fetch_calib_cache_max_retries=0,
        skip_calib_load=[],
        dbsuffix="",
        smd_callback=smd_callback,
        gpu_det=gpu_det,
        hybrid_det=hybrid_det,
    )
    dsparms.det_stream_ids_table = ids_table
    dsparms.det_stream_segments_table = {}
    dsparms.stream_id_to_detnames = stream_owners
    return dsparms


@pytest.mark.parametrize(
    ("gpu_det", "hybrid_det"),
    [("jungfrau", None), (None, "qadc_ch0")],
)
def test_gpu_routing_rejects_smd_callback(gpu_det, hybrid_det):
    with pytest.raises(
        NotImplementedError,
        match="callback batching does not produce GPUBAT1 descriptors",
    ):
        _routing_dsparms(
            gpu_det,
            {},
            {},
            hybrid_det=hybrid_det,
            smd_callback=lambda run: None,
        )


def test_gpu_routing_allows_one_detector_across_multiple_streams():
    dsparms = _routing_dsparms(
        "jungfrau",
        {"jungfrau": [3, 5, 7, 8, 9]},
        {stream_id: ["jungfrau"] for stream_id in [3, 5, 7, 8, 9]},
    )

    dsparms.resolve_gpu_stream_ids()

    assert dsparms.gpu_stream_ids == [3, 5, 7, 8, 9]
    assert dsparms.hybrid_stream_ids == []


def test_gpu_routing_allows_detectors_on_disjoint_streams():
    dsparms = _routing_dsparms(
        ["jungfrau", "other"],
        {"jungfrau": [3, 5], "other": [6]},
        {3: ["jungfrau"], 5: ["jungfrau"], 6: ["other"]},
    )

    dsparms.resolve_gpu_stream_ids()

    assert dsparms.gpu_stream_ids == [3, 5, 6]
    assert dsparms.hybrid_stream_ids == []


@pytest.mark.parametrize("gpu_det", ["jungfrau", ["jungfrau", "other"]])
def test_gpu_routing_rejects_shared_detector_stream(gpu_det):
    dsparms = _routing_dsparms(
        gpu_det,
        {"jungfrau": [3], "other": [3]},
        {3: ["jungfrau", "other"]},
    )

    with pytest.raises(
        RuntimeError,
        match="GPUBAT1 requires exactly one normal detector per GPU stream",
    ):
        dsparms.resolve_gpu_stream_ids()


def test_hybrid_routing_allows_detectors_to_share_a_stream():
    dsparms = _routing_dsparms(
        None,
        {"qadc_ch0": [2], "qadc_ch1": [2]},
        {2: ["qadc_ch0", "qadc_ch1"]},
        hybrid_det="qadc_ch0",
    )

    dsparms.resolve_gpu_stream_ids()

    assert dsparms.gpu_enabled
    assert dsparms.gpu_detector_names == ["qadc_ch0"]
    assert dsparms.gpu_stream_ids == [2]
    assert dsparms.hybrid_stream_ids == [2]


def test_hybrid_routing_deduplicates_shared_stream_descriptors():
    dsparms = _routing_dsparms(
        None,
        {"qadc_ch0": [2], "qadc_ch1": [2], "timing": [4]},
        {2: ["qadc_ch0", "qadc_ch1"], 4: ["timing"]},
        hybrid_det=["qadc_ch0", "qadc_ch1", "timing"],
    )

    dsparms.resolve_gpu_stream_ids()

    assert dsparms.gpu_detector_names == ["qadc_ch0", "qadc_ch1", "timing"]
    assert dsparms.gpu_stream_ids == [2, 4]
    assert dsparms.hybrid_stream_ids == [2, 4]


def test_exclusive_and_hybrid_routing_can_use_disjoint_streams():
    dsparms = _routing_dsparms(
        "large",
        {"large": [1], "small": [2], "other": [2]},
        {1: ["large"], 2: ["small", "other"]},
        hybrid_det="small",
    )

    dsparms.resolve_gpu_stream_ids()

    assert dsparms.gpu_detector_names == ["large", "small"]
    assert dsparms.gpu_stream_ids == [1, 2]
    assert dsparms.hybrid_stream_ids == [2]


def test_routing_rejects_detector_in_both_gpu_modes():
    dsparms = _routing_dsparms(
        "qadc_ch0",
        {"qadc_ch0": [2]},
        {2: ["qadc_ch0"]},
        hybrid_det="qadc_ch0",
    )

    with pytest.raises(RuntimeError, match="both gpu_det and hybrid_det"):
        dsparms.resolve_gpu_stream_ids()


def test_routing_rejects_exclusive_hybrid_physical_stream_overlap():
    dsparms = _routing_dsparms(
        "large",
        {"large": [2], "small": [2]},
        {2: ["large", "small"]},
        hybrid_det="small",
    )

    with pytest.raises(RuntimeError, match="same physical streams: \\[2\\]"):
        dsparms.resolve_gpu_stream_ids()


def _split_one_stream_batch(hybrid):
    from psana.psexp.smdreader_manager import SmdReaderManager

    smd_path = (
        Path(__file__).resolve().parents[2]
        / "test_data/intg_det/smalldata/xpptut15-r0014-s000-c000.smd.xtc2"
    )
    dsparms = _routing_dsparms(None, {}, {})
    dsparms.batch_size = 2
    dsparms.timestamps = np.empty(0, dtype=np.uint64)
    dsparms.gpu_stream_ids = [0]
    dsparms.hybrid_stream_ids = [0] if hybrid else []

    fd = os.open(smd_path, os.O_RDONLY)
    try:
        manager = SmdReaderManager(np.array([fd], dtype=np.int32), dsparms)
        assert manager.get_next_dgrams()[0].service() == TransitionId.Configure
        assert manager.get_next_dgrams()[0].service() == TransitionId.BeginRun
        batch_iter = next(manager)
        batch_iter.next_with_gpu()  # BeginStep-only batch
        cpu_batches, gpu_batches, _ = batch_iter.next_with_gpu()
        cpu_bytes, cpu_event_sizes = cpu_batches[0]
        gpu_bytes, _ = gpu_batches[0]
        return bytes(cpu_bytes), cpu_event_sizes, bytes(gpu_bytes)
    finally:
        os.close(fd)


def test_eventbuilder_hybrid_stream_is_present_in_cpu_and_gpu_batches():
    exclusive_cpu, exclusive_sizes, exclusive_gpu = _split_one_stream_batch(False)
    hybrid_cpu, hybrid_sizes, hybrid_gpu = _split_one_stream_batch(True)

    # Both modes generate identical GPUBAT1 descriptors for the GPU reader.
    assert hybrid_gpu == exclusive_gpu
    # The transition remains identical. Each exclusive L1 contains only its
    # one-stream PacketFooter (8 bytes); hybrid L1s retain the SMD proxy bytes.
    assert len(exclusive_sizes) == len(hybrid_sizes)
    assert len(exclusive_sizes) >= 2
    assert hybrid_sizes[0] == exclusive_sizes[0]
    assert all(size == 8 for size in exclusive_sizes[1:])
    assert all(size > 8 for size in hybrid_sizes[1:])
    assert len(hybrid_cpu) > len(exclusive_cpu)


def test_gpu_only_event_preserves_l1_metadata_without_detector_segments():
    """A GPU-only event must not require a CPU BigData dgram."""
    timestamp = (1_234_567 << 32) | 890
    dgram = gpu_events_module._GpuOnlyDgram(timestamp)
    evt = Event([dgram, None])

    assert evt.timestamp == timestamp
    assert evt.service() == TransitionId.L1Accept
    assert evt.env == TransitionId.L1Accept << 24
    assert evt._det_segments == {}


def test_calib_constants_follow_canonical_segment_order():
    peds = np.arange(3 * 4, dtype=np.float32).reshape(3, 4, 1, 1)
    gain = np.ones_like(peds)
    det = SimpleNamespace(
        calibconst={"pedestals": [peds], "pixel_gain": [gain]},
        raw=SimpleNamespace(
            _mask=lambda all_segs: np.ones((4, 1, 1), dtype=np.float32)
        ),
    )

    peds_flat, gmask_flat = _compute_calib_constants_cpu(
        det, canonical_segment_ids=[3, 1]
    )

    np.testing.assert_array_equal(peds_flat, [3, 1, 7, 5, 11, 9])
    np.testing.assert_array_equal(gmask_flat, np.ones(6, dtype=np.float32))


def test_event_owns_optional_gpu_state_once():
    evt = Event([gpu_events_module._GpuOnlyDgram(42)])
    state = object()

    assert evt.gpu is None
    assert evt._attach_gpu(state) is evt
    assert evt.gpu is state
    with pytest.raises(RuntimeError, match="already attached"):
        evt._attach_gpu(object())


def test_run_events_materializes_event_envelope():
    from psana.psexp.run import Run

    gpu_state = object()
    envelope = EventEnvelope(
        [gpu_events_module._GpuOnlyDgram(43)],
        gpu_state=gpu_state,
    )
    run = Run.__new__(Run)
    run._evt_iter = iter([envelope])
    run._run_ctx = object()

    events = list(run.events())

    assert len(events) == 1
    assert isinstance(events[0], Event)
    assert events[0].timestamp == 43
    assert events[0].gpu is gpu_state
    assert events[0].run() is run._run_ctx


class _FakeEvent:
    def __init__(self, disable_timing=False):
        self.done = True

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class _FakeStream:
    def __init__(self, non_blocking=True):
        self.non_blocking = non_blocking
        self.synchronize_calls = 0
        self.ptr = 0

    def synchronize(self):
        self.synchronize_calls += 1

    def wait_event(self, event):
        pass


class _FakeDetector:
    def prepare_batch(self, *args, **kwargs):
        return iter(())


class _FakeFlushPool:
    def __init__(self, log, pending=()):
        self.log = log
        self.pending = list(pending)
        self.flush_calls = 0
        self.yield_count = 0

    def flush(self):
        self.flush_calls += 1
        self.log.append("flush")
        pending, self.pending = self.pending, []
        for item in pending:
            self.yield_count += 1
            if hasattr(item, "gpu_results_by_ts"):
                yield item
                continue
            results, evts = item[:2]
            leases = item[2] if len(item) > 2 else {}
            yield SimpleNamespace(
                gpu_results_by_ts=results,
                event_envelopes=evts,
                leases_by_ts=leases,
                pending_d2h_by_ts={},
                cached_cpu_results_by_ts={},
            )


@pytest.fixture
def fake_transition_decode(monkeypatch):
    monkeypatch.setattr(
        gpu_events_module,
        "_iter_step_events",
        lambda transition_batch, configs: iter(transition_batch),
    )


def _transition_batch(*services):
    transitions = [(service, [service]) for service in services]
    return {0: (transitions, None)}


def _new_gpu_events(log, pending=()):
    events = GpuEventManager.__new__(GpuEventManager)
    events.configs = []
    events.event_pool = _FakeFlushPool(log, pending=pending)
    events.input_preparers = {}
    events.gpu_det_names = []
    events._high_water = {}
    events._first_batch_logged = True  # suppress first-batch log in tests
    events._n_events = 0
    events._done = False
    events._closed = False
    events._gpu_submissions = {}
    from psana.gpu.gpu_budget import _GpuBudget

    events._gpu_budget = _GpuBudget(limit_bytes=1024**4)  # 1 TiB sentinel
    events.run = SimpleNamespace(_handle_transition=lambda dgrams: log.append(("transition", dgrams[0])))
    return events


def test_event_pool_retires_slot_before_reuse(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(cuda=SimpleNamespace(Stream=_FakeStream, Event=_FakeEvent)),
    )

    pool = EventPool(n=1)
    detectors = {"jungfrau": _FakeDetector()}

    pool.submit(None, None, ["event-0"], detectors)
    with pytest.raises(RuntimeError, match="before retirement finished"):
        pool.submit(None, None, ["event-1"], detectors)

    record = pool.begin_retire_next()
    assert record.gpu_results_by_ts == {}
    assert record.event_envelopes == ["event-0"]
    assert record.leases_by_ts == {}
    assert pool._streams[0].synchronize_calls == 1
    with pytest.raises(RuntimeError, match="before retirement finished"):
        pool.submit(None, None, ["event-1"], detectors)

    pool.finish_retire_next()
    pool.submit(None, None, ["event-1"], detectors)


def test_event_pool_owns_xtc_batch_until_slot_retirement(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(cuda=SimpleNamespace(Stream=_FakeStream, Event=_FakeEvent)),
    )
    log = []
    xtc_batch = SimpleNamespace(
        data_gpu=object(),
        stream_ids_by_dgram=np.asarray([7], dtype=np.uint64),
        n_dgrams=1,
    )
    gpu_event = SimpleNamespace(
        timestamp=42,
        first_desc=0,
        n_desc=1,
        batch_event_index=3,
    )
    gpu_view = SimpleNamespace(iter_events=lambda: iter((gpu_event,)))
    detector_events = []

    class _Parser:
        def parse_window(self, read, stream, *, batch_id):
            from psana.gpu.gpu_input_window import InputWindow
            log.append(("parse", 0, read.data_gpu, read.desc_table, stream))
            return InputWindow(batch_id, 0, xtc_batch, read.desc_table)

    class _Detector:
        def __init__(self, name):
            self.name = name

        def prepare_batch(self, gpu_events, **kwargs):
            detector_events.append(gpu_events)
            log.append((self.name, kwargs["slot_id"], kwargs["stream"]))
            return iter(())

    gpu_read = SimpleNamespace(data_gpu="bytes", desc_table=np.array([[3, 7, 42, 0, 4, 0]], dtype=np.uint64))
    pool = EventPool(n=1)
    record = pool.submit(
        gpu_view,
        gpu_read,
        ["event"],
        {
            "det-a": _Detector("detector-a"),
            "det-b": _Detector("detector-b"),
        },
        xtc_parser=_Parser(),
    )

    assert record.xtc_batch is xtc_batch
    assert record.gpu_event_dgrams is detector_events[0]
    assert record.gpu_event_dgrams is detector_events[1]
    assert record.gpu_event_dgrams[0].dgrams[7].dgram_index == 0
    assert record.input_dgrams_by_ts[42] is record.gpu_event_dgrams[0]
    assert record.input_leases_by_ts[42] in record.leases
    assert [entry[0] for entry in log] == [
        "parse",
        "detector-a",
        "detector-b",
    ]
    assert log[0][4] is log[1][2] is log[2][2] is pool._streams[0]

    pool.begin_retire_next()
    assert record.xtc_batch is xtc_batch
    pool.finish_retire_next()
    assert record.xtc_batch is None
    assert record.gpu_event_dgrams == ()
    assert record.input_dgrams_by_ts == {}
    assert record.input_leases_by_ts == {}


def _yielded_services(events, step_dict):
    """Services of the transition envelopes a packet delivers downstream.

    Since #153 PR B step 4 the manager no longer calls
    run._handle_transition() itself -- it yields the transition downstream, in
    record order, and the consumer dispatches it exactly once. So the
    assertion moved from a dispatch log to the envelopes delivered.

    `_handle_steps` only QUEUES them. It must not release, even when the pool
    is idle: this packet's own events have not been submitted yet, so
    releasing here put every transition ahead of them -- losing the final
    packet's events, since EndRun drains the pool and both Run.events() and
    _steps_impl return on EndRun. _process_batch releases what is due once
    the events are out, which for a transition-only packet like these is
    immediately; this helper stands in for that.
    """
    # _transition_batch's fake dgrams are bare ints with no env(), so read
    # the service from the dgram directly rather than via first_service.
    delivered = list(events._handle_steps(step_dict))
    delivered += list(events._release_transitions())
    return [envelope.dgrams[0] for envelope in delivered]


def test_beginstep_does_not_flush_and_is_delivered_in_order(
        monkeypatch, fake_transition_decode):
    """Renamed: BeginStep no longer flushes, so the old name asserted the
    opposite of the contract. Each subbatch carries its own StepScope."""
    log = []
    events = _new_gpu_events(log)
    step_dict = _transition_batch(
        TransitionId.Enable,
        TransitionId.BeginStep,
        TransitionId.Disable,
    )
    # BeginStep no longer drains the pool: each subbatch carries its own
    # StepScope, so the next step's work may be submitted while the previous
    # step's is still in flight. That bubble removal is the point of Design 1.
    assert _yielded_services(events, step_dict) == [
        TransitionId.Enable,
        TransitionId.BeginStep,
        TransitionId.Disable,
    ]
    assert log == [], 'the manager must not dispatch; the consumer does'
    assert events.event_pool.flush_calls == 0, 'BeginStep must not flush'


def test_non_boundary_transitions_do_not_flush(fake_transition_decode):
    log = []
    events = _new_gpu_events(log)
    step_dict = _transition_batch(
        TransitionId.Enable,
        TransitionId.Disable,
        TransitionId.EndStep,
    )

    assert _yielded_services(events, step_dict) == [
        TransitionId.Enable,
        TransitionId.Disable,
        TransitionId.EndStep,
    ]
    assert log == []
    assert events.event_pool.flush_calls == 0


def test_an_absent_record_is_not_dispatched(fake_transition_decode):
    """A record with no dgrams at all is a GPU-only L1, not a transition.

    The decoder reports absence as None, which is what distinguishes it from
    an unsupported present record reporting service 0 -- that one raises in
    validation and never reaches here (issue #156). Both used to arrive as 0,
    so a caller could not tell them apart and skipped both.
    """
    log = []
    events = _new_gpu_events(log)
    step_dict = _transition_batch(None, TransitionId.Enable)

    assert _yielded_services(events, step_dict) == [TransitionId.Enable]
    assert log == []


def test_an_absent_record_alone_is_not_dispatched_and_does_not_flush(
        fake_transition_decode):
    """The single-record case: a packet containing only an absence produces no
    dispatch and no flush, rather than a no-op batch that still flushed.

    Read coalescing is fenced in GpuFileEpochs.resolve, not here, so this says
    nothing about fencing -- test_an_absent_record_does_not_fence_coalescing in
    test_gpu_bulk_read.py covers that.
    """
    log = []
    events = _new_gpu_events(log)

    assert _yielded_services(events, _transition_batch(None)) == []
    assert log == []
    assert events.event_pool.flush_calls == 0


def test_reset_is_dispatched(fake_transition_decode):
    """Reset (1) is the lowest SUPPORTED service id, so it is the control
    showing the dispatch path handles a low id correctly -- the rejection of
    0 is about support, not about an off-by-one in the range check."""
    log = []
    events = _new_gpu_events(log)

    assert _yielded_services(events, _transition_batch(
        TransitionId.Reset)) == [TransitionId.Reset]
    assert log == []


def test_endrun_flushes_pending_result_once_and_stops(fake_transition_decode):
    log = []
    timestamp = 123
    import numpy as np

    # Use a real ndarray so on_gpu (which now returns a copy) works correctly.
    gpu_result = np.ones((4, 8, 8), dtype=np.float32) * 42.0
    from psana.gpu.gpu_events import _GpuOnlyDgram
    envelope = EventEnvelope([_GpuOnlyDgram(timestamp)])
    events = _new_gpu_events(
        log,
        pending=[({timestamp: {"jungfrau.calib": gpu_result}}, [envelope])],
    )
    events.gpu_reader = SimpleNamespace(close=lambda: log.append("close"))

    request_count = 0

    def next_batch():
        nonlocal request_count
        request_count += 1
        if request_count > 1:
            raise AssertionError("GpuEventManager requested a batch after EndRun")
        return {}, {}, _transition_batch(TransitionId.EndRun)

    events._next_batch = next_batch

    results = list(events._events())

    assert request_count == 1
    # Two envelopes now: the flushed L1, then EndRun yielded in record order
    # rather than dispatched inside _handle_steps.
    assert len(results) == 2
    assert results[0].dgrams[0].timestamp() == timestamp
    assert results[1].dgrams[0] == TransitionId.EndRun, (
        'the fake dgram is a bare service int; see _transition_batch')
    assert results[1].gpu_state is None, 'a transition carries no GPU result'
    # on_gpu returns a copy — verify the value not identity
    copy = results[0].gpu_state.get("jungfrau.calib").on_gpu
    np.testing.assert_array_equal(copy, gpu_result)
    assert events.event_pool.yield_count == 1
    # EndRun still flushes -- several times, as before step 4: _handle_steps
    # drains, then _events() drains again on end_run_seen. What changed is
    # that no ("transition", ...) entry appears: the manager yields the
    # EndRun envelope instead of dispatching it itself.
    assert "flush" in log and log[-1] == "close"
    assert not any(isinstance(entry, tuple) for entry in log), (
        f'the manager must not dispatch transitions any more: {log}')


def _step_batch_bytes(records, n_streams):
    """A transition batch in the wire layout `_iter_step_events` decodes.

    `records` is a list of per-stream dgram-size lists. A size of 0 means
    that stream is absent from the record, which is how a GPU-only L1
    arrives: every stream zero.
    """
    batch = bytearray()
    batch_pf = PacketFooter(len(records))
    for index, sizes in enumerate(records):
        assert len(sizes) == n_streams
        event_pf = PacketFooter(n_streams)
        for stream, size in enumerate(sizes):
            event_pf.set_size(stream, size)
        payload = bytearray(sum(sizes))
        event = payload + bytearray(event_pf.footer)
        batch_pf.set_size(index, len(event))
        batch += event
    return bytes(batch + bytearray(batch_pf.footer))


def test_decoder_reports_an_all_empty_record_as_none():
    """An all-streams-absent record is a GPU-only L1 with nothing in the SMD
    packet, and the decoder reports it as None rather than skipping it.

    What is under test is that ABSENCE HAS ITS OWN REPRESENTATION, distinct
    from every service value: None cannot be confused with a present record
    reporting 0, which is unsupported input and raises instead (issue #156).

    Reporting the record also keeps its slot, which is asserted below so the
    behaviour is pinned -- but no production code reads that position. GPU-only
    events are placed from GPUBAT1 timestamps, not from this walk.
    """
    batch = _step_batch_bytes([[0, 0]], n_streams=2)

    decoded = list(gpu_events_module._iter_step_events(batch, [None, None]))

    assert len(decoded) == 1, 'the empty record keeps its position'
    service, dgrams = decoded[0]
    assert service is None, 'absence is None, never a service id'
    assert dgrams == [None, None], 'per-stream positions are preserved'


def test_decoder_preserves_the_positions_of_empty_records_in_a_mixed_packet(
        monkeypatch):
    """Leading, interior and trailing absences all keep their slots, so the
    index of a present record is not shifted by the empty ones around it."""
    monkeypatch.setattr(gpu_events_module.dgram, 'Dgram', _ServiceByteDgram)

    # stream 0 absent/present per record: empty, present, empty, empty.
    batch = bytearray(_step_batch_bytes([[0, 0], [1, 0], [0, 0], [0, 0]],
                                        n_streams=2))
    # Record 1's payload byte, found via the batch footer rather than assumed
    # at offset 0 -- record 0 is empty, so offset 0 is ITS footer, and writing
    # a service id there corrupts a declared stream size instead.
    sizes = PacketFooter(view=memoryview(bytes(batch))).get_size
    batch[sizes(0)] = TransitionId.Enable

    decoded = list(gpu_events_module._iter_step_events(bytes(batch),
                                                      [None, None]))

    services = [service for service, _ in decoded]
    assert services == [None, TransitionId.Enable, None, None], (
        'every record keeps its index; only the present one names a service')


def test_decoder_validates_size_before_reporting_an_all_empty_record():
    """The size check must run BEFORE any empty-record skip.

    Otherwise a malformed packet whose streams are all absent is silently
    accepted, and the corruption is discovered later or not at all.

    The record must stay genuinely all-empty for this to test what it claims.
    So the corruption is unaccounted padding ahead of the event footer, with
    the outer size covering it: both stream sizes still read 0, no dgram is
    constructed, and only the size check can object. Inflating the claimed
    size instead would pull the batch footer into the record and have it
    decoded as one present stream, which exercises a different path.
    """
    event_pf = PacketFooter(2)
    event_pf.set_size(0, 0)
    event_pf.set_size(1, 0)
    padding = bytearray(8)  # in the record's bytes, in neither stream's size
    event = padding + bytearray(event_pf.footer)

    batch_pf = PacketFooter(1)
    batch_pf.set_size(0, len(event))
    batch = bytes(event + bytearray(batch_pf.footer))

    with pytest.raises(RuntimeError, match='Malformed step event'):
        list(gpu_events_module._iter_step_events(batch, [None, None]))


class _ServiceByteDgram:
    """Stands in for dgram.Dgram, reading its service from the payload byte.

    The real Dgram needs a config and real XTC bytes. What the decoder tests
    exercise is its counting and its validation of a present record, not
    dgram parsing, so a present stream is one byte holding the service id.

    Only env() is needed: the decoder validates a non-empty record through
    utils.first_service(), which reads (env() >> 24) & 0xF. A service()
    method was kept here when the decoder still called it directly, and is
    deliberately not reinstated -- it would suggest the decoder reads it.
    """

    def __init__(self, config, view, offset):
        self._service = int(view[offset])

    def env(self):
        return self._service << 24


def test_a_packet_of_only_empty_records_is_all_nones():
    """The degenerate case: a packet of nothing but GPU-only L1s still reports
    one None per record, rather than decoding to nothing at all."""
    decoded = list(gpu_events_module._iter_step_events(
        _step_batch_bytes([[0, 0], [0, 0], [0, 0]], n_streams=2),
        [None, None]))

    assert [service for service, _ in decoded] == [None, None, None]


def test_decoder_interleaves_empty_and_present_records_in_order(monkeypatch):
    """Present records keep their order and absences keep their slots between
    them, so relative position is recoverable."""
    monkeypatch.setattr(gpu_events_module.dgram, 'Dgram', _ServiceByteDgram)

    # record 0: stream 1 present; record 1: all absent; record 2: stream 0.
    batch = bytearray(_step_batch_bytes([[0, 1], [0, 0], [1, 0]], n_streams=2))
    sizes = PacketFooter(view=memoryview(bytes(batch))).get_size
    batch[0] = TransitionId.Disable
    batch[sizes(0) + sizes(1)] = TransitionId.Enable

    decoded = list(gpu_events_module._iter_step_events(bytes(batch),
                                                      [None, None]))

    assert [service for service, _ in decoded] == [
        TransitionId.Disable, None, TransitionId.Enable]


def test_a_present_service_zero_record_raises_through_the_real_decoder(
        monkeypatch):
    """The central rejection case, and it must come from the REAL path.

    A present record reporting service 0 is unsupported input (issue #156):
    l2si-core's TriggerEventBuffer consumes message 0 in firmware, so such a
    datagram does not arise on psana's normal event-processing path. The
    decoder validates a non-empty record through utils.first_service(), so
    this raises rather than being silently discarded as if the record were
    absent.

    Driven through _iter_step_events with real packet framing, not a
    monkeypatched service tuple, so it exercises the validation the
    production path actually performs.
    """
    monkeypatch.setattr(gpu_events_module.dgram, 'Dgram', _ServiceByteDgram)

    batch = bytearray(_step_batch_bytes([[1, 0]], n_streams=2))
    batch[0] = 0  # a PRESENT stream whose service is 0

    with pytest.raises(RuntimeError, match='got: 0'):
        list(gpu_events_module._iter_step_events(bytes(batch), [None, None]))


def test_service_zero_raises_even_when_earlier_streams_are_absent(monkeypatch):
    """The case that separates rejection from the absence path: stream 0 is
    missing, so the record looks empty until stream 1 is found present with
    service 0. It must raise, not be mistaken for an all-empty record."""
    monkeypatch.setattr(gpu_events_module.dgram, 'Dgram', _ServiceByteDgram)

    batch = bytearray(_step_batch_bytes([[0, 1]], n_streams=2))
    batch[0] = 0  # stream 1's payload byte: service 0

    with pytest.raises(RuntimeError, match='got: 0'):
        list(gpu_events_module._iter_step_events(bytes(batch), [None, None]))


def test_decoder_reports_the_first_present_stream_when_some_are_missing(monkeypatch):
    """A partially present record is a real record, not an empty one.

    The service comes from the FIRST present stream, and absent streams keep
    their positions as None so a caller can still tell which stream supplied
    what: a record whose stream 0 is absent but whose stream 1 carries a
    supported service must be yielded with that service, not treated as empty.

    This case does NOT distinguish counting dgrams from testing whether the
    service is falsy -- the payload here is Disable (9), and `not 9` is
    False, so either rule yields 9. The two new service_zero tests above are
    what separate them, because 0 is the only service where the rules differ.

    dgram.Dgram needs a real config and real bytes, so it is replaced here --
    what is under test is the decoder's counting and first-present rule, not
    dgram parsing.
    """
    monkeypatch.setattr(gpu_events_module.dgram, 'Dgram', _ServiceByteDgram)

    # Stream 0 absent, stream 1 present carrying a supported service.
    batch = bytearray(_step_batch_bytes([[0, 1]], n_streams=2))
    batch[0] = TransitionId.Disable

    decoded = list(gpu_events_module._iter_step_events(bytes(batch),
                                                      [None, None]))

    assert len(decoded) == 1, 'a partially present record must not be skipped'
    service, dgrams = decoded[0]
    assert service == TransitionId.Disable
    assert dgrams[0] is None, 'an absent stream must keep its position'
    assert dgrams[1] is not None


def _pack_transport(smd_bytes, gpu_bytes):
    footer = PacketFooter(2)
    footer.set_size(0, len(smd_bytes))
    footer.set_size(1, len(gpu_bytes))
    return bytearray(smd_bytes) + bytearray(gpu_bytes) + bytearray(footer.footer)


def _unpack_transport(chunk):
    from psana.psexp.node import BigDataNode

    receiver = SimpleNamespace()
    unpack = BigDataNode._unpack_batch.__get__(receiver, SimpleNamespace)
    return unpack(chunk)


def test_mpi_transport_unpacking():
    cases = [
        (bytearray(), b"", b""),
        (_pack_transport(b"smd", b"GPUBAT1\0gpu"), b"smd", b"GPUBAT1\0gpu"),
        (_pack_transport(b"cpu-only", b""), b"cpu-only", b""),
        # A legacy two-packet step batch is not a GPU transport envelope.
        (_pack_transport(b"step-one", b"step-two"),
         bytes(_pack_transport(b"step-one", b"step-two")), b""),
        (bytearray(b"legacy-without-footer"), b"legacy-without-footer", b""),
    ]

    for packed, expected_smd, expected_gpu in cases:
        smd, gpu = _unpack_transport(packed)
        assert bytes(smd) == expected_smd
        assert bytes(gpu) == expected_gpu


def test_bd_drains_eb_traffic_before_the_collective_manager_close(monkeypatch):
    """The EB drain must precede gpu_manager.close(), not follow it.

    close() is COLLECTIVE for shared constants: it barriers on device_comm
    while releasing the owner's allocation. A consumer that stops early --
    max_events, or closing the generator -- leaves this rank owing the EB a
    receive for an outstanding look-ahead request. Closing first therefore
    lets this rank enter a barrier while the EB is blocked sending to it and
    a peer waits on that EB: a circular wait, broken only by the bounded
    barrier's timeout.

    Drives the REAL BigDataNode.start() and asserts on ORDER, because both
    operations happen either way and only their sequence decides whether the
    job hangs.
    """
    from psana.psexp import node as node_module
    from psana.psexp.node import BigDataNode

    order = []

    class _Manager:
        def close(self):
            # Stands in for the collective release; barriers on real MPI.
            order.append('manager.close')

    def fake_batch_envelopes(self):
        try:
            yield 'envelope'
        finally:
            # The real one keeps receiving to EB termination. What matters is
            # that it unwinds before any collective.
            order.append('drain')

    # Events() is the pipeline start() wraps; yield one item then stop, which
    # is what a consumer hitting max_events does.
    def fake_events(*args, **kwargs):
        yield 'event'

    monkeypatch.setattr(BigDataNode, '_batch_envelopes', fake_batch_envelopes)
    monkeypatch.setattr(node_module, 'Events', fake_events)

    bd = BigDataNode.__new__(BigDataNode)
    bd.configs = None
    bd.dm = None
    bd.shared_state = None
    bd.dsparms = SimpleNamespace(max_retries=0, use_smds=None)

    manager = _Manager()
    stream = bd.start(gpu_manager=manager)
    assert next(stream) == 'event'
    stream.close()                      # consumer stops early

    assert order == ['drain', 'manager.close'], (
        f'teardown ran {order}; the EB drain must come first, or this rank '
        'enters a collective barrier while still owing the EB a receive')


def test_mpi_batch_source_posts_lookahead_before_yield(monkeypatch):
    from psana.psexp import node as node_module
    from psana.psexp.node import BigDataNode

    responses = [_pack_transport(b"smd", b""), bytearray()]
    calls = []

    class _Request:
        def Wait(self):
            calls.append("wait")

    class _Status:
        def Get_elements(self, _datatype):
            return len(responses[0])

    class _Comm:
        def Isend(self, _payload, dest):
            calls.append(("send", dest))
            return _Request()

        def Probe(self, source, tag, status):
            calls.append(("probe", source, tag))

        def Irecv(self, target, source):
            calls.append(("recv", source))
            target[:] = responses.pop(0)
            return _Request()

        def Recv(self, target, source):
            calls.append(("recv", source))
            target[:] = responses.pop(0)

    monkeypatch.setattr(
        node_module,
        "MPI",
        SimpleNamespace(Status=_Status, ANY_TAG=-1, BYTE=object()),
    )

    bd = BigDataNode.__new__(BigDataNode)
    bd.comms = SimpleNamespace(
        bd_comm=_Comm(), bd_rank=1, world_rank=2
    )
    bd.wait_gauge = SimpleNamespace(set=lambda _value: None)
    bd._last_bd_read_bytes = 0
    bd._last_bd_read_time_ns = 0
    bd._last_bd_wait_time_ns = 0
    bd._last_bd_proc_events = 0
    bd._last_bd_proc_time_ns = 0

    batches = bd._batch_envelopes()
    envelope = next(batches)

    assert bytes(envelope.smd) == b"smd"
    assert [call for call in calls if call == ("send", 0)] == [
        ("send", 0),
        ("send", 0),
    ]
    with pytest.raises(StopIteration):
        next(batches)
    assert responses == [], 'termination must be received, not only probed'


def test_mpi_events_yield_envelope_for_cpu_and_gpu(monkeypatch):
    from psana.psexp import events as events_module
    from psana.psexp.events import BatchEnvelope, Events

    class _FakeEventManager:
        def __init__(self, view, *_args):
            self._items = iter(view)

        def __iter__(self):
            return self

        def __next__(self):
            return EventEnvelope(next(self._items))

        def get_bd_read_stats(self):
            return 0, 0.0

    monkeypatch.setattr(events_module, "EventManager", _FakeEventManager)
    dgrams = [[gpu_events_module._GpuOnlyDgram(11)]]
    envelopes = iter([BatchEnvelope(smd=dgrams)])
    common = dict(
        configs=[],
        dm=SimpleNamespace(),
        max_retries=0,
        use_smds=[],
        shared_state=SimpleNamespace(),
        batch_source=envelopes,
    )

    cpu_events = Events(**common)
    cpu_envelope = next(cpu_events)
    assert isinstance(cpu_envelope, EventEnvelope)
    assert cpu_envelope.dgrams[0].timestamp() == 11
    assert cpu_envelope.gpu_state is None
    with pytest.raises(StopIteration):
        next(cpu_events)

    gpu_state = object()

    class _FakeGpuManager:
        def __init__(self):
            self.finished = False

        def process_batch(self, _smd, _gpu):
            yield EventEnvelope(
                [gpu_events_module._GpuOnlyDgram(12)],
                gpu_state=gpu_state,
            )

        def finish(self):
            self.finished = True
            return iter(())

    gpu_envelopes = iter([BatchEnvelope(smd=[], gpu=b"gpu")])
    common["batch_source"] = gpu_envelopes
    gpu_manager = _FakeGpuManager()
    common["gpu_manager"] = gpu_manager
    gpu_events = Events(**common)
    gpu_envelope = next(gpu_events)
    assert isinstance(gpu_envelope, EventEnvelope)
    assert gpu_envelope.dgrams[0].timestamp() == 12
    assert gpu_envelope.gpu_state is gpu_state
    with pytest.raises(StopIteration):
        next(gpu_events)
    assert gpu_manager.finished


def test_mpi_events_stop_before_requesting_another_batch():
    from psana.psexp.events import Events

    def fail_if_consumed():
        pytest.fail("requested a batch after terminate")
        yield

    events = Events(
        configs=[],
        dm=SimpleNamespace(),
        max_retries=0,
        use_smds=[],
        shared_state=SimpleNamespace(
            terminate_flag=SimpleNamespace(value=True)
        ),
        batch_source=fail_if_consumed(),
    )

    with pytest.raises(StopIteration):
        next(events)


def test_gpu_io_error_aborts_mpi_job():
    from psana.gpu.gpu_mpi import gpu_error_handler

    abort_calls = []

    class _FakeComm:
        def Get_rank(self):
            return 0

        def Abort(self, code):
            abort_calls.append(code)

    error = RuntimeError("KvikIO pread failed")
    handler = gpu_error_handler(_FakeComm())
    assert handler.__exit__(type(error), error, None) is True
    assert abort_calls == [1]


def test_exact_result_key_for_one_gpu_detector():
    arr = object()
    state = GpuEventState(
        {"jungfrau.calib": arr},
        detector_names=["jungfrau"],
    )

    with pytest.raises(KeyError):
        state.get("calib")
    assert state.get("jungfrau.calib")._arr is arr


def test_exact_result_key_for_multiple_gpu_detectors():
    state = GpuEventState(
        {"jungfrau.calib": object(), "epix.calib": object()},
        detector_names=["jungfrau", "epix"],
    )

    with pytest.raises(KeyError, match="not available"):
        state.get("calib")


# ---------------------------------------------------------------------------
# Phase 3: GpuSubbatchView, estimate_subbatch_bytes, _split_subbatches
# ---------------------------------------------------------------------------

import struct

from psana.gpu.gpu_batch import (
    GPU_BATCH_MAGIC,
    GPU_BATCH_VERSION,
    GPU_DESC_FLAG_VALID,
    GPU_DESC_NBYTES,
    GPU_EVENT_NBYTES,
    GPU_HEADER_NBYTES,
    GpuBatchFormatError,
    GpuBatchView,
    GpuSubbatchView,
)
from psana.gpu.gpu_detector import DenseInputPreparer


def _make_batch(n_events, descs_per_event=2, bd_size=1024, stream_ids=None,
                timestamps=None):
    """Build a minimal valid GPUBAT1 binary for unit testing.

    All events share the same layout: ``descs_per_event`` descriptors each,
    with bd_size bytes of bigdata per descriptor.  Stream IDs default to
    [0, 1, ..., descs_per_event-1].

    ``timestamps`` overrides the default ``1000 + i`` values.  Pass realistic
    64-bit values when the behaviour under test depends on timestamp ordering:
    small consecutive ints iterate in sorted order inside a set, so they hide
    hash-order bugs.
    """
    if stream_ids is None:
        stream_ids = list(range(descs_per_event))
    if timestamps is None:
        timestamps = [1000 + i for i in range(n_events)]
    elif len(timestamps) != n_events:
        raise ValueError("timestamps must have exactly n_events entries")
    n_desc     = n_events * descs_per_event
    evt_offset = GPU_HEADER_NBYTES
    dsc_offset = evt_offset + n_events * GPU_EVENT_NBYTES
    total      = dsc_offset + n_desc * GPU_DESC_NBYTES
    mask       = sum(1 << s for s in stream_ids)

    buf = bytearray(total)
    struct.pack_into('<11Q', buf, 0,
        GPU_BATCH_MAGIC, GPU_BATCH_VERSION, GPU_HEADER_NBYTES,
        GPU_EVENT_NBYTES, GPU_DESC_NBYTES, n_events, n_desc,
        mask, evt_offset, dsc_offset, total,
    )
    for i in range(n_events):
        struct.pack_into('<5Q', buf, evt_offset + i * GPU_EVENT_NBYTES,
            i, timestamps[i], i * descs_per_event, descs_per_event, 0)
    for i in range(n_desc):
        stream_i = stream_ids[i % descs_per_event]
        struct.pack_into('<7Q', buf, dsc_offset + i * GPU_DESC_NBYTES,
            i // descs_per_event, stream_i, 0, bd_size, 0, GPU_DESC_FLAG_VALID, 0)
    return bytes(buf)


class _FakeDetForEstimate:
    """Minimal stand-in for DenseInputPreparer used in estimate_subbatch_bytes tests."""
    _pixel_bytes = 2

    def __init__(self, n_segs, nrows, ncols, n_routed_segs=None):
        if n_routed_segs is None:
            n_routed_segs = n_segs
        self._field_handles_by_segment = {
            segment: object() for segment in range(n_routed_segs)
        }
        self.det_shape = (n_segs, nrows, ncols)
        self._n_segments   = n_segs
        self._nrows          = nrows
        self._ncols          = ncols
        self.binding = SimpleNamespace(has_sources=lambda streams: 0 in streams)
        self._sources_by_stream = {0: (), 1: ()}

    def estimate_subbatch_bytes(self, n_events):
        return DenseInputPreparer.estimate_subbatch_bytes(self, n_events)


def _new_splitting_gpu_events(det, budget_bytes):
    """Create a minimal manager with enough state for _split_subbatches."""
    events = GpuEventManager.__new__(GpuEventManager)
    events.input_preparers = {'jungfrau': det}
    events._subbatch_budget_bytes = budget_bytes
    return events


# -- GpuSubbatchView tests ---------------------------------------------------

class TestGpuSubbatchView:

    def test_n_events(self):
        gv = GpuBatchView(_make_batch(5))
        sb = GpuSubbatchView(gv, 1, 4)
        assert sb.n_events == 3

    def test_has_work(self):
        gv = GpuBatchView(_make_batch(5))
        assert GpuSubbatchView(gv, 0, 3).has_work is True

    def test_empty_subbatch_raises(self):
        gv = GpuBatchView(_make_batch(5))
        with pytest.raises(ValueError, match="empty range"):
            GpuSubbatchView(gv, 2, 2)

    def test_out_of_range_raises(self):
        gv = GpuBatchView(_make_batch(3))
        with pytest.raises(ValueError):
            GpuSubbatchView(gv, 0, 4)   # event_end > n_events

    def test_timestamps(self):
        gv = GpuBatchView(_make_batch(5))
        sb = GpuSubbatchView(gv, 2, 5)
        assert sb.timestamps == (1002, 1003, 1004)

    def test_timestamps_keep_event_order_for_real_timestamps(self):
        """Delivery order must follow GPUBAT1 event order, not hash order.

        Regression guard: timestamps was a frozenset.  Small consecutive test
        values iterate sorted by luck, so only realistic (seconds << 32 |
        nanoseconds) values expose the scrambling.
        """
        sec = 1788471481
        real_ts = [(sec << 32) | (n * 8_333_333) for n in range(12)]
        assert list(frozenset(real_ts)) != real_ts, (
            "precondition: these timestamps must iterate out of order in a set, "
            "otherwise this test cannot detect the regression"
        )

        gv = GpuBatchView(_make_batch(12, timestamps=real_ts))
        sb = GpuSubbatchView(gv, 0, 12)
        assert sb.timestamps == tuple(real_ts)
        # iter_events() is the independently-ordered path; the two must agree.
        assert [e.timestamp for e in sb.iter_events()] == list(sb.timestamps)

    def test_timestamps_dedupe_without_losing_order(self):
        gv = GpuBatchView(_make_batch(4, timestamps=[7, 9, 7, 8]))
        sb = GpuSubbatchView(gv, 0, 4)
        assert sb.timestamps == (7, 9, 8)

    def test_iter_events_first_desc_reindexed(self):
        """first_desc must be relative to the subbatch's own desc_table."""
        # 4 events, 3 descs each.  Subbatch [1, 3) covers events 1 and 2.
        gv   = GpuBatchView(_make_batch(4, descs_per_event=3, stream_ids=[0, 1, 2]))
        sb   = GpuSubbatchView(gv, 1, 3)
        evts = list(sb.iter_events())

        # Event 1 → first_desc=0,  n_desc=3
        # Event 2 → first_desc=3,  n_desc=3
        assert [e.first_desc for e in evts] == [0, 3]
        assert [e.n_desc     for e in evts] == [3, 3]

    def test_iter_events_preserves_timestamps_and_batch_event_index(self):
        gv   = GpuBatchView(_make_batch(5))
        sb   = GpuSubbatchView(gv, 2, 5)
        evts = list(sb.iter_events())
        assert [e.timestamp         for e in evts] == [1002, 1003, 1004]
        assert [e.batch_event_index for e in evts] == [2,    3,    4]

    def test_total_read_bytes(self):
        # 3 events, 2 descs each, 2048 bytes per desc
        # subbatch [0, 2): 2 events × 2 descs × 2048 = 8192
        gv = GpuBatchView(_make_batch(3, descs_per_event=2, bd_size=2048))
        sb = GpuSubbatchView(gv, 0, 2)
        assert sb.total_read_bytes == 2 * 2 * 2048

    def test_whole_batch_subbatch(self):
        """A subbatch covering the entire batch is identical to the parent."""
        gv   = GpuBatchView(_make_batch(4))
        sb   = GpuSubbatchView(gv, 0, 4)
        full = list(gv.iter_events())
        sub  = list(sb.iter_events())
        assert [e.timestamp for e in sub] == [e.timestamp for e in full]
        # first_desc for subbatch-0 must equal the parent's first_desc
        # (both start from 0 for the first event)
        assert sub[0].first_desc == full[0].first_desc == 0


# -- DenseInputPreparer.estimate_subbatch_bytes tests --------------------------------

class TestEstimateSubbatchBytes:

    def test_returns_zero_for_n_events_zero(self):
        det = _FakeDetForEstimate(4, 512, 1024)
        assert det.estimate_subbatch_bytes(0) == 0

    def test_linear_in_n_events(self):
        det = _FakeDetForEstimate(4, 512, 1024)
        e1  = det.estimate_subbatch_bytes(1)
        e10 = det.estimate_subbatch_bytes(10)
        assert e10 == 10 * e1

    def test_formula_accounts_for_dense_output_and_gather_map(self):
        det = _FakeDetForEstimate(
            n_segs=32, nrows=512, ncols=1024,
            n_routed_segs=12,
        )
        expected = 32 * 512 * 1024 * 2 + 32 + 2 * 7 * 8
        assert det.estimate_subbatch_bytes(1) == expected

    def test_formula_defaults_to_all_input_segments(self):
        det = _FakeDetForEstimate(n_segs=8, nrows=256, ncols=512)
        expected = 1 * 8 * 256 * 512 * 2 + 8 + 2 * 7 * 8
        assert det.estimate_subbatch_bytes(1) == expected


# -- _split_subbatches tests --------------------------------------------------

class TestSplitSubbatches:

    def _events_and_det(self, n_segs, nrows, ncols, budget_bytes):
        det    = _FakeDetForEstimate(n_segs, nrows, ncols)
        events = _new_splitting_gpu_events(det, budget_bytes)
        return events, det

    def test_no_split_when_budget_large(self):
        events, det = self._events_and_det(4, 512, 1024, budget_bytes=10 * 1024**3)
        gv = GpuBatchView(_make_batch(6))
        sbs = events._split_subbatches(gv)
        assert len(sbs) == 1
        assert sbs[0]._start == 0 and sbs[0]._end == 6

    def test_splits_into_equal_halves(self):
        # 4 events, bd_size=0 (no raw input cost).
        # Budget = exactly 2 events of input preparation cost.
        det    = _FakeDetForEstimate(4, 512, 1024)
        per_ev = det.estimate_subbatch_bytes(1)
        events = _new_splitting_gpu_events(det, per_ev * 2)

        # bd_size=0 → raw cost = 0, only input preparation cost counts
        gv  = GpuBatchView(_make_batch(4, descs_per_event=2, bd_size=0))
        sbs = events._split_subbatches(gv)
        assert len(sbs) == 2
        assert sbs[0]._start == 0 and sbs[0]._end == 2
        assert sbs[1]._start == 2 and sbs[1]._end == 4

    def test_parser_slot_metadata_counts_toward_subbatch_budget(self):
        det = _FakeDetForEstimate(1, 1, 1)
        per_dgram = 100
        per_event = det.estimate_subbatch_bytes(1) + 2 * per_dgram
        events = _new_splitting_gpu_events(det, per_event * 2)
        events.gpu_xtc_parser = SimpleNamespace(
            estimate_batch_bytes=lambda n_dgrams: n_dgrams * per_dgram
        )

        gv = GpuBatchView(
            _make_batch(4, descs_per_event=2, bd_size=0)
        )
        subbatches = events._split_subbatches(gv)

        assert [(batch._start, batch._end) for batch in subbatches] == [
            (0, 2),
            (2, 4),
        ]

    def test_splitter_rejects_indivisible_event_above_capacity(self):
        det    = _FakeDetForEstimate(4, 512, 1024)
        events = _new_splitting_gpu_events(det, budget_bytes=1)   # effectively 0
        gv     = GpuBatchView(_make_batch(3, bd_size=0))
        from psana.gpu.gpu_budget import GpuMemoryPressureError
        with pytest.raises(GpuMemoryPressureError, match='cannot fit alone'):
            events._split_subbatches(gv)

    def test_event_order_preserved(self):
        det    = _FakeDetForEstimate(4, 512, 1024)
        per_ev = det.estimate_subbatch_bytes(1)
        events = _new_splitting_gpu_events(det, per_ev * 2)
        gv     = GpuBatchView(_make_batch(6, bd_size=0))
        sbs    = events._split_subbatches(gv)
        all_ts = []
        for sb in sbs:
            all_ts.extend(e.timestamp for e in sb.iter_events())
        assert all_ts == [1000, 1001, 1002, 1003, 1004, 1005]

    def test_empty_batch_returns_empty_list(self):
        det    = _FakeDetForEstimate(4, 512, 1024)
        events = _new_splitting_gpu_events(det, 10 * 1024**3)
        # build a batch with 0 events
        hdr_bytes = GPU_HEADER_NBYTES
        buf = bytearray(hdr_bytes)
        struct.pack_into('<11Q', buf, 0,
            GPU_BATCH_MAGIC, GPU_BATCH_VERSION, GPU_HEADER_NBYTES,
            GPU_EVENT_NBYTES, GPU_DESC_NBYTES, 0, 0, 0,
            hdr_bytes, hdr_bytes, hdr_bytes,
        )
        gv  = GpuBatchView(bytes(buf), validate=True)
        sbs = events._split_subbatches(gv)
        assert sbs == []

    def test_subbatch_estimates_stay_within_budget(self):
        """For each subbatch, estimated bytes <= budget (except single-event overflows)."""
        det    = _FakeDetForEstimate(4, 512, 1024)
        per_ev = det.estimate_subbatch_bytes(1)
        budget = per_ev * 3   # 3 events per subbatch max
        events = _new_splitting_gpu_events(det, budget)
        gv     = GpuBatchView(_make_batch(10, bd_size=0))
        sbs    = events._split_subbatches(gv)
        for sb in sbs:
            sb_est = det.estimate_subbatch_bytes(sb.n_events)
            assert sb_est <= budget or sb.n_events == 1, (
                f"subbatch has {sb.n_events} events, "
                f"estimated {sb_est} bytes > budget {budget}"
            )


class TestAutoGpuBudgetDivides:
    """_GpuBudget.auto() must split the device between co-resident ranks."""

    def test_auto_divides_device_total(self, monkeypatch):
        from psana.gpu.gpu_budget import _GpuBudget

        total = 40 * 1024**3
        monkeypatch.setitem(
            sys.modules,
            "cupy",
            SimpleNamespace(
                cuda=SimpleNamespace(
                    Device=lambda: SimpleNamespace(mem_info=(total, total))
                )
            ),
        )
        assert _GpuBudget.auto(n_bd_ranks=1).limit() == total
        assert _GpuBudget.auto(n_bd_ranks=4).limit() == total // 4

    def test_auto_falls_back_when_cuda_missing(self, monkeypatch):
        from psana.gpu.gpu_budget import _GpuBudget

        monkeypatch.setitem(sys.modules, "cupy", None)
        # Sentinel limit keeps reserve() usable on CPU-only nodes.
        assert _GpuBudget.auto(n_bd_ranks=4).limit() == 1024**4


def test_gpu_event_manager_defaults_to_one_bd_per_gpu():
    """The serial path has a single rank, so it keeps the whole device."""
    import inspect

    sig = inspect.signature(GpuEventManager.__init__)
    assert sig.parameters["n_bd_per_gpu"].default == 1


class TestKvikioSlotBufferBudget:
    """Input-slot growth must charge the budget exactly what it holds.

    Regression guard: the reader used to release the whole old size and then
    reserve the whole new size.  The old buffer was still allocated at that
    point, so the committed total under-reported it, and a failed allocation
    left the budget permanently wrong.
    """

    class _FakeArr:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    def _reader(self, budget, n_slots=2, fail_at=None):
        """Build a reader without importing cupy/kvikio."""
        from psana.gpu.gpu_kvikio_read import KvikioGpuReader

        calls = []

        def _empty(nbytes, dtype=None):
            calls.append(nbytes)
            if fail_at is not None and nbytes >= fail_at:
                raise RuntimeError("simulated cudaMalloc failure")
            return np.empty(nbytes, dtype=dtype)

        rdr = object.__new__(KvikioGpuReader)
        rdr.cp = SimpleNamespace(empty=_empty, uint8="uint8")
        rdr._slot_bufs = [None] * n_slots
        rdr._n_slots = n_slots
        rdr._budget = budget
        return rdr, calls

    def test_first_allocation_charges_full_size(self):
        from psana.gpu.gpu_budget import _GpuBudget

        budget = _GpuBudget(limit_bytes=1000)
        rdr, _ = self._reader(budget)
        rdr._ensure_slot_buffer(0, 400)
        assert budget.committed() == 400

    def test_growth_retains_only_new_capacity_after_replacement(self):
        from psana.gpu.gpu_budget import _GpuBudget

        budget = _GpuBudget(limit_bytes=1100)  # old 400 + replacement 700 at peak
        rdr, _ = self._reader(budget)
        rdr._ensure_slot_buffer(0, 400)
        rdr._ensure_slot_buffer(0, 700)
        # Holds one 700-byte buffer, not 400 + 700 and not 700 - 400.
        assert budget.committed() == 700
        assert rdr._slot_bufs[0].nbytes == 700

    def test_repeated_growth_tracks_bytes_held(self):
        from psana.gpu.gpu_budget import _GpuBudget

        budget = _GpuBudget(limit_bytes=10_000)
        rdr, _ = self._reader(budget, n_slots=2)
        for size in (100, 250, 900, 1300):
            rdr._ensure_slot_buffer(0, size)
        rdr._ensure_slot_buffer(1, 500)
        held = sum(b.nbytes for b in rdr._slot_bufs if b is not None)
        assert budget.committed() == held == 1800

    def test_shrink_is_a_noop_and_keeps_the_buffer(self):
        from psana.gpu.gpu_budget import _GpuBudget

        budget = _GpuBudget(limit_bytes=1000)
        rdr, calls = self._reader(budget)
        rdr._ensure_slot_buffer(0, 800)
        rdr._ensure_slot_buffer(0, 200)   # smaller — must reuse, not realloc
        assert calls == [800]
        assert budget.committed() == 800

    def test_failed_allocation_rolls_back_the_reservation(self):
        from psana.gpu.gpu_budget import _GpuBudget

        budget = _GpuBudget(limit_bytes=10_000)
        rdr, _ = self._reader(budget, fail_at=5_000)
        rdr._ensure_slot_buffer(0, 400)
        with pytest.raises(RuntimeError, match="simulated"):
            rdr._ensure_slot_buffer(0, 6_000)
        # Still holding only the original 400 bytes.
        assert budget.committed() == 400
        assert rdr._slot_bufs[0].nbytes == 400

    def test_budget_pressure_error_leaves_committed_intact(self):
        from psana.gpu.gpu_budget import _GpuBudget, GpuMemoryPressureError

        budget = _GpuBudget(limit_bytes=1000)
        rdr, calls = self._reader(budget)
        rdr._ensure_slot_buffer(0, 900)
        with pytest.raises(GpuMemoryPressureError):
            rdr._ensure_slot_buffer(1, 900)
        # Rejected before allocating; the held 900 is still counted once.
        assert calls == [900]
        assert budget.committed() == 900

    def test_works_without_a_budget(self):
        rdr, calls = self._reader(budget=None)
        rdr._ensure_slot_buffer(0, 128)
        assert calls == [128]
        assert rdr._slot_bufs[0].nbytes == 128


class TestDescTableDensity:
    """GPUBAT1 desc rows must be dense: contiguous, fully owned, all VALID.

    GpuEventDgrams indexes the reader's desc table positionally as
    desc_table[event.first_desc + i], and GpuSubbatchView re-indexes by
    subtraction. iter_read_descs() drops non-VALID rows. If the table is sparse
    in either sense the two views disagree and detector consumers could read
    another event's payload, so the parser must reject it.
    """

    @staticmethod
    def _batch(event_ranges, desc_owners, flags=None, n_desc=None,
               stream_mask=0b11):
        """Build a GPUBAT1 with explicit (first_desc, n_desc) per event."""
        n_events = len(event_ranges)
        if n_desc is None:
            n_desc = len(desc_owners)
        if flags is None:
            flags = [GPU_DESC_FLAG_VALID] * len(desc_owners)
        evt_off = GPU_HEADER_NBYTES
        dsc_off = evt_off + n_events * GPU_EVENT_NBYTES
        total = dsc_off + n_desc * GPU_DESC_NBYTES
        buf = bytearray(total)
        struct.pack_into('<11Q', buf, 0,
            GPU_BATCH_MAGIC, GPU_BATCH_VERSION, GPU_HEADER_NBYTES,
            GPU_EVENT_NBYTES, GPU_DESC_NBYTES, n_events, n_desc,
            stream_mask, evt_off, dsc_off, total)
        for i, (first_desc, cnt) in enumerate(event_ranges):
            struct.pack_into('<5Q', buf, evt_off + i * GPU_EVENT_NBYTES,
                             i, 1000 + i, first_desc, cnt, 0)
        for i, owner in enumerate(desc_owners):
            struct.pack_into('<7Q', buf, dsc_off + i * GPU_DESC_NBYTES,
                             owner, owner, 0, 1024, 0, flags[i], 0)
        return bytes(buf)

    def test_dense_table_is_accepted(self):
        gv = GpuBatchView(
            self._batch([(0, 2), (2, 2)], [0, 0, 1, 1]), validate=True
        )
        assert gv.header.n_events == 2

    def test_gap_between_events_is_rejected(self):
        # event 0 -> descs 0,1 ; event 1 -> descs 3,4 ; desc 2 orphaned.
        with pytest.raises(GpuBatchFormatError, match="not contiguous"):
            GpuBatchView(
                self._batch([(0, 2), (3, 2)], [0, 0, 0, 1, 1]), validate=True
            )

    def test_trailing_unowned_rows_are_rejected(self):
        # Events cover 4 rows but the header declares 5.
        with pytest.raises(GpuBatchFormatError, match="events account for"):
            GpuBatchView(
                self._batch([(0, 2), (2, 2)], [0, 0, 1, 1, 1], n_desc=5),
                validate=True,
            )

    def test_overlapping_event_ranges_are_rejected(self):
        # event 1 restarts at 1, so row 1 would be read by both events.
        with pytest.raises(GpuBatchFormatError, match="not contiguous"):
            GpuBatchView(
                self._batch([(0, 2), (1, 2)], [0, 0, 1]), validate=True
            )

    def test_non_valid_desc_is_rejected(self):
        """A skipped row would shift every later event's descriptors."""
        with pytest.raises(GpuBatchFormatError, match="not marked VALID"):
            GpuBatchView(
                self._batch(
                    [(0, 2), (2, 2)], [0, 0, 1, 1],
                    flags=[GPU_DESC_FLAG_VALID, 0,
                           GPU_DESC_FLAG_VALID, GPU_DESC_FLAG_VALID],
                ),
                validate=True,
            )

    def test_stream_absent_from_mask_still_rejected(self):
        # Regression: the mask/stream checks used to sit under an
        # `if flags & VALID` branch; they must still run unconditionally.
        with pytest.raises(GpuBatchFormatError, match="not present in gpu_stream_mask"):
            GpuBatchView(
                self._batch([(0, 1)], [0], stream_mask=0b10), validate=True
            )

    def test_empty_batch_passes_density_check(self):
        gv = GpuBatchView(self._batch([], [], n_desc=0), validate=True)
        assert gv.has_work is False


@pytest.mark.parametrize('preparsed', [False, True])
def test_event_pool_submits_two_slots_without_host_stream_joins(monkeypatch, preparsed):
    """Input events order GPU work; only retirement may join execution streams."""
    from psana.gpu.gpu_input_window import InputWindow
    from psana.gpu.gpu_kvikio_read import DESC_NCOLS

    class Stream(_FakeStream):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.waited = []

        def wait_event(self, event):
            self.waited.append(event)

    class Ready(_FakeEvent):
        def __init__(self):
            super().__init__()
            self.done = False
            self.synchronize_calls = 0

        def synchronize(self):
            self.synchronize_calls += 1
            self.done = True

    Stream.null = Stream()
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(
        cuda=SimpleNamespace(Stream=Stream, Event=_FakeEvent)))
    pool = EventPool(n=2)
    windows, records, readiness = [], [], []
    try:
        for slot in range(2):
            ready = Ready()
            readiness.append(ready)
            window = InputWindow(1, slot, SimpleNamespace(n_dgrams=0, walk_done=ready),
                                 np.empty((0, DESC_NCOLS), dtype=np.uint64))
            windows.append(window)
            class Parser:
                def parse_window(self, read, stream, *, batch_id):
                    assert stream is pool.streams[slot]
                    return window
            kwargs = (dict(input_windows=(window,)) if preparsed
                      else dict(xtc_parser=Parser()))
            records.append(pool.submit(None, None, [slot], **kwargs))
            assert not window.close()  # execution lease still owns the input
        assert pool.active_count == 2
        assert Stream.null.synchronize_calls == 0
        for stream, ready in zip(pool.streams, readiness):
            assert stream.non_blocking
            assert stream.waited == [ready]
            assert ready.synchronize_calls == 0
            assert stream.synchronize_calls == 0
        with pytest.raises(RuntimeError, match='before retirement finished'):
            pool.submit(None, None, [2])
        assert pool.begin_retire_next() is records[0]
        assert pool.streams[0].synchronize_calls == 1
        assert pool.streams[1].synchronize_calls == 0
        pool.finish_retire_next()
        assert windows[0].released and not windows[1].released
    finally:
        list(pool.flush())
        for window in windows:
            window.close()
