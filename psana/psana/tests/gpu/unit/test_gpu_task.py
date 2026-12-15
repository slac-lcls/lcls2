"""Host declarations, exact uploads, transactional refresh and setup boundaries."""
import pickle
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from psana.gpu import GpuTask
from psana.gpu.gpu_task import RequestedConstants, prepare_task_inputs
from psana.gpu.gpu_budget import _GpuBudget, GpuMemoryPressureError
from psana.psexp.ds_base import DataSourceBase, DsParms


def noop(evt, stream):
    raise AssertionError('Stage 2 must not invoke callbacks')


def params(**kwargs):
    return DsParms(5, 0, 0, False, None, '', 0, False, [], 0, [], '', **kwargs)


@pytest.fixture
def cpu_uploads(monkeypatch):
    log = []
    def empty(shape, dtype):
        log.append(('allocate', shape, np.dtype(dtype)))
        return np.empty(shape, dtype=dtype)
    stream = NS(synchronize=lambda: log.append('upload-complete'))
    monkeypatch.setitem(sys.modules, 'cupy', NS(empty=empty, cuda=NS(get_current_stream=lambda: stream)))
    return log


def test_declaration_is_host_only_deduplicated_immutable_and_picklable(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    inputs = ['jf.raw', ('jf', 'raw', 'raw'), 'jf.raw']
    task = GpuTask(noop, inputs, [('jf', 'pixel_gain')] * 2)
    inputs.clear()
    assert task.inputs == ('jf.raw', ('jf', 'raw', 'raw'))
    assert task.calibconst == (('jf', 'pixel_gain'),)
    assert pickle.loads(pickle.dumps(task)) == task
    with pytest.raises(AttributeError):
        task.inputs = ()


@pytest.mark.parametrize('kwargs,error', [
    ({'function': 42}, TypeError),   # None now means 'not given' -> ValueError below
    ({'inputs': 'jf.raw'}, TypeError),
    ({'inputs': ['jf.calib']}, ValueError),
    ({'inputs': ['.raw']}, ValueError),
    ({'inputs': [('jf', 'config', 'raw')]}, ValueError),
    ({'inputs': [('jf', 'raw')]}, TypeError),
    ({'calibconst': ['pixel_gain']}, TypeError),
    ({'calibconst': [('jf', '')]}, ValueError),
])
def test_bad_declarations(kwargs, error):
    with pytest.raises(error):
        GpuTask(**dict({'function': noop}, **kwargs))


# ---------------------------------------------------------------------------
# Stateful declarations (PR #270 phase 1, step A). Host-only, like the rest.

from functools import partial

from psana.gpu import GpuTaskWorker


class _Worker(GpuTaskWorker):
    def __init__(self, label='w'):
        self.label = label

    def process(self, batch, stream):
        raise AssertionError('declaration tests must not invoke process')


def test_factory_declaration_worker_contract_and_dispatch_guard(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    task = GpuTask(factory=partial(_Worker, label='cube'), inputs=['jf.raw', 'jf.raw'],
                   state_bytes_per_stream=np.int64(8 << 20))
    assert task.stateful and task.function is None and task.inputs == ('jf.raw',)
    assert task.state_bytes_per_stream == 8 << 20 and type(task.state_bytes_per_stream) is int
    assert pickle.loads(pickle.dumps(task)).factory().label == 'cube'
    assert not GpuTask(noop, ['jf.raw']).stateful

    # The ABC: process is required, every hook defaults to a no-op.
    with pytest.raises(TypeError, match='process'):
        type('NoProcess', (GpuTaskWorker,), {})()
    w = _Worker()
    assert all(getattr(w, h)(None, None) is None for h in
               ('begin_run', 'begin_step', 'end_step', 'end_run')) and w.close() is None

    # A factory task submitted without its worker instance fails loudly.
    from psana.gpu.gpu_producer import dispatch_task
    with pytest.raises(RuntimeError, match='without its per-stream worker'):
        dispatch_task(task, NS(size=3), {}, None, [], None, None, None)


@pytest.mark.parametrize('kwargs,match', [
    ({}, 'exactly one'),
    ({'function': noop, 'factory': _Worker}, 'exactly one'),
    ({'function': noop, 'state_bytes_per_stream': 1}, 'requires factory'),
    ({'factory': _Worker, 'aggregate_outputs': {'c': {'n': 'sum'}}}, 'go together'),
    ({'factory': _Worker, 'aggregate_outputs': {'c': {'n': 'mean'}}, 'aggregate_sink': print},
     'unsupported op'),
])
def test_bad_stateful_declarations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GpuTask(**kwargs)


def test_routing_and_source_validation_before_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    task = GpuTask(noop, ['jf.raw'])
    with pytest.raises(ValueError, match='requires gpu_det'):
        params(gpu_fn=task)
    with pytest.raises(ValueError, match='task detectors'):
        params(gpu_fn=task, gpu_det='other')
    assert params(gpu_fn=task, hybrid_det='jf').gpu_fn is task
    for kwargs in ({'files': ['a.xtc2']}, {'exp': 'x', 'shmem': 'tag'}, {'exp': 'x', 'drp': True}):
        with pytest.raises(NotImplementedError, match='experiment/run'):
            DataSourceBase.__init__(NS(), gpu_fn=task, **kwargs)
    ds = NS(get_filter_timestamps=lambda x: np.array([], dtype=np.uint64))
    DataSourceBase.__init__(ds, exp='x', gpu_det='jf', gpu_fn=task)
    assert ds.dsparms.gpu_fn is task and ds.batch_size == 20


@pytest.mark.parametrize('routing,with_task,expected', [
    ({}, False, 1000),
    ({'gpu_det': [], 'hybrid_det': []}, False, 1000),
    ({'gpu_det': 'jf'}, False, 20),
    ({'gpu_det': ['jf']}, True, 20),
    ({'hybrid_det': 'jf'}, False, 20),
    ({'hybrid_det': ['jf']}, True, 20),
])
@pytest.mark.parametrize('explicit_batch', [None, 1, 1000])
def test_datasource_batch_defaults_and_overrides_before_cuda(
        monkeypatch, routing, with_task, expected, explicit_batch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    kwargs = dict(exp='x', detectors=['jf', 'cpu_detector'], **routing)
    if with_task:
        kwargs['gpu_fn'] = GpuTask(noop, ['jf.raw'])
    if explicit_batch is not None:
        kwargs['batch_size'] = expected = explicit_batch
    ds = NS(get_filter_timestamps=lambda x: np.array([], dtype=np.uint64))
    DataSourceBase.__init__(ds, **kwargs)
    assert ds.batch_size == ds.dsparms.batch_size == expected


def test_empty_requests_touch_neither_source_nor_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    store = RequestedConstants((), _GpuBudget(0))
    assert not store.refresh(None)
    with pytest.raises(KeyError, match='not declared'):
        store.get('jf', 'pedestals')


@pytest.mark.parametrize('value', [np.array(3, np.uint32), np.empty((0, 3), np.float32),
                                    np.arange(60).reshape(6, 10)[::2, ::2],
                                    np.arange(60, dtype=np.float64).reshape(3, 10, 2)])
def test_gain_only_preserves_scalar_empty_and_segment_layout(value, cpu_uploads):
    budget = _GpuBudget(value.nbytes)
    store = RequestedConstants([('jf', 'pixel_gain')] * 2, budget)
    source = {'jf': {'pixel_gain': (value, {'not_uploaded': object()})}}
    assert store.refresh(source)
    actual = store.get('jf', 'pixel_gain')
    assert actual.shape == value.shape and actual.dtype == value.dtype
    np.testing.assert_array_equal(actual, value)
    assert len(cpu_uploads) == 2 and budget.committed() == value.nbytes
    assert not store.refresh(source) and len(cpu_uploads) == 2
    store.close()
    assert budget.committed() == value.nbytes  # retained alias owns its charge
    del actual
    assert budget.committed() == 0


@pytest.mark.parametrize('bad', [object(), np.array(['text']), np.array([object()]),
                                np.array([1], dtype='>i4')])
def test_invalid_values_rejected_before_any_upload(bad, cpu_uploads):
    store = RequestedConstants([('jf', 'pixel_gain'), ('jf', 'bad')], _GpuBudget(100))
    with pytest.raises(TypeError, match='native numeric'):
        store.refresh({'jf': {'pixel_gain': np.array([1.]), 'bad': bad}})
    assert not cpu_uploads


def test_missing_key_rejected_even_when_other_keys_exist(cpu_uploads):
    store = RequestedConstants([('jf', 'pixel_gain')], _GpuBudget(100))
    with pytest.raises(KeyError, match='pixel_gain'):
        store.refresh({'jf': {'pedestals': np.array([1.])}})
    assert not cpu_uploads


def test_inplace_change_replaces_only_requested_changed_values(cpu_uploads):
    store = RequestedConstants([('jf', 'pixel_gain'), ('jf', 'pixel_status')], _GpuBudget(100))
    gain, status = np.array([1., np.nan]), np.array([2], np.uint8)
    source = {'jf': {'pixel_gain': gain, 'pixel_status': status}}
    store.refresh(source)
    old, same = store.get('jf', 'pixel_gain'), store.get('jf', 'pixel_status')
    assert not store.refresh(source)  # unchanged NaNs do not trigger uploads
    gain[0] = 5
    cpu_uploads.clear()
    assert store.refresh(source)
    assert old[0] == 1 and store.get('jf', 'pixel_gain')[0] == 5
    assert store.get('jf', 'pixel_status') is same
    assert len(cpu_uploads) == 2


def test_replacement_budget_failure_preserves_previous_snapshot(cpu_uploads):
    budget = _GpuBudget(8)
    store = RequestedConstants([('jf', 'gain')], budget)
    store.refresh({'jf': {'gain': np.array(1., np.float64)}})
    cpu_uploads.clear()
    with pytest.raises(GpuMemoryPressureError):
        store.refresh({'jf': {'gain': np.array(2., np.float64)}})
    assert not cpu_uploads and budget.committed() == 8 and budget._held == 0
    assert store.get('jf', 'gain') == 1


def test_refresh_preserves_signed_zero_and_nan_bits(cpu_uploads):
    store = RequestedConstants([('jf', 'gain')], _GpuBudget(100))
    bits = np.array([0, 0x7ff8000000000001], np.uint64)
    source = {'jf': {'gain': bits.view(np.float64)}}
    store.refresh(source)
    bits[:] = [0x8000000000000000, 0x7ff8000000000002]
    assert store.refresh(source)
    np.testing.assert_array_equal(store.get('jf', 'gain').view(np.uint64), bits)


def test_dense_and_descriptor_selectors_preserve_sparse_segment_identity(monkeypatch):
    from test_gpu_raw_layout import raw_binding
    from psana.gpu.gpu_input import GpuDetectorBinding
    configs, raw = raw_binding()
    binding = GpuDetectorBinding('jf', canonical_segment_ids=raw.canonical_segment_ids,
        field_handles_by_segment={}, field_handles_by_name={('raw', 'raw'): raw.field_handles_by_segment})
    monkeypatch.setitem(sys.modules, 'cupy', None)
    args = dict(configs=configs, bindings={'jf': binding}, n_slots=2, budget=_GpuBudget(100))
    assert prepare_task_inputs(GpuTask(noop, [('jf', 'raw', 'raw')]), **args) == {}
    dense = prepare_task_inputs(GpuTask(noop, ['jf.raw']), **args)['jf.raw']
    assert dense.canonical_segment_ids == (9, 4)
    assert dense.det_shape == (2, 512, 1024)
    with pytest.raises(KeyError):
        prepare_task_inputs(GpuTask(noop, [('jf', 'raw', 'missing')]), **args)


def test_step_neither_drains_nor_refreshes_constants(monkeypatch, cpu_uploads):
    """BeginStep yields the transition and does not touch constants.

    Renamed from test_step_drains_but_does_not_refresh_constants: BeginStep
    no longer drains, so the old name asserted the opposite of what the body
    checks.

    One constant set per run is the supported model and BeginStep does not
    fetch the calibration DB, so there is nothing for a rescan to pick up.
    What must not happen is a constant reupload, which for shared constants
    would mean replacing an allocation that backs every peer on the device.

    Since #153 PR B step 4, BeginStep also no longer drains the pool -- each
    subbatch carries its own StepScope, so the next step's work may be
    submitted while the previous step's is in flight -- and the manager no
    longer calls run._handle_transition() itself. Both of those are asserted
    here so a regression on either shows up against the constants contract.
    """
    from psana.gpu import gpu_events as ge
    manager = ge.GpuEventManager.__new__(ge.GpuEventManager)
    manager._task_constants = RequestedConstants([('jf', 'gain')], _GpuBudget(100))
    manager.dsparms = NS(calibconst={'jf': {'gain': np.array(1.)}})
    manager._task_constants.refresh(manager.dsparms.calibconst)
    log = []
    manager.configs = []
    manager._flush_event_pool = lambda: iter(log.append('executions') or ())
    manager._group_inputs = NS(drain_idle=lambda: log.append('inputs'))

    def host(dgrams):
        log.append('host')
        # Even a changed host value must not be picked up mid-run.
        manager.dsparms.calibconst['jf']['gain'][...] = 2

    manager.run = NS(_handle_transition=host)
    manager._trim_gpu_caches = lambda: log.append('trim')
    manager._compute_subbatch_budget = lambda: log.append('admission') or 100
    monkeypatch.setattr(ge, '_iter_step_events',
                        lambda *a: [(ge.TransitionId.BeginStep, [])])

    # One delivered envelope: the BeginStep, carrying no GPU state.
    # _handle_steps queues rather than releases -- a packet's transitions must
    # follow its events, which have not been submitted yet -- so the release
    # that _process_batch performs is done explicitly here.
    delivered = list(manager._handle_steps({0: (b'x', [])}))
    delivered += list(manager._release_transitions())
    assert [e.dgrams for e in delivered] == [[]]
    assert delivered[0].gpu_state is None
    assert log == [], (
        'BeginStep must not drain, dispatch to the host, trim caches or '
        f'recompute admission; got {log}')
    # The device still holds what was uploaded at setup.
    assert manager._task_constants.get('jf', 'gain') == 1

    log.clear()
    list(manager._handle_steps({0: (b'x', [])}))
    list(manager._release_transitions())
    assert log == []


def test_the_documented_calibconst_contract_is_on_the_call_users_make():
    """The contract has to be where help(batch.calibconst) finds it.

    `batch` in a task callback is a ProducerContext, which delegates to
    BatchInputContext. Documenting only the inner method leaves the public
    call undocumented, which is how the snapshot semantics went unstated in
    the first place (review comment on PR 187).

    Asserted on the promises rather than on prose: that constants are a
    once-at-setup snapshot, that host mutation does not reach them, and that
    read-only is a contract rather than something CuPy enforces. A user
    relying on any of the three would corrupt the shared copy.
    """
    from psana.gpu.gpu_producer import ProducerContext
    from psana.gpu.gpu_task_batch import BatchInputContext

    # Normalised, so a reflow that moves a line break cannot fail this.
    public = ' '.join((ProducerContext.calibconst.__doc__ or '').split())
    assert public, 'the call users make has no docstring'
    for promise in ('run setup', 'does not replace', 'BeginStep',
                    'read-only', 'not enforced immutability', 'peer'):
        assert promise in public, f'the contract does not state {promise!r}'
    # The delegate points at the public one rather than restating it, so the
    # two cannot drift apart.
    delegate = ' '.join((BatchInputContext.calibconst.__doc__ or '').split())
    assert 'ProducerContext.calibconst' in delegate


def test_refresh_is_documented_as_once_per_run_not_as_change_detection():
    """RequestedConstants' docstring said a host snapshot 'detects in-place
    source changes at transition boundaries' -- the opposite of the contract,
    since refresh() has one production call site and it is run setup.

    Pinned because the misleading line was what made the behaviour look like
    a regression in review rather than the intended design.
    """
    doc = ' '.join((RequestedConstants.__doc__ or '').split())
    assert 'once per run' in doc
    assert 'not picked up' in doc
    assert 'detects in-place source changes' not in doc


def test_a_second_refresh_with_unchanged_values_uploads_nothing(cpu_uploads):
    """Why the _host copy exists, now that it is not change detection.

    It makes a repeat call a no-op instead of reallocating and re-uploading.
    That matters for shared constants, where replacing the allocation would
    mean swapping memory every peer on the device is reading.
    """
    source = {'jf': {'gain': np.arange(4, dtype=np.float32)}}
    constants = RequestedConstants([('jf', 'gain')], _GpuBudget(1 << 20))

    assert constants.refresh(source) is True
    uploads = [entry for entry in cpu_uploads if entry[0] == 'allocate']
    assert uploads, 'the first refresh uploaded nothing'

    cpu_uploads.clear()
    assert constants.refresh(source) is False, \
        'an unchanged second refresh must not report a change'
    assert not [e for e in cpu_uploads if e[0] == 'allocate'], \
        'an unchanged refresh reallocated; for shared constants that would ' \
        'replace memory every peer on the device is reading'


def test_public_submission_queues_delivery_after_releasing_input_reservation():
    from psana.gpu.gpu_events import GpuEventManager
    manager = GpuEventManager.__new__(GpuEventManager)
    record, calls = object(), []
    manager._submit_per_dgram_gpu = lambda *a: calls.append('submit') or record
    from psana.gpu.gpu_events import _GpuSubmission
    submission = _GpuSubmission(None, NS(slot_id=0), 0, None, ready=True)
    manager._gpu_submissions = {0: submission}
    manager._release_submission = lambda s: calls.append('release-hold')
    manager._output_d2h = NS(enqueue=lambda r:calls.append(('delivery',r)))
    assert manager._submit_gpu(None,submission,[]) is record
    assert calls == ['submit','release-hold',('delivery',record)]
