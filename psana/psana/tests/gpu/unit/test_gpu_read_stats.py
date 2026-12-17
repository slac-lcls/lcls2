"""CPU tests for the per-worker read-bandwidth report (PSANA_GPU_READ_STATS).

Both backends report the same line through
``psana.gpu.gpu_kvikio_read.format_io_stats`` so a Legate rank and an MPI BD
rank are directly comparable.  The MPI side is the fiddly one: the reader's
counters are reset per batch to serve ``get_bd_read_stats``, so run-lifetime
totals have to be banked before each reset.
"""
from psana.gpu.gpu_events import GpuEventManager
from psana.gpu.gpu_kvikio_read import format_io_stats, read_stats_enabled


def _stats(total_bytes, io_path='CPU-fallback'):
    """The shape KvikioGpuReader.io_stats() returns."""
    return dict(io_path=io_path, compat_mode=io_path != 'GDS', bulk_read=False,
                total_bytes=total_bytes, total_ns=total_bytes // 10,
                total_requests=1 if total_bytes else 0,
                requested_bytes=total_bytes, useful_bytes=total_bytes,
                issue_to_complete_ns=total_bytes // 5,
                bandwidth_gbs=10.0 if total_bytes else 0.0)


class _FakeReader:
    def __init__(self):
        self.cur = _stats(0)
        self.closed = False

    def io_stats(self):
        return self.cur

    def reset_io_stats(self):
        self.cur = _stats(0)

    def close(self):
        self.closed = True


def _manager():
    m = GpuEventManager.__new__(GpuEventManager)
    m.gpu_reader = _FakeReader()
    m._io_total = None
    return m


# --------------------------------------------------------------- formatting

def test_format_reports_io_path_and_exposed_bandwidth():
    line = format_io_stats(_stats(16_775_000_000), 'legate rank=0 device=0')
    assert line.startswith('[gpu-read-stats] legate rank=0 device=0')
    assert 'io_path=CPU-fallback' in line
    assert 'read=16.77GB' in line
    assert 'exposed_bw=10.00GB/s' in line


def test_format_surfaces_gds_when_it_is_actually_used():
    # the whole point of printing io_path: a result must say which path it measured
    assert 'io_path=GDS' in format_io_stats(_stats(1_000_000, io_path='GDS'), 'x')


def test_format_tolerates_a_stats_dict_without_the_optional_keys():
    line = format_io_stats(dict(io_path='GDS', total_bytes=0, total_ns=0,
                                bandwidth_gbs=0.0), 'x')
    assert 'requests=0' in line and 'issue_to_complete=0.00s' in line


def test_reporting_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv('PSANA_GPU_READ_STATS', raising=False)
    assert not read_stats_enabled()
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '0')
    assert not read_stats_enabled()
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '1')
    assert read_stats_enabled()


# ------------------------------------------------------- MPI run accumulator

def test_totals_span_the_run_not_the_last_batch():
    m = _manager()
    for _ in range(3):                      # 3 banked batches
        m.gpu_reader.cur = _stats(671_000_000)
        m._bank_io_stats()
        m.gpu_reader.reset_io_stats()
    assert m._io_total['total_bytes'] == 3 * 671_000_000
    assert m._io_total['total_requests'] == 3
    assert m._io_total['io_path'] == 'CPU-fallback'


def test_report_banks_the_final_unreset_batch(monkeypatch, capsys):
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '1')
    m = _manager()
    for _ in range(3):
        m.gpu_reader.cur = _stats(671_000_000)
        m._bank_io_stats()
        m.gpu_reader.reset_io_stats()
    m.gpu_reader.cur = _stats(671_000_000)  # 4th batch never reset: still counts
    m._report_io_stats()
    line = capsys.readouterr().err
    assert 'read=2.68GB' in line            # 4 x 671 MB, not 1 x and not 3 x
    assert 'requests=4' in line
    assert 'mpi-bd rank=' in line


def test_report_derives_bandwidth_from_the_summed_totals(monkeypatch, capsys):
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '1')
    m = _manager()
    m.gpu_reader.cur = _stats(2_000_000_000)
    m._report_io_stats()
    # total_ns is bytes//10, so bytes/ns = 10 GB/s regardless of batch count
    assert 'exposed_bw=10.00GB/s' in capsys.readouterr().err


def test_report_is_silent_when_disabled(monkeypatch, capsys):
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '0')
    m = _manager()
    m.gpu_reader.cur = _stats(671_000_000)
    m._report_io_stats()
    assert capsys.readouterr().err == ''


def test_banking_without_a_reader_is_a_noop(monkeypatch, capsys):
    monkeypatch.setenv('PSANA_GPU_READ_STATS', '1')
    m = GpuEventManager.__new__(GpuEventManager)
    m.gpu_reader, m._io_total = None, None
    m._bank_io_stats()
    m._report_io_stats()
    assert m._io_total is None and capsys.readouterr().err == ''


def test_get_bd_read_stats_still_sees_only_the_current_batch():
    """The per-batch accessor is unchanged; banking must not disturb it."""
    m = _manager()
    m.gpu_reader.cur = _stats(671_000_000)
    m._bank_io_stats()
    assert m.get_bd_read_stats() == (671_000_000, 67_100_000 / 1e9)
    m.gpu_reader.reset_io_stats()
    assert m.get_bd_read_stats() == (0, 0.0)
