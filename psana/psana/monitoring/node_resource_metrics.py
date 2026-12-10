"""Drop-in node telemetry using psana's existing background publisher.

All MPI ranks must enter BEFORE DataSource and leave the context collectively.
One rank per shared-memory node registers a collector. The publisher calls it
about every five seconds; there is no extra thread, pusher, or CUDA context.
Readings describe whole nodes/devices, not memory or traffic exclusive to psana.
"""
import csv
from pathlib import Path
import socket
import subprocess
import time
import logging

_logger = logging.getLogger(__name__)

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily


# Metric names omit Prometheus's automatic _total suffix for counter families.
_FIELDS = {
    "memory_total_bytes": ("Total node RAM", [], False),
    "memory_available_bytes": ("Estimated available node RAM including reclaimable memory", [], False),
    "gpu_memory_used_bytes": ("Whole GPU device memory used", ["gpu_uuid"], False),
    "gpu_memory_free_bytes": ("Whole GPU device memory free", ["gpu_uuid"], False),
    "gpu_memory_total_bytes": ("Whole GPU device memory capacity", ["gpu_uuid"], False),
    "network_receive_bytes": ("Physical NIC received bytes including Ethernet headers and FCS", ["interface"], True),
    "network_transmit_bytes": ("Physical NIC transmitted bytes", ["interface"], True),
    "resource_sample_timestamp_seconds": ("Time of the last successful resource read", ["source"], False),
}


def _command(args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, timeout=2).stdout


def _memory():
    values = {k: v.strip().split() for k, v in
              (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
    return [("memory_total_bytes", [], int(values["MemTotal"][0]) * 1024),
            ("memory_available_bytes", [], int(values["MemAvailable"][0]) * 1024)]


def _gpu():
    output = _command(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.free,memory.total",
                       "--format=csv,noheader,nounits"])
    readings = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        uuid, used, free, total = row
        for field, value in (("used", used), ("free", free), ("total", total)):
            readings.append((f"gpu_memory_{field}_bytes", [uuid], float(value) * 1024 ** 2))
    if not readings:
        raise RuntimeError("no readable GPU devices")
    return readings


def _network():
    readings = []
    for path in sorted(Path("/sys/class/net").iterdir()):
        try:
            # Exclude loopback, bonds and virtual interfaces; count physical ports once.
            if not (path / "device").exists() or (path / "operstate").read_text().strip() != "up":
                continue
            output = _command(["ethtool", "-S", path.name])
            counters = dict(line.strip().split(":", 1) for line in output.splitlines() if ":" in line)
            if "rx_bytes_phy" in counters and "tx_bytes_phy" in counters:
                readings.extend([
                    ("network_receive_bytes", [path.name], int(counters["rx_bytes_phy"])),
                    ("network_transmit_bytes", [path.name], int(counters["tx_bytes_phy"])),
                ])
        except (OSError, ValueError, subprocess.SubprocessError):
            # One unsupported or inaccessible NIC must not hide other ports.
            _logger.debug("Cannot read physical counters for %s", path.name, exc_info=True)
    if not readings:
        raise RuntimeError("no readable physical-port RX/TX counters")
    return readings


class _NodeCollector:
    def __init__(self):
        self.hostname = socket.gethostname()
        self._warned = set()

    def describe(self):
        # Registration must not run hardware probes in the analysis thread.
        for name, (description, labels, counter) in _FIELDS.items():
            kind = CounterMetricFamily if counter else GaugeMetricFamily
            yield kind("psana_node_" + name, description, labels=["hostname"] + labels)

    def collect(self):
        families = dict(zip(_FIELDS, self.describe()))
        for source, read in (("memory", _memory), ("gpu", _gpu), ("network", _network)):
            try:
                readings = read()
            except Exception as exc:
                # A missing command/device/permission must not kill psana's pusher.
                if source not in self._warned:
                    _logger.warning("NodeResourceMetrics: %s unavailable on %s: %s",
                                    source, self.hostname, exc)
                    self._warned.add(source)
                continue  # No stale values or made-up zeros for this source.
            for name, labels, value in readings:
                families[name].add_metric([self.hostname] + labels, value)
            families["resource_sample_timestamp_seconds"].add_metric([self.hostname, source], time.time())
        yield from families.values()


class NodeResourceMetrics:
    """Collective context around DataSource(..., monitor=True) and all its loops.

    Node leaders stay in the exit barrier until their local peers finish, so
    an early-finishing SMD0/EB continues publishing while BDs process events.
    Keep DataSource alive until context exit. This helper is for the existing
    push-gateway mode. The optional registry supports isolated validation.
    """
    def __init__(self, registry=None):
        self._registry = registry
        self._node_comm = None
        self._collector = None
        self.is_leader = True
        self._active = False

    def __enter__(self):
        if self._active:
            raise RuntimeError("NodeResourceMetrics contexts must not nest")
        from psana.psexp.tools import mode
        if mode == "mpi":
            from mpi4py import MPI
            if MPI.COMM_WORLD.Get_size() > 1:
                self._node_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
                self.is_leader = self._node_comm.Get_rank() == 0
        error = None
        if self.is_leader:
            try:
                if self._registry is None:
                    from psana.psexp.prometheus_manager import get_prom_manager
                    self._registry = get_prom_manager().registry
                collector = _NodeCollector()
                self._registry.register(collector)
                self._collector = collector
            except Exception as exc:
                error = f"NodeResourceMetrics registration failed: {exc}"
        # Fail before DataSource consistently on this node, including nonleaders.
        if self._node_comm is not None:
            error = self._node_comm.bcast(error, root=0)
        if error is not None:
            self._cleanup()
            raise RuntimeError(error)
        self._active = True
        return self

    def _cleanup(self):
        try:
            if self._collector is not None:
                self._registry.unregister(self._collector)
        finally:
            self._collector = None
            if self._node_comm is not None:
                self._node_comm.Free()
            self._node_comm = None
            self.is_leader = True
            self._active = False

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            # Allow an exception to reach psana's MPI abort handler immediately.
            # This context is collective, not recovery from failed MPI ranks.
            if exc_type is None and self._node_comm is not None:
                self._node_comm.Barrier()
        finally:
            self._cleanup()
        return False
