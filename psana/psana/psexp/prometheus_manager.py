import getpass
import logging
import os
import socket
import time
import threading

from prometheus_client import (CollectorRegistry, Counter, Gauge, Summary,
                               delete_from_gateway, push_to_gateway, start_http_server)
from prometheus_client.exposition import tls_auth_handler

from psana.psexp.tools import mode

if mode == "mpi":
    from mpi4py import MPI
    size = MPI.COMM_WORLD.Get_size()
else:
    size = 1

PUSH_INTERVAL_SECS = int(os.environ.get("PS_PROM_PUSH_INTERVAL", max(5, size // 20)))
PUSH_TIMEOUT_SECS = 30
DELETE_GROUP_ON_STOP = os.environ.get("PS_PROM_KEEP_GROUPS", "0") != "1"

logger = logging.getLogger(__name__)

if socket.gethostname().startswith("sdf"):
    PUSH_GATEWAY = "https://172.24.5.157:9091"
else:
    PUSH_GATEWAY = "psdm03:9091"

PROM_PORT_BASE = 9200  # Used by the http exposer; Value should match DAQ's

HTTP_EXPOSER_STARTED = False


_singleton = None
_singleton_lock = threading.Lock()
_pusher_event = None
_pusher_thread = None

def get_prom_manager(job=None):
    """Return the process-wide PrometheusManager instance."""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = PrometheusManager(job=job)
        elif job and _singleton.job != job:
            # Optional: update job on first mismatch, or warn
            _singleton.job = job
        return _singleton

def ensure_pusher(rank=0):
    """Start exactly one push loop in this process. Safe to call many times."""
    global _pusher_event, _pusher_thread
    pm = get_prom_manager()
    pm.set_rank(rank)
    if _pusher_thread is None or not _pusher_thread.is_alive():
        _pusher_event = threading.Event()
        _pusher_thread = threading.Thread(
            name=f"PrometheusThread{rank}",
            target=pm.push_metrics,  # uses the event to stop
            args=(_pusher_event,),
            daemon=True,
        )
        _pusher_thread.start()
    return pm

def stop_pusher():
    global _pusher_event, _pusher_thread
    if _pusher_event:
        _pusher_event.set()
    if _pusher_thread:
        try:
            _pusher_thread.join(timeout=2)
        except Exception:
            pass
        if _singleton is not None:
            _singleton.push_once()
            if DELETE_GROUP_ON_STOP:
                _singleton.delete_own_group()
    _pusher_event = None
    _pusher_thread = None


def createExposer(prometheusCfgDir):
    if prometheusCfgDir == "":
        print(
            "Unable to update Prometheus configuration: directory not provided"
        )
        return

    # Start only one server per session to avoid multiple scrapings per time point
    global HTTP_EXPOSER_STARTED
    if HTTP_EXPOSER_STARTED:
        return

    hostname = socket.gethostname()
    port = PROM_PORT_BASE
    while port < PROM_PORT_BASE + 100:
        try:
            start_http_server(port)
            fileName = (
                f"{prometheusCfgDir}/drpmon_{hostname}_{port - PROM_PORT_BASE}.yaml"
            )
            if not os.path.exists(fileName):
                try:
                    with open(fileName, "wt") as f:
                        f.write(f"- targets:\n    - {hostname}:{port}\n")
                except Exception as ex:
                    print(f"Error creating file {fileName}: {ex}")
                    return False
            else:
                pass  # File exists; no need to rewrite it
            print(f"Providing run-time monitoring data on port {port}")
            HTTP_EXPOSER_STARTED = True
            return True
        except OSError:
            pass  # Port in use
        port += 1
    print("No available port found for providing run-time monitoring")
    return False


def my_auth_handler(url, method, timeout, headers, data):
    # TODO Certificate and key files are hard-coded
    certfile = "/sdf/group/lcls/ds/ana/data/prom/promgwclient.pem"
    keyfile = "/sdf/group/lcls/ds/ana/data/prom/promgwclient.key"
    return tls_auth_handler(
        url,
        method,
        timeout,
        headers,
        data,
        certfile,
        keyfile,
        insecure_skip_verify=True,
    )


class PrometheusManager(object):
    registry = CollectorRegistry()
    # Store available psana metrics by metric_type, description, and labelnames
    metrics = {
        "psana_smd0_read": ("Gauge", "Disk reading rate (MB/s) for smd0", ()),
        "psana_smd0_rate": ("Gauge", "Processing rate by smd0 (kHz)", ()),
        "psana_smd0_wait": ("Gauge", "time Smd0 spent (s) waiting for Eb cores", ()),
        "psana_eb_rate": ("Gauge", "Processing rate by eb (kHz)", ()),
        "psana_eb_wait_smd0": ("Gauge", "time Eb spent (s) waiting for Smd0", ()),
        "psana_eb_wait_bd": ("Gauge", "time Eb spent (s) waiting for Bd cores", ()),
        "psana_bd_rate": ("Gauge", "Processing rate by bd (kHz)", ()),
        "psana_bd_read": ("Gauge", "Disk reading rate (MB/s) for bd", ()),
        "psana_bd_ana_rate": ("Gauge", "User-analysis rate on bd (Hz)", ()),
        "psana_bd_wait": ("Gauge", "time spent (s) waiting for its Eb", ()),
        "psana_srv_wait": ("Gauge", "time Srv spent (s) waiting for Bd cores", ()),
        "psana_srv_rate": ("Gauge", "Processing rate by srv (kHz)", ()),
    }
    def __init__(self, job=None):
        self.username = getpass.getuser()
        self.rank = 0
        if job is None:
            default_job_id = os.environ.get("SLURM_JOB_ID", f"{self.username}")
            self.job = default_job_id
        else:
            self.job = job

    def set_rank(self, rank):
        self.rank = rank

    def register(self, metric_name):
        self.registry.register(metric_name)

    def _gateway_kwargs(self, rank=None):
        kw = dict(job=self.job, grouping_key={"rank": self.rank if rank is None else rank},
                  timeout=PUSH_TIMEOUT_SECS)
        if socket.gethostname().startswith("sdf"):
            kw["handler"] = my_auth_handler
        return kw

    def push_once(self):
        # TODO: Certificate is read at every push, find a better way.
        try:
            push_to_gateway(PUSH_GATEWAY, registry=self.registry, **self._gateway_kwargs())
            self._push_failed = False
            return True
        except Exception as ex:
            if not getattr(self, "_push_failed", False):
                logger.warning(f"rank {self.rank}: push to {PUSH_GATEWAY} failed, will retry: {ex!r}")
            self._push_failed = True
            return False

    def push_metrics(self, e):
        while not e.isSet():
            self.push_once()
            e.wait(PUSH_INTERVAL_SECS)

    def delete_own_group(self):
        try:
            delete_from_gateway(PUSH_GATEWAY, **self._gateway_kwargs())
        except Exception as ex:
            logger.debug(f"rank {self.rank}: delete of gateway group failed: {ex!r}")

    def delete_all_metrics_on_pushgateway(self, n_ranks=0):
        if not n_ranks:
            n_ranks = size
        for i_rank in range(n_ranks):
            try:
                delete_from_gateway(PUSH_GATEWAY, **self._gateway_kwargs(rank=i_rank))
            except Exception as ex:
                logger.warning(f"could not delete gateway group job={self.job} rank={i_rank}: {ex!r}")

    def create_exposer(self, prometheus_cfg_dir):
        return createExposer(prometheus_cfg_dir)

    def create_metric(self, metric_name):
        if metric_name in self.metrics:
            metric_type, desc, labelnames = self.metrics[metric_name]
            if metric_type == "Counter":
                self.registry.register(Counter(metric_name, desc, labelnames))
            elif metric_type == "Summary":
                self.registry.register(Summary(metric_name, desc, labelnames))
            elif metric_type == "Gauge":
                self.registry.register(Gauge(metric_name, desc, labelnames))
        else:
            print(
                f"Warning: {metric_name} is not found in the list of available prometheus metrics"
            )

    def get_metric(self, metric_name):
        # get metric object from its name
        # NOTE that _created has to be appended to locate the key
        if metric_name in self.registry._names_to_collectors:
            collector = self.registry._names_to_collectors[metric_name]
        else:
            self.create_metric(metric_name)
            collector = self.registry._names_to_collectors[metric_name]
        return collector
