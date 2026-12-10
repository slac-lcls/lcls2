"""Opt-in analysis instrumentation; uses psana's existing registry and pusher.

Time inside ndarray.get() or psana GPUResult.on_cpu includes any waiting and
copying at that call site. It excludes psana waits before event delivery and
is not CUDA execution time. No extra GPU synchronization is added.
Result counters cover completed events. Input/submission counters cover the
events in successful scopes, which can run ahead of result delivery. All use
psana's normal publishing cadence; no second pusher or end-of-run flush is added.
"""
from contextlib import contextmanager
from time import perf_counter
from threading import Lock
from numbers import Integral
from weakref import WeakKeyDictionary

from prometheus_client import Counter


_registration_lock = Lock()
_collectors = WeakKeyDictionary()
_stage_collectors = WeakKeyDictionary()


class HostResultMetrics:
    """One instance per event loop, used from one thread; commit completed events.

    Registration is lazy, so helper MPI ranks export no user metrics. The
    optional registry supports custom collection; the default uses psana's registry.
    The example label is a stable analysis name, not a per-event identifier.
    """

    def __init__(self, example, registry=None):
        self.example = example
        self._registry = registry
        self._metrics = None
        self._calls = 0
        self._seconds = 0.0
        self._stages = {}
        self._access_seconds = 0.0
        self._active_stage = False

    def _get_registry(self):
        if self._registry is None:
            from psana.psexp.prometheus_manager import get_prom_manager
            self._registry = get_prom_manager().registry
        return self._registry

    def _register(self):
        if self._metrics is not None:
            return
        registry = self._get_registry()
        with _registration_lock:
            if registry not in _collectors:
                _collectors[registry] = tuple(
                    Counter(name, description, ["example"], registry=registry)
                    for name, description in (
                        ("psana_user_events_total", "Completed instrumented user events"),
                        ("psana_user_host_result_access_calls_total",
                         "Explicit host result accesses in completed user events"),
                        ("psana_user_host_result_access_seconds_total",
                         "Host seconds inside explicit result access in completed user events"),
                    )
                )
            self._metrics = tuple(c.labels(example=self.example)
                                  for c in _collectors[registry])

    def input_access(self, events=1):
        """Host time obtaining user-visible GPU inputs, not full psana preparation."""
        return self._stage("input_access", events)

    def work_submission(self, events=1):
        """Host submission scope minus nested timed result access; no CUDA sync.

        Includes Python loops, allocation and CuPy calls, which can themselves
        block. Scopes must not overlap on the same instance. Batch callbacks
        pass their actual batch.size, including partial batches.
        """
        return self._stage("work_submission", events)

    @contextmanager
    def _stage(self, stage, events):
        if isinstance(events, bool) or not isinstance(events, Integral) or events <= 0:
            raise ValueError("events must be a positive integer")
        if self._active_stage:
            raise RuntimeError("timing scopes must not overlap on one instance")
        if stage not in self._stages:
            registry = self._get_registry()
            with _registration_lock:
                if registry not in _stage_collectors:
                    _stage_collectors[registry] = (
                        Counter("psana_user_gpu_stage_seconds_total",
                                "Host seconds in successful user GPU scopes, excluding timed result access",
                                ["example", "stage"], registry=registry),
                        Counter("psana_user_gpu_stage_events_total",
                                "Events covered by successful user GPU scopes",
                                ["example", "stage"], registry=registry),
                    )
                self._stages[stage] = tuple(c.labels(example=self.example, stage=stage)
                                           for c in _stage_collectors[registry])
        # Register before timing; update counters only after a successful scope.
        access_before = self._access_seconds
        self._active_stage = True
        try:
            start = perf_counter()
            yield
            elapsed = perf_counter() - start - (self._access_seconds - access_before)
        finally:
            self._active_stage = False
        seconds, count = self._stages[stage]
        seconds.inc(max(0.0, elapsed))
        count.inc(events)

    def get(self, array):
        """Time a CuPy array's default blocking get, excluding its producer."""
        return self._access(array.get)

    def on_cpu(self, result):
        """Time the on_cpu property itself, including cached or pending results."""
        return self._access(lambda: result.on_cpu)

    def _access(self, read):
        self._register()
        start = perf_counter()
        result = read()
        elapsed = perf_counter() - start
        self._calls += 1
        self._seconds += elapsed
        self._access_seconds += elapsed
        return result

    def event_done(self):
        """Commit this event's counts/timing after its results are complete."""
        self._register()
        events, calls, seconds = self._metrics
        calls.inc(self._calls)
        seconds.inc(self._seconds)
        events.inc()
        self._calls = 0
        self._seconds = 0.0

    def discard_event(self):
        """Discard pending result measurements when the caller skips an event."""
        self._calls = 0
        self._seconds = 0.0
