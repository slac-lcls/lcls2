"""Check measurement boundaries, completed-event accounting and registry reuse."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from prometheus_client import CollectorRegistry

from psana.monitoring import HostResultMetrics


class GetMetricsTests(unittest.TestCase):
    def setUp(self):
        self.registry = CollectorRegistry()
        self.metrics = HostResultMetrics("04b", registry=self.registry)

    def value(self, name, example="04b"):
        return self.registry.get_sample_value(name, {"example": example})

    def test_completed_event_and_timer_boundaries(self):
        self.assertEqual(list(self.registry.collect()), [])
        result = object()
        array = Mock()
        array.get.return_value = result
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[10, 10.25, 20, 20.5]):
            self.assertIs(self.metrics.get(array), result)
            self.metrics.get(array)
        self.assertEqual(array.get.call_args_list, [unittest.mock.call(), unittest.mock.call()])
        self.assertEqual(self.value("psana_user_events_total"), 0)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 0)
        self.metrics.event_done()
        self.assertEqual(self.value("psana_user_events_total"), 1)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 2)
        self.assertEqual(self.value("psana_user_host_result_access_seconds_total"), 0.75)
        self.metrics.event_done()  # An event with no get must not repeat prior totals.
        self.assertEqual(self.value("psana_user_events_total"), 2)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 2)

    def test_failed_event_is_not_committed(self):
        good, bad = Mock(), Mock()
        bad.get.side_effect = RuntimeError("GPU failure")
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[10, 10.25, 20]):
            self.metrics.get(good)
            with self.assertRaisesRegex(RuntimeError, "GPU failure"):
                self.metrics.get(bad)
        self.assertEqual(self.value("psana_user_events_total"), 0)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 0)
        self.assertEqual(self.value("psana_user_host_result_access_seconds_total"), 0)

    def test_multiple_instances_and_example_labels(self):
        self.metrics.event_done()
        HostResultMetrics("04b", registry=self.registry).event_done()
        HostResultMetrics("04c", registry=self.registry).event_done()
        self.assertEqual(len(list(self.registry.collect())), 3)
        self.assertEqual(self.value("psana_user_events_total"), 2)
        self.assertEqual(self.value("psana_user_events_total", "04c"), 1)

    def test_on_cpu_times_property_and_counts_cached_accesses(self):
        access = Mock(return_value=object())

        class Result:
            @property
            def on_cpu(self):
                return access()

        metrics = HostResultMetrics("04", registry=self.registry)
        result = Result()
        self.assertEqual(access.call_count, 0)
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[10, 10.25, 20, 20.5]):
            first = metrics.on_cpu(result)
            self.assertIs(metrics.on_cpu(result), first)
        metrics.event_done()
        self.assertEqual(access.call_count, 2)
        self.assertEqual(self.value("psana_user_events_total", "04"), 1)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total", "04"), 2)
        self.assertEqual(self.value("psana_user_host_result_access_seconds_total", "04"), 0.75)
        self.assertIsNone(self.value("psana_user_gpu_get_calls_total", "04"))

    def test_failed_on_cpu_is_not_committed(self):
        class Result:
            @property
            def on_cpu(self):
                raise RuntimeError("host result unavailable")

        with self.assertRaisesRegex(RuntimeError, "host result unavailable"):
            self.metrics.on_cpu(Result())
        self.assertEqual(self.value("psana_user_events_total"), 0)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 0)

    def test_skip_failed_event_does_not_charge_next_event(self):
        self.metrics.get(Mock())
        self.metrics.discard_event()
        self.metrics.event_done()
        self.assertEqual(self.value("psana_user_events_total"), 1)
        self.assertEqual(self.value("psana_user_host_result_access_calls_total"), 0)
        self.assertEqual(self.value("psana_user_host_result_access_seconds_total"), 0)

    def test_concurrent_instances_share_registration(self):
        from concurrent.futures import ThreadPoolExecutor
        def complete(i):
            HostResultMetrics("analysis", registry=self.registry).event_done()
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(complete, range(100)))
        self.assertEqual(self.value("psana_user_events_total", "analysis"), 100)


if __name__ == "__main__":
    unittest.main()
