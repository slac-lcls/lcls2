"""Validate batch normalization and exclusion of interleaved host result waits."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from prometheus_client import CollectorRegistry

from psana.monitoring import HostResultMetrics


class StageTests(unittest.TestCase):
    def setUp(self):
        self.registry = CollectorRegistry()
        self.metrics = HostResultMetrics("04", registry=self.registry)

    def value(self, suffix, stage, example="04"):
        return self.registry.get_sample_value("psana_user_gpu_stage_" + suffix,
                                              {"example": example, "stage": stage})

    def test_full_and_partial_batches_count_events_not_callbacks(self):
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[0, 2, 10, 11]):
            with self.metrics.work_submission(events=4):
                pass
            with self.metrics.work_submission(events=1):
                pass
        self.assertEqual(self.value("events_total", "work_submission"), 5)
        self.assertEqual(self.value("seconds_total", "work_submission"), 3)
        # The task can submit before any result is yielded to the event loop.
        self.assertIsNone(self.registry.get_sample_value("psana_user_events_total", {"example": "04"}))

    def test_interleaved_result_wait_is_excluded(self):
        array = Mock()
        # Work scope lasts 12 s; two gets consume 3 + 2 s. Submission is 7 s.
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[0, 1, 4, 6, 8, 12]):
            with self.metrics.work_submission():
                self.metrics.get(array)
                self.metrics.get(array)
        self.metrics.event_done()
        self.assertEqual(self.value("seconds_total", "work_submission"), 7)
        self.assertEqual(self.value("events_total", "work_submission"), 1)
        self.assertEqual(self.registry.get_sample_value(
            "psana_user_host_result_access_seconds_total", {"example": "04"}), 5)

    def test_independent_stages_and_shared_registry(self):
        other = HostResultMetrics("04c", registry=self.registry)
        same = HostResultMetrics("04", registry=self.registry)
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[0, 1, 2, 5, 6, 7]):
            with self.metrics.input_access(events=4):
                pass
            with other.work_submission():
                pass
            with same.input_access():
                pass
        self.assertEqual(self.value("events_total", "input_access"), 5)
        self.assertEqual(self.value("seconds_total", "input_access"), 2)
        self.assertEqual(self.value("seconds_total", "work_submission", "04c"), 3)
        self.assertEqual(len(list(self.registry.collect())), 2)

    def test_failed_scope_and_invalid_counts_are_not_recorded(self):
        with self.assertRaisesRegex(RuntimeError, "failure"):
            with self.metrics.work_submission(events=4):
                raise RuntimeError("failure")
        self.assertEqual(self.value("events_total", "work_submission"), 0)
        self.assertEqual(self.value("seconds_total", "work_submission"), 0)
        for count in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                with self.metrics.input_access(events=count):
                    pass

    def test_event_commit_inside_scope_keeps_result_time_excluded(self):
        with patch("psana.monitoring.host_result_metrics.perf_counter", side_effect=[0, 1, 4, 10]):
            with self.metrics.work_submission():
                self.metrics.get(Mock())
                self.metrics.event_done()
        self.assertEqual(self.value("seconds_total", "work_submission"), 7)

    def test_overlap_rejected_and_failed_scope_can_be_reused(self):
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            with self.metrics.input_access():
                with self.metrics.work_submission():
                    pass
        self.assertEqual(self.value("events_total", "input_access"), 0)
        with self.metrics.input_access():
            pass
        self.assertEqual(self.value("events_total", "input_access"), 1)
        for count in (True, False):
            with self.assertRaises(ValueError):
                with self.metrics.input_access(events=count):
                    pass


if __name__ == "__main__":
    unittest.main()
