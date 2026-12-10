import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from prometheus_client import CollectorRegistry

from psana.monitoring import node_resource_metrics as n


class ResourceTests(unittest.TestCase):
    def test_memory_kib_and_gpu_mib_units(self):
        with patch.object(Path, "read_text", return_value="MemTotal: 1000 kB\nMemAvailable: 800 kB\n"):
            self.assertEqual(n._memory(), [("memory_total_bytes", [], 1024000),
                                          ("memory_available_bytes", [], 819200)])
        with patch.object(n, "_command", return_value="GPU-first, 5, 35, 40\nGPU-second, 6, 34, 40\n"):
            values = n._gpu()
        self.assertEqual(len(values), 6)
        self.assertEqual(values[0], ("gpu_memory_used_bytes", ["GPU-first"], 5 * 1024 ** 2))
        self.assertEqual(values[-1], ("gpu_memory_total_bytes", ["GPU-second"], 40 * 1024 ** 2))

    def test_physical_counters_exclude_virtual_and_down_interfaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, physical, state in (("eth0", True, "up"), ("eth1", True, "down"), ("bond0", False, "up")):
                p = root / name
                p.mkdir()
                if physical:
                    (p / "device").mkdir()
                (p / "operstate").write_text(state)
            with patch.object(n, "Path", return_value=root), patch.object(n, "_command", return_value=(
                    "NIC statistics:\n rx_bytes_phy: 1000\n tx_bytes_phy: 2000\n rx_bytes: 1\n")) as run:
                self.assertEqual(n._network(), [("network_receive_bytes", ["eth0"], 1000),
                                               ("network_transmit_bytes", ["eth0"], 2000)])
                run.assert_called_once_with(["ethtool", "-S", "eth0"])

    def test_registration_does_not_probe_and_source_failure_drops_old_values(self):
        registry = CollectorRegistry(auto_describe=True)
        collector = n._NodeCollector()
        with patch.object(n, "_memory", return_value=[("memory_total_bytes", [], 100)]), \
                patch.object(n, "_gpu", return_value=[("gpu_memory_used_bytes", ["GPU-a"], 12)]) as gpu, \
                patch.object(n, "_network", side_effect=RuntimeError("unsupported")), \
                patch.object(n._logger, "warning") as warn:
            registry.register(collector)
            gpu.assert_not_called()
            first = [s for m in registry.collect() for s in m.samples]
            self.assertTrue(any(s.name == "psana_node_gpu_memory_used_bytes" for s in first))
            gpu.side_effect = FileNotFoundError("nvidia-smi")
            second = [s for m in registry.collect() for s in m.samples]
            self.assertFalse(any("gpu_memory" in s.name for s in second))
            self.assertEqual({s.labels["source"] for s in second
                              if s.name == "psana_node_resource_sample_timestamp_seconds"}, {"memory"})
            list(registry.collect())
            self.assertEqual(warn.call_count, 2)  # Once per unavailable source.

    def test_serial_context_cleanup_and_body_exception_propagation(self):
        registry = CollectorRegistry()
        # The MPI one-process path must not create a shared communicator.
        world = Mock()
        world.Get_size.return_value = 1
        module = Mock(MPI=Mock(COMM_WORLD=world))
        with patch.dict(sys.modules, {"mpi4py": module}):
            with self.assertRaisesRegex(RuntimeError, "body"):
                with n.NodeResourceMetrics(registry=registry) as monitor:
                    self.assertTrue(monitor.is_leader)
                    raise RuntimeError("body")
        world.Split_type.assert_not_called()
        self.assertEqual(list(registry.collect()), [])

    def test_nonleader_never_probes_and_participates_in_cleanup(self):
        registry = CollectorRegistry()
        local = Mock()
        local.Get_rank.return_value = 1
        local.bcast.return_value = None
        world = Mock()
        world.Get_size.return_value = 4
        world.Split_type.return_value = local
        module = Mock(MPI=Mock(COMM_WORLD=world))
        with patch.dict(sys.modules, {"mpi4py": module}), patch.object(n, "_NodeCollector") as collector:
            with n.NodeResourceMetrics(registry=registry) as monitor:
                self.assertFalse(monitor.is_leader)
            collector.assert_not_called()
        local.Barrier.assert_called_once()
        local.Free.assert_called_once()

    def test_warning_error_policy_does_not_stop_collection(self):
        import warnings
        with warnings.catch_warnings(), patch.object(n, "_gpu", side_effect=FileNotFoundError()), \
                patch.object(n, "_network", side_effect=RuntimeError("unsupported")):
            warnings.simplefilter("error")
            samples = [s for m in n._NodeCollector().collect() for s in m.samples]
        self.assertTrue(any(s.name == "psana_node_memory_total_bytes" for s in samples))

    def test_non_mpi_mode_and_sequential_reuse(self):
        import psana.psexp.tools as tools
        registry = CollectorRegistry()
        monitor = n.NodeResourceMetrics(registry=registry)
        with patch.object(tools, "mode", "none"), patch.dict(sys.modules, {"mpi4py": None}):
            for _ in range(2):
                with monitor:
                    self.assertTrue(monitor.is_leader)
                    with self.assertRaisesRegex(RuntimeError, "nest"):
                        with monitor:
                            pass
                self.assertEqual(list(registry.collect()), [])

    def test_registration_failure_is_broadcast_and_frees_comm(self):
        import psana.psexp.tools as tools
        for rank in (0, 1):
            registry = Mock()
            registry.register.side_effect = ValueError("duplicate")
            local = Mock()
            local.Get_rank.return_value = rank
            local.bcast.return_value = "NodeResourceMetrics registration failed: duplicate"
            world = Mock()
            world.Get_size.return_value = 4
            world.Split_type.return_value = local
            module = Mock(MPI=Mock(COMM_WORLD=world))
            with patch.object(tools, "mode", "mpi"), patch.dict(sys.modules, {"mpi4py": module}):
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    with n.NodeResourceMetrics(registry=registry):
                        self.fail("body must not run")
            local.Free.assert_called_once()
            local.Barrier.assert_not_called()
            registry.unregister.assert_not_called()

    def test_body_exception_skips_barrier_and_removes_collector(self):
        import psana.psexp.tools as tools
        local = Mock()
        local.Get_rank.return_value = 0
        local.bcast.return_value = None
        world = Mock()
        world.Get_size.return_value = 4
        world.Split_type.return_value = local
        registry = CollectorRegistry()
        with patch.object(tools, "mode", "mpi"), \
                patch.dict(sys.modules, {"mpi4py": Mock(MPI=Mock(COMM_WORLD=world))}):
            with self.assertRaisesRegex(RuntimeError, "body"):
                with n.NodeResourceMetrics(registry=registry):
                    raise RuntimeError("body")
        local.Barrier.assert_not_called()
        local.Free.assert_called_once()
        self.assertEqual(list(registry.collect()), [])

    def test_bad_nic_does_not_hide_healthy_nic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("eth0", "eth1"):
                path = root / name
                (path / "device").mkdir(parents=True)
                (path / "operstate").write_text("up")
            with patch.object(n, "Path", return_value=root), patch.object(n, "_command", side_effect=[
                    OSError("permission"), "rx_bytes_phy: 10\ntx_bytes_phy: 20\n"]):
                self.assertEqual(n._network(), [("network_receive_bytes", ["eth1"], 10),
                                               ("network_transmit_bytes", ["eth1"], 20)])


if __name__ == "__main__":
    unittest.main()
