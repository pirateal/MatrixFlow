#!/usr/bin/env python3
"""Unit tests for MHRF RDMA qualification and dynamic rendezvous."""
from __future__ import annotations

import importlib.util
import json
import socket
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load("mhrf_rdma_probe", "rdma_probe.py")
broker_module = load("mhrf_rdma_broker", "rdma_broker.py")
worker_module = load("mhrf_rdma_worker", "rdma_pair_worker.py")


class RDMATests(unittest.TestCase):
    def test_independent_tcp_probe_echo(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
            probe_socket.bind(("127.0.0.1", 0))
            port = probe_socket.getsockname()[1]
        worker_module.start_tcp_probe_listener("127.0.0.1", port)
        status, error = worker_module.test_tcp_private_path("127.0.0.1", port)
        self.assertEqual(status, "pass", error)

    def test_choose_gid_prefers_ipv4_mapped_roce_v2(self):
        entries = [
            {"index": 0, "type": "RoCE v2", "address_family": "ipv6",
             "private_ipv4_assigned": True, "netdev": "eth0"},
            {"index": 1, "type": "RoCE v2", "address_family": "ipv4_mapped",
             "private_ipv4_assigned": True, "netdev": "eth0"},
        ]
        self.assertEqual(probe.choose_gid(entries)["index"], 1)

    def test_choose_gid_keeps_roce_v2_priority(self):
        entries = [
            {"index": 0, "type": "RoCE v1", "address_family": "ipv4_mapped",
             "private_ipv4_assigned": True, "netdev": "eth0"},
            {"index": 3, "type": "RoCE v2", "address_family": "ipv6",
             "private_ipv4_assigned": True, "netdev": "eth0"},
        ]
        self.assertEqual(probe.choose_gid(entries)["index"], 3)

    def test_dynamic_broker_cross_arch_matching(self):
        broker = broker_module.RDMABroker("a" * 64)
        ok, _ = broker.register("server", "roce_fabric", {
            "worker_id": "server-arm-mana",
            "architecture": "aarch64",
            "device_family": "mana",
            "device": "mana_0",
            "provider_ready": True,
            "gid_type": "RoCE v2",
            "private_ip": "10.1.0.20",
            "port": 18515,
            "gid_index": 0,
        })
        self.assertTrue(ok)
        ok, _ = broker.register("client", "roce_fabric", {
            "worker_id": "client-x64-mana",
            "architecture": "x86_64",
            "device_family": "mana",
            "device": "mana_0",
            "provider_ready": True,
            "gid_type": "RoCE v2",
        })
        self.assertTrue(ok)
        peer = broker.get_peer("roce_fabric", "client-x64-mana")
        self.assertEqual(peer["worker_id"], "server-arm-mana")
        self.assertEqual(peer["private_ip"], "10.1.0.20")
        self.assertIsNone(broker.get_peer("roce_fabric", "client-x64-mana"))

    def test_dynamic_broker_status_and_report_hide_private_endpoint(self):
        broker = broker_module.RDMABroker("b" * 64)
        ok, _ = broker.register("server", "roce_fabric", {
            "worker_id": "server-arm-mana", "architecture": "aarch64",
            "device_family": "mana", "device": "mana_0", "provider_ready": True,
            "gid_type": "RoCE v2", "private_ip": "10.1.0.20",
            "port": 18515, "gid_index": 0,
        })
        self.assertTrue(ok)
        ok = broker.add_result("roce_fabric", {
            "status": "RDMA_WRITE_PASS", "role": "client",
            "worker_id": "client-x64-mana", "server_worker_id": "server-arm-mana",
            "device": "mana_0", "bandwidth_gbps": 37.5,
        })
        self.assertTrue(ok)
        status = broker.status()
        self.assertNotIn("10.1.0.20", str(status))
        report = broker.report()
        self.assertIn("server-arm-mana", report)
        self.assertIn("37.5", report)
        self.assertNotIn("10.1.0.20", report)

    def test_dynamic_broker_rejects_public_endpoint(self):
        broker = broker_module.RDMABroker("c" * 64)
        ok, reason = broker.register("server", "roce_fabric", {
            "worker_id": "server-bad",
            "device": "mana_0",
            "provider_ready": True,
            "private_ip": "8.8.8.8",
            "port": 18515,
            "gid_index": 0,
        })
        self.assertFalse(ok)
        self.assertEqual(reason, "server_must_register_rfc1918_ipv4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
