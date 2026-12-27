#!/usr/bin/env python3
"""Unit tests for MHRF RDMA qualification and pair rendezvous."""
from __future__ import annotations

import importlib.util
import json
import tempfile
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


class RDMATests(unittest.TestCase):
    def test_rdma_link_parser_mana_and_mlx5(self):
        links = probe.parse_rdma_link(
            "link manae_0/1 state ACTIVE physical_state LINK_UP\n"
            "link mana_0/1 state ACTIVE physical_state LINK_UP netdev eth0\n"
            "link mlx5_0/1 state DOWN physical_state DISABLED netdev enp2s0\n"
        )
        self.assertEqual(len(links), 3)
        self.assertEqual(links[1]["device"], "mana_0")
        self.assertEqual(links[1]["netdev"], "eth0")
        self.assertEqual(links[2]["state"], "DOWN")

    def test_ibv_devices_parser(self):
        text = (
            "    device                 node GUID\n"
            "    ------                 ---------\n"
            "    mana_0                 0011223344556677\n"
            "    mlx5_0                 8899aabbccddeeff\n"
        )
        self.assertEqual(probe.parse_ibv_devices(text), ["mana_0", "mlx5_0"])

    def test_roce_v2_gid_preferred(self):
        entries = [
            {"index": 0, "type": "RoCE v1", "netdev": "eth0"},
            {"index": 4, "type": "RoCE v2", "netdev": "eth0"},
            {"index": 5, "type": "RoCE v2", "netdev": None},
        ]
        self.assertEqual(probe.choose_gid(entries)["index"], 4)

    def test_ibv_devinfo_gid_parser(self):
        sample = """hca_id: mlx5_0
        port: 1
                link_layer: Ethernet
                GID[  0]: fe80::1234:5678:abcd:1
                GID[  1]: ::ffff:10.1.2.3
"""
        gids = probe.parse_ibv_devinfo_gids(sample, "mlx5_0", "eth0")
        self.assertEqual([g["index"] for g in gids], [0, 1])
        self.assertEqual(gids[0]["type"], "link-local (RoCE version unknown)")
        self.assertIn("RoCE v2", gids[1]["type"])
        self.assertNotIn("10.1.2.3", str(gids))

    def test_libibverbs_gid_tool_parser_preserves_only_metadata(self):
        payload = json.dumps({"devices": [{
            "name": "mana_0",
            "gids": [{"port": 1, "index": 2, "type": "RoCE v2",
                      "netdev": "eth0", "ifindex": 4}]
        }]})
        parsed = probe.parse_gid_tool_output(payload)
        self.assertEqual(parsed["mana_0"][0]["index"], 2)
        self.assertEqual(parsed["mana_0"][0]["type"], "RoCE v2")
        self.assertNotIn("gid", str(parsed).lower())

    def test_ibv_devinfo_extended_gid_table(self):
        sample = """Device GID GID Type Net Type MAC Address Net Address
mlx5_0 fe80::1234:5678:abcd:1 RoCE v2 IPv6 00:11:22:33:44:55 -
mlx5_0 ::ffff:10.1.2.3 RoCE v2 IPv4 00:11:22:33:44:55 10.1.2.3
"""
        gids = probe.parse_ibv_devinfo_gids(sample, "mlx5_0", "enp1s0")
        self.assertEqual([g["index"] for g in gids], [0, 1])
        self.assertEqual(gids[0]["type"], "RoCE v2")
        self.assertEqual(gids[1]["type"], "RoCE v2")
        self.assertNotIn("10.1.2.3", str(gids))

    def test_linux_sysfs_port_state_normalization(self):
        device = {
            "name": "mana_0",
            "listed_by_ibv_devices": True,
            "ibv_devinfo_available": True,
            "ports": [{"state": "4: ACTIVE", "physical_state": "5: LinkUp"}],
            "gid_entries": [{"index": 0, "type": "RoCE v2", "netdev": "eth0"}],
            "rdma_link": [],
        }
        result = probe.classify([device], {
            "libmana_provider": False, "libmlx5_provider": False,
            "librdmacm": True,
        }, {"available": True})
        self.assertEqual(result["state"], "LOCAL_RDMA_READY")

    def test_provider_library_detection(self):
        result = probe._provider_libraries(
            "libibverbs.so.1 libmana-rdmav34.so libmlx5-rdmav50.so librdmacm.so.1"
        )
        self.assertTrue(result["libibverbs"])
        self.assertTrue(result["libmana_provider"])
        self.assertTrue(result["libmlx5_provider"])
        self.assertTrue(result["librdmacm"])

    def test_provider_not_assumed_from_kernel_link_only(self):
        device = {
            "name": "mana_0",
            "listed_by_ibv_devices": False,
            "ibv_devinfo_available": False,
            "ports": [{"state": "ACTIVE", "physical_state": "LINK_UP"}],
            "gid_entries": [{"index": 0, "type": "RoCE v2", "netdev": "eth0"}],
            "rdma_link": [{"state": "ACTIVE", "physical": "LINK_UP"}],
        }
        result = probe.classify([device], {
            "libmana_provider": False, "libmlx5_provider": False,
            "librdmacm": False,
        }, {"available": True})
        self.assertEqual(result["state"], "KERNEL_DEVICE_USERSPACE_UNAVAILABLE")

    def test_broker_rejects_public_endpoint(self):
        broker = broker_module.RDMABroker("a" * 64)
        ok, reason = broker.register("server", "aarch64_0", {
            "worker_id": "server-arm",
            "device": "mana_0",
            "provider_ready": True,
            "private_ip": "8.8.8.8",
            "port": 18515,
            "gid_index": 0,
        })
        self.assertFalse(ok)
        self.assertEqual(reason, "server_must_register_rfc1918_ipv4")

    def test_broker_status_does_not_expose_private_ip(self):
        broker = broker_module.RDMABroker("b" * 64)
        ok, _ = broker.register("server", "aarch64_0", {
            "worker_id": "server-arm", "device": "mana_0",
            "provider_ready": True, "private_ip": "10.1.0.20",
            "port": 18515, "gid_index": 3, "gid_type": "RoCE v2",
        })
        self.assertTrue(ok)
        status = broker.status()
        self.assertNotIn("10.1.0.20", str(status))
        peer = broker.get_peer("aarch64_0")
        self.assertEqual(peer["private_ip"], "10.1.0.20")

    def test_broker_result_and_report(self):
        broker = broker_module.RDMABroker("c" * 64)
        ok = broker.add_result("x86_64_0", {
            "status": "RDMA_WRITE_PASS", "worker_id": "client-x64",
            "device": "mlx5_0", "bandwidth_gbps": 42.5,
        })
        self.assertTrue(ok)
        report = broker.report()
        self.assertIn("RDMA_WRITE_PASS", report)
        self.assertIn("42.5", report)
        self.assertNotIn("10.1.", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
