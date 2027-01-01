#!/usr/bin/env python3
import unittest

from virtual_port_map import VirtualPortRegistry

from routed_device import (MatrixFlowRoutedDevice, ReverseLinkMuxAdapter, RouteError, TransportSelector)


class FakeClock:
    def __init__(self): self.now = 100.0
    def __call__(self): return self.now
    def advance(self, seconds): self.now += seconds


class FakeAdapter:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, []
    def open_stream(self, worker, service, timeout):
        self.calls.append((worker, service, timeout))
        if self.fail: raise ConnectionError(self.name + " unavailable")
        return (self.name, worker, service)


class RoutedDeviceTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.device = MatrixFlowRoutedDevice(
            ["farm-a-x86", "farm-a-arm", "farm-b-x86", "farm-b-arm"],
            {19391: "echo", 6817: "slurmctld"},
            network="10.64.0.0/24", run_id="run-123",
            lease_seconds=30, clock=self.clock,
        )
        for worker in ("farm-a-x86", "farm-a-arm", "farm-b-x86", "farm-b-arm"):
            self.device.register_authenticated_worker(worker, worker, "run-123", "session-" + worker)
        self.adapters = {
            "direct": FakeAdapter("direct", fail=True),
            "mux": FakeAdapter("mux"),
            "https": FakeAdapter("https"),
        }
        self.selector = TransportSelector(self.adapters)

    def test_four_workers_receive_stable_unique_addresses(self):
        snapshot = self.device.snapshot()
        addresses = [v["virtual_ip"] for v in snapshot["workers"].values()]
        self.assertEqual(len(addresses), 4)
        self.assertEqual(len(set(addresses)), 4)
        self.assertEqual(snapshot["network"], "10.64.0.0/24")

    def test_cross_farm_route_uses_mux_after_direct_failure(self):
        target_ip = self.device.registry.address_for("farm-b-arm")
        result = self.device.open_stream(
            "farm-a-x86", target_ip, 19391, self.selector, timeout=3
        )
        self.assertEqual(result["route"]["destination_worker"], "farm-b-arm")
        self.assertEqual(result["route"]["service"], "echo")
        self.assertEqual(result["transport"], "mux")
        self.assertEqual(self.adapters["direct"].calls[0][0], "farm-b-arm")
        self.assertEqual(self.adapters["mux"].calls[0][1], "echo")

    def test_disallowed_port_is_rejected(self):
        target_ip = self.device.registry.address_for("farm-b-arm")
        with self.assertRaises(RouteError):
            self.device.resolve("farm-a-x86", target_ip, 22)

    def test_unregistered_destination_is_rejected(self):
        with self.assertRaises(PermissionError):
            self.device.resolve("farm-a-x86", "10.64.0.250", 19391)

    def test_worker_identity_must_match_authenticated_principal(self):
        with self.assertRaises(RouteError):
            self.device.register_authenticated_worker(
                "farm-a-x86", "farm-b-x86", "run-123", "forged"
            )

    def test_wrong_run_is_rejected(self):
        with self.assertRaises(RouteError):
            self.device.register_authenticated_worker(
                "farm-a-x86", "farm-a-x86", "other-run", "stale"
            )

    def test_expired_worker_lease_removes_route(self):
        self.clock.advance(31)
        self.assertEqual(len(self.device.expire_sessions()), 4)
        with self.assertRaises(RouteError):
            self.device.resolve("farm-a-x86", "10.64.0.3", 19391)

    def test_lease_renewal_requires_current_session(self):
        with self.assertRaises(RouteError):
            self.device.renew_lease("farm-a-x86", "wrong-session")
        self.device.renew_lease("farm-a-x86", "session-farm-a-x86")
        self.assertIn("farm-a-x86", self.device.snapshot()["workers"])

    def test_transport_fallback_to_https(self):
        self.selector.set_health("mux", False)
        self.adapters["https"].fail = False
        result = self.device.open_stream(
            "farm-a-arm", self.device.registry.address_for("farm-b-x86"),
            6817, self.selector
        )
        self.assertEqual(result["transport"], "https")
        self.assertEqual(result["route"]["service"], "slurmctld")

    def test_no_healthy_transport_fails_closed(self):
        self.adapters["mux"].fail = True
        self.adapters["https"].fail = True
        with self.assertRaises(ConnectionError):
            self.device.open_stream(
                "farm-a-arm", self.device.registry.address_for("farm-b-x86"),
                6817, self.selector
            )

    def test_reverse_link_adapter_emits_existing_virtual_port_frame(self):
        class FakeMux:
            def __init__(self): self.calls = []
            def open_stream(self, metadata, timeout=10):
                self.calls.append((metadata, timeout))
                return "stream"
        mux = FakeMux()
        adapter = ReverseLinkMuxAdapter(
            mux,
            {"farm-b-arm": "10.64.0.4"},
            {19391: "echo", 6817: "slurmctld"},
        )
        self.assertEqual(adapter.open_stream("farm-b-arm", "echo", 7), "stream")
        self.assertEqual(mux.calls, [
            ({"kind": "vport", "address": "10.64.0.4", "port": 19391}, 7)
        ])

    def test_reverse_link_adapter_rejects_unknown_target_and_service(self):
        class FakeMux:
            def open_stream(self, metadata, timeout=10): return "stream"
        adapter = ReverseLinkMuxAdapter(FakeMux(), {}, {19391: "echo"})
        with self.assertRaises(RouteError):
            adapter.open_stream("unknown", "echo")
        adapter = ReverseLinkMuxAdapter(
            FakeMux(), {"worker": "10.64.0.2"},
            {19391: "echo", 19392: "echo"},
        )
        with self.assertRaises(RouteError):
            adapter.open_stream("worker", "echo")

    def test_shared_registry_authorizes_authenticated_l3_routes(self):
        addresses = {
            "farm-a-x86": "10.239.0.11",
            "farm-a-arm": "10.239.0.12",
            "farm-b-x86": "10.239.0.13",
            "farm-b-arm": "10.239.0.14",
        }
        device = MatrixFlowRoutedDevice(
            list(addresses), {24000: "overlay"},
            network="10.239.0.0/24", run_id="overlay-run",
            lease_seconds=60, clock=self.clock,
            registry=VirtualPortRegistry(
                list(addresses), network="10.239.0.0/24",
                port_services={24000: "overlay"}, addresses=addresses,
            ),
        )
        for worker in addresses:
            device.register_authenticated_worker(
                worker, worker, "overlay-run", "sid-" + worker
            )
        route = device.resolve_worker("farm-a-x86", "10.239.0.14")
        self.assertEqual(route["destination_worker"], "farm-b-arm")
        self.assertEqual(route["destination_ip"], "10.239.0.14")
        with self.assertRaises(RouteError):
            device.resolve_worker("farm-a-x86", "10.239.0.250")
        with self.assertRaises(RouteError):
            device.resolve_worker("not-authenticated", "10.239.0.14")
        with self.assertRaises(RouteError):
            device.resolve_worker("farm-a-x86", "10.239.0.11")
        device.unregister_worker("farm-b-arm", "sid-farm-b-arm")
        with self.assertRaises(ConnectionError):
            device.resolve_worker("farm-a-x86", "10.239.0.14")


if __name__ == "__main__":
    unittest.main(verbosity=2)
