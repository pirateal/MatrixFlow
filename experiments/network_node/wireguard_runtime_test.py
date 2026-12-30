import base64
import subprocess
import unittest

from wireguard_runtime import ReconcileError, WireGuardReconciler


def key(seed):
    return base64.b64encode(bytes([seed]) * 32).decode()


class FakeRunner:
    def __init__(self, peers=()):
        self.peers = set(peers)
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        if args[:4] == ["wg", "show", "wg0", "peers"]:
            return subprocess.CompletedProcess(args, 0, "\n".join(sorted(self.peers)), "")
        if args[:4] == ["ip", "route", "show", "exact"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[:4] == ["wg", "set", "wg0", "peer"] and args[-1] == "remove":
            self.peers.discard(args[4])
        elif args[:4] == ["wg", "set", "wg0", "peer"]:
            self.peers.add(args[4])
        return subprocess.CompletedProcess(args, 0, "", "")


def snapshot():
    return {"generation": 8, "nodes": [
        {"node_id": "worker-a", "role": "primary", "public_key": key(1),
         "overlay_ip": "10.240.0.2", "active": True},
        {"node_id": "worker-b", "role": "primary", "public_key": key(2),
         "overlay_ip": "10.240.0.3", "active": True},
        {"node_id": "worker-c", "role": "standby", "public_key": key(3),
         "overlay_ip": "10.240.0.4", "active": True},
        {"node_id": "worker-dead", "role": "primary", "public_key": key(4),
         "overlay_ip": "10.240.0.5", "active": False},
    ]}


class WireGuardRuntimeTests(unittest.TestCase):
    def test_reconcile_installs_primary_peers_and_route(self):
        stale = key(9)
        runner = FakeRunner([stale])
        result = WireGuardReconciler(runner=runner).reconcile(snapshot())
        self.assertEqual(result["desired_peer_count"], 2)
        self.assertEqual(result["removed_peer_count"], 1)
        self.assertEqual(runner.peers, {key(1), key(2)})
        self.assertIn(["ip", "route", "replace", "10.240.0.0/24", "dev", "wg0"], runner.calls)
        self.assertIn(["sysctl", "-q", "-w", "net.ipv4.ip_forward=1"], runner.calls)

    def test_standby_peers_are_excluded_until_promoted(self):
        runner = FakeRunner()
        result = WireGuardReconciler(runner=runner).reconcile(snapshot(), include_standby=True)
        self.assertEqual(result["desired_peer_count"], 3)
        self.assertIn(key(3), runner.peers)

    def test_inactive_nodes_never_become_peers(self):
        peers = WireGuardReconciler.validate_snapshot(snapshot())
        self.assertNotIn("worker-dead", {p.node_id for p in peers})

    def test_duplicate_keys_and_out_of_range_addresses_are_rejected(self):
        bad = snapshot()
        bad["nodes"][1]["public_key"] = bad["nodes"][0]["public_key"]
        with self.assertRaises(ReconcileError):
            WireGuardReconciler.validate_snapshot(bad)
        bad = snapshot()
        bad["nodes"][0]["overlay_ip"] = "10.241.0.2"
        with self.assertRaises(ReconcileError):
            WireGuardReconciler.validate_snapshot(bad)


    def test_eight_node_pool_keeps_four_standby_off_data_plane_until_enabled(self):
        nodes = []
        for index in range(8):
            nodes.append({
                "node_id": f"worker-{index + 1:02d}",
                "role": "primary" if index < 4 else "standby",
                "public_key": key(index + 1),
                "overlay_ip": f"10.240.0.{index + 2}",
                "active": True,
            })
        pool = {"generation": 12, "nodes": nodes}
        primary_runner = FakeRunner()
        primary = WireGuardReconciler(runner=primary_runner).reconcile(pool)
        self.assertEqual(primary["desired_peer_count"], 4)
        self.assertEqual(len(primary_runner.peers), 4)
        full_runner = FakeRunner()
        full = WireGuardReconciler(runner=full_runner).reconcile(pool, include_standby=True)
        self.assertEqual(full["desired_peer_count"], 8)
        self.assertEqual(len(full_runner.peers), 8)

    def test_invalid_interface_is_rejected(self):
        with self.assertRaises(ReconcileError):
            WireGuardReconciler("bad/interface")


if __name__ == "__main__":
    unittest.main()
