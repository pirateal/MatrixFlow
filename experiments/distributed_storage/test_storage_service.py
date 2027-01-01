import hashlib
import socket
import sys
import tempfile
import unittest
from pathlib import Path

NETWORK_PATH = str(Path(__file__).resolve().parents[1] / "network_node")
if NETWORK_PATH not in sys.path:
    sys.path.insert(0, NETWORK_PATH)

from blob_store import BlobStore, IntegrityError
from storage_service import (
    DistributedStorageVolume, STORAGE_OPEN, StorageClient, StorageNode,
    StorageProtocolError, StorageRemoteError,
)
from tcp_mux import MuxTunnel


def deny(metadata):
    raise PermissionError("client accepts no inbound streams")


class SwarmStorageServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.nodes = {}
        self.stores = {}
        self.client_muxes = {}
        self.server_muxes = {}
        for node_id in ("node-primary", "node-standby-a", "node-standby-b"):
            store = BlobStore(self.root / node_id, chunk_size=4096)
            node = StorageNode(node_id, store)
            client_socket, server_socket = socket.socketpair()
            client_mux = MuxTunnel(client_socket, on_open=deny, stream_id_start=2)
            server_mux = MuxTunnel(server_socket, on_open=node.route_open, stream_id_start=1)
            self.stores[node_id] = store
            self.client_muxes[node_id] = client_mux
            self.server_muxes[node_id] = server_mux
            self.nodes[node_id] = StorageClient(
                node_id,
                lambda mux=client_mux: mux.open_stream(STORAGE_OPEN, timeout=10),
                timeout=30,
            )
        self.volume = DistributedStorageVolume(self.nodes, replica_count=3)

    def tearDown(self):
        # Let per-stream pump threads finish before closing the parent tunnel.
        muxes = list(self.client_muxes.values()) + list(self.server_muxes.values())
        deadline = __import__("time").monotonic() + 2.0
        while __import__("time").monotonic() < deadline:
            if not any(mux._streams for mux in muxes):
                break
            __import__("time").sleep(0.02)
        # Graceful Mux shutdown avoids leaving daemon reader/heartbeat threads
        # printing during interpreter finalization on fast CI runners.
        for mux in self.client_muxes.values():
            mux.close(graceful=True, shutdown_timeout=1.0)
        for mux in self.server_muxes.values():
            mux.close(graceful=True, shutdown_timeout=1.0)
        for mux in muxes:
            mux._reader.join(timeout=2.0)
            mux._heartbeat.join(timeout=2.0)
        self.tmp.cleanup()

    def make_source(self):
        data = bytes((i * 73 + i // 19) & 255 for i in range(311_111))
        source = self.root / "model-fragment.gguf"
        source.write_bytes(data)
        return source, data

    def test_storage_service_runs_over_mux_and_checks_identity(self):
        self.assertEqual(
            self.nodes["node-primary"].ping()["node_id"], "node-primary"
        )
        with self.assertRaises(ConnectionError):
            self.client_muxes["node-primary"].open_stream(
                {"kind": "arbitrary-service", "port": 22}, timeout=5
            )

    def test_replication_and_read_after_primary_loss(self):
        source, expected = self.make_source()
        record = self.volume.upload_file(
            source, "model-fragment-v1", primary_node="node-primary",
            replica_nodes=["node-standby-a", "node-standby-b"],
            metadata={"model": "test-fixture", "format": "GGUF"},
            chunk_size=4096,
        )
        self.assertEqual(record["replica_count"], 3)
        self.assertEqual(len(record["replica_acknowledgements"]), 2)
        self.assertTrue(all(x["verified"] for x in record["replica_acknowledgements"]))
        self.assertEqual(record["sha256"], hashlib.sha256(expected).hexdigest())

        # Simulate the primary worker disappearing. Retrieval must succeed
        # from a separately acknowledged standby replica.
        self.client_muxes["node-primary"].close()
        destination = self.root / "recovered" / "model-fragment.gguf"
        result = self.volume.download_file(
            "model-fragment-v1", destination,
            node_order=["node-standby-a", "node-standby-b"],
        )
        self.assertEqual(result["source_node"], "node-standby-a")
        self.assertTrue(result["verified"])
        self.assertEqual(destination.read_bytes(), expected)

    def test_corrupt_replica_is_not_accepted(self):
        source, _ = self.make_source()
        self.volume.upload_file(
            source, "corrupt-test-v1", primary_node="node-primary",
            replica_nodes=["node-standby-a", "node-standby-b"],
            chunk_size=4096,
        )
        manifest = self.stores["node-standby-a"].manifest("corrupt-test-v1")
        first = manifest["chunks"][0]
        self.stores["node-standby-a"]._path(first["sha256"]).write_bytes(b"bad")
        with self.assertRaises(StorageRemoteError):
            self.nodes["node-standby-a"].verify("corrupt-test-v1")
        destination = self.root / "fallback.gguf"
        result = self.volume.download_file(
            "corrupt-test-v1", destination,
            node_order=["node-standby-a", "node-standby-b"],
        )
        self.assertEqual(result["source_node"], "node-standby-b")
        self.assertEqual(destination.read_bytes(), source.read_bytes())


if __name__ == "__main__":
    unittest.main()
