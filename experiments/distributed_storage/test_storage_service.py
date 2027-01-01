import hashlib
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

NETWORK_PATH = str(Path(__file__).resolve().parents[1] / "network_node")
if NETWORK_PATH not in sys.path:
    sys.path.insert(0, NETWORK_PATH)

from blob_store import BlobStore, IntegrityError
from storage_service import (
    DistributedStorageVolume, STORAGE_OPEN, StorageClient, StorageNode,
    StorageProtocolError, StorageRemoteError,
)
from model_cache import HuggingFaceModelFile, ModelCacheGateway, _SafeHubRedirectHandler
from object_store import S3CompatibleObjectStore, ObjectArchiveError
from model_cache_policy import CachePolicyError, ModelCacheIndex
from tcp_mux import MuxTunnel


def deny(metadata):
    raise PermissionError("client accepts no inbound streams")


class MissingObjectError(Exception):
    response = {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class FakeS3Client:
    def __init__(self):
        self.objects = {}

    def head_object(self, Bucket, Key):
        item = self.objects.get((Bucket, Key))
        if item is None:
            raise MissingObjectError(Key)
        body, metadata, content_type = item
        return {"ContentLength": len(body), "Metadata": dict(metadata), "ContentType": content_type}

    def put_object(self, Bucket, Key, Body, ContentType, Metadata):
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        self.objects[(Bucket, Key)] = (data, dict(Metadata), ContentType)
        return {"ETag": hashlib.md5(data).hexdigest()}

    def get_object(self, Bucket, Key):
        item = self.objects.get((Bucket, Key))
        if item is None:
            raise MissingObjectError(Key)
        body, metadata, content_type = item
        return {"Body": MemoryResponse(body, {})}


class MemoryResponse(io.BytesIO):
    def __init__(self, data, headers):
        super().__init__(data)
        self.headers = headers
        self.status = 200

    def read(self, size=-1):
        # Model HTTP responses that return short reads from the network layer.
        return super().read(min(size, 1024) if size >= 0 else size)


class SwarmStorageServiceTests(unittest.TestCase):
    def setUp(self):
        self._thread_ids_before = {thread.ident for thread in threading.enumerate()}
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
        muxes = list(self.client_muxes.values()) + list(self.server_muxes.values())
        for mux in self.client_muxes.values():
            mux.close(graceful=True, shutdown_timeout=0.5)
        for mux in self.server_muxes.values():
            mux.close(graceful=True, shutdown_timeout=0.5)
        for mux in muxes:
            mux._reader.join(timeout=2.0)
            mux._heartbeat.join(timeout=2.0)
        # The multiplexer also owns per-stream pumps and storage service
        # threads. Join every thread created by this fixture so CI never exits
        # while a daemon thread is still writing diagnostics to stdout.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            active = [
                thread for thread in threading.enumerate()
                if thread.ident not in self._thread_ids_before
                and thread.is_alive()
            ]
            if not active:
                break
            for thread in active:
                thread.join(timeout=0.2)
        self.tmp.cleanup()

    def make_source(self):
        data = bytes((i * 73 + i // 19) & 255 for i in range(1_311_111))
        source = self.root / "model-fragment.gguf"
        source.write_bytes(data)
        return source, data

    def add_node(self, node_id):
        store = BlobStore(self.root / node_id, chunk_size=4096)
        node = StorageNode(node_id, store)
        client_socket, server_socket = socket.socketpair()
        client_mux = MuxTunnel(client_socket, on_open=deny, stream_id_start=2)
        server_mux = MuxTunnel(server_socket, on_open=node.route_open, stream_id_start=1)
        self.stores[node_id] = store
        self.client_muxes[node_id] = client_mux
        self.server_muxes[node_id] = server_mux
        client = StorageClient(
            node_id,
            lambda mux=client_mux: mux.open_stream(STORAGE_OPEN, timeout=10),
            timeout=30,
        )
        self.nodes[node_id] = client
        return client

    def test_huggingface_redirect_does_not_forward_controller_token_to_cdn(self):
        handler = _SafeHubRedirectHandler()
        request = urllib.request.Request(
            "https://huggingface.co/org/model/resolve/main/model.safetensors",
            headers={"Authorization": "Bearer controller-secret"},
        )
        redirected = handler.redirect_request(
            request, None, 302, "Found", {},
            "https://cdn-lfs.huggingface.co/signed/model.safetensors?signature=private",
        )
        self.assertNotIn("Authorization", redirected.headers)
        same_host = handler.redirect_request(
            request, None, 302, "Found", {},
            "https://huggingface.co/api/models/org/model",
        )
        self.assertEqual(same_host.headers.get("Authorization"), "Bearer controller-secret")
        with self.assertRaises(urllib.error.HTTPError):
            handler.redirect_request(
                request, None, 302, "Found", {}, "http://cdn.example/model.bin",
            )

    def test_storage_service_runs_over_mux_and_checks_identity(self):
        self.assertEqual(
            self.nodes["node-primary"].ping()["node_id"], "node-primary"
        )
        mux = self.client_muxes["node-primary"]
        before = set(mux._streams)
        with self.assertRaises(ConnectionError):
            mux.open_stream(
                {"kind": "arbitrary-service", "port": 22}, timeout=5
            )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and set(mux._streams) - before:
            time.sleep(0.005)
        self.assertFalse(set(mux._streams) - before)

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
        # The fixture has more than 256 chunks, so this also exercises paged
        # manifest retrieval without placing a large control frame on the tunnel.
        manifest = self.nodes["node-primary"].manifest("model-fragment-v1")
        self.assertGreater(len(manifest["chunks"]), 256)
        self.assertEqual(manifest["total_chunks"], len(manifest["chunks"]))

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

    def test_streaming_upload_resumes_missing_chunks(self):
        data = bytes((i * 29 + 17) & 255 for i in range(37_777))
        chunk_size = 4096
        digest = hashlib.sha256(data).hexdigest()
        node = self.nodes["node-primary"]
        node.begin_blob(
            "resume-stream-v1", "resume-model.bin", len(data), chunk_size,
            digest, {"kind": "resume-test"},
        )
        self.stores["node-primary"].put_chunk(
            "resume-stream-v1", 0, data[:chunk_size]
        )
        result = node.upload_stream(
            io.BytesIO(data), "resume-stream-v1", "resume-model.bin",
            len(data), metadata={"kind": "resume-test"},
            chunk_size=chunk_size, expected_sha256=digest,
        )
        expected_chunks = (len(data) + chunk_size - 1) // chunk_size
        self.assertEqual(result["uploaded_chunks"], expected_chunks - 1)
        self.assertEqual(result["verification"]["sha256"], digest)
        self.assertTrue(node.verify("resume-stream-v1")["verified"])

    def test_model_cache_gateway_streams_and_reuses_huggingface_files(self):
        data = bytes((i * 41 + 9) & 255 for i in range(217_123))
        digest = hashlib.sha256(data).hexdigest()
        spec = HuggingFaceModelFile(
            "matrixflow-test/tiny-model", "0123456789abcdef0123456789abcdef01234567",
            "weights/model.safetensors", expected_sha256=digest,
        )
        response = MemoryResponse(data, {
            "Content-Length": str(len(data)),
            "X-Linked-ETag": f'"{digest}"',
        })
        gateway = ModelCacheGateway(self.volume)
        receipt = gateway.cache_response(
            spec, response, "node-primary",
            ["node-standby-a", "node-standby-b"], chunk_size=8192,
        )
        self.assertEqual(receipt["sha256"], digest)
        self.assertEqual(len(receipt["replica_acknowledgements"]), 2)
        stored_meta = self.stores["node-primary"].manifest(spec.blob_id)["metadata"]
        self.assertEqual(stored_meta, spec.metadata)
        self.assertNotIn("token", json.dumps(stored_meta).lower())

        def no_network(*args, **kwargs):
            raise AssertionError("verified swarm cache should avoid another upstream download")

        reuse_gateway = ModelCacheGateway(self.volume, opener=no_network)
        reused = reuse_gateway.cache_file(
            spec, "node-primary",
            ["node-standby-a", "node-standby-b"], chunk_size=8192,
        )
        self.assertTrue(reused["already_cached"])

        materialized = reuse_gateway.materialize_model_files({
            "files": [{
                "blob_id": spec.blob_id, "filename": spec.filename,
                "sha256": digest,
            }],
        }, "node-standby-b")
        self.assertTrue(materialized["verified"])
        self.assertEqual(materialized["file_count"], 1)
        worker_file = self.stores["node-standby-b"].root / "materialized" / spec.filename
        self.assertEqual(worker_file.read_bytes(), data)
        with self.assertRaises(StorageRemoteError):
            self.nodes["node-standby-b"].materialize(spec.blob_id, "../../outside.gguf")

        destination = self.root / "cached-model" / "model.safetensors"
        downloaded = self.volume.download_file(
            spec.blob_id, destination,
            node_order=["node-standby-b", "node-standby-a"],
        )
        self.assertEqual(downloaded["sha256"], digest)
        self.assertEqual(destination.read_bytes(), data)

    def test_model_cache_resumes_only_missing_upstream_http_ranges(self):
        data = bytes((i * 29 + i // 7) & 255 for i in range(91_337))
        digest = hashlib.sha256(data).hexdigest()
        chunk_size = 8192
        spec = HuggingFaceModelFile(
            "matrixflow-test/range-resume", "0123456789abcdef0123456789abcdef01234567",
            "weights/resumable.safetensors", expected_sha256=digest,
        )

        # Simulate a controller interruption after the first chunk was
        # committed to the primary worker. The remaining chunks are absent.
        self.stores["node-primary"].begin_blob(
            spec.blob_id, spec.filename, len(data), chunk_size,
            digest, spec.metadata,
        )
        self.stores["node-primary"].put_chunk(spec.blob_id, 0, data[:chunk_size])

        requested = []

        def range_opener(request, timeout=120.0):
            value = request.get_header("Range")
            self.assertIsNotNone(value, "resume must not issue a full model GET")
            start_text, end_text = value.removeprefix("bytes=").split("-", 1)
            start, end = int(start_text), int(end_text)
            requested.append((start, end))
            payload = data[start:end + 1]
            response = MemoryResponse(payload, {
                "Content-Length": str(len(payload)),
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
            })
            response.status = 206
            return response

        cache_index = ModelCacheIndex(self.root / "model-cache-policy.sqlite3")
        gateway = ModelCacheGateway(
            self.volume, opener=range_opener, cache_index=cache_index,
        )
        receipt = gateway.cache_file(
            spec, "node-primary",
            ["node-standby-a", "node-standby-b"], chunk_size=chunk_size,
            token_env="",
        )
        self.assertTrue(receipt["resumed_ranges"])
        self.assertEqual(receipt["sha256"], digest)
        indexed = cache_index.get(spec.blob_id)
        self.assertEqual({entry["node"] for entry in indexed}, {
            "node-primary", "node-standby-a", "node-standby-b",
        })
        cache_index.pin(spec.blob_id, "node-primary")
        self.assertTrue(next(
            entry for entry in cache_index.get(spec.blob_id)
            if entry["node"] == "node-primary"
        )["pinned"])
        self.assertEqual(receipt["uploaded_chunks"], 11)
        self.assertEqual(len(requested), 1)
        self.assertEqual(requested[0], (chunk_size, len(data) - 1))
        for node_id in ("node-primary", "node-standby-a", "node-standby-b"):
            verified = self.nodes[node_id].verify(spec.blob_id)
            self.assertTrue(verified["verified"])
            self.assertEqual(verified["sha256"], digest)

    def test_model_snapshot_manifest_and_multi_file_materialization(self):
        repository = "matrixflow-test/multi-shard-model"
        revision = "abcdef0123456789abcdef0123456789abcdef01"
        contents = {
            "config.json": b'{"model_type":"test"}',
            "tokenizer.json": b'{"version":"1.0","model":{"type":"BPE"}}',
            "model-00001-of-00002.safetensors": bytes((i * 11 + 3) & 255 for i in range(37_001)),
            "model-00002-of-00002.safetensors": bytes((i * 17 + 5) & 255 for i in range(41_003)),
        }

        def fake_opener(request, timeout=120.0):
            filename = request.full_url.split("?")[0].rsplit("/", 1)[-1]
            payload = contents[filename]
            digest = hashlib.sha256(payload).hexdigest()
            return MemoryResponse(payload, {
                "Content-Length": str(len(payload)),
                "X-Linked-ETag": f'"{digest}"',
            })

        gateway = ModelCacheGateway(self.volume, opener=fake_opener)
        receipt = gateway.cache_model_files(
            repository, revision, list(contents), "node-primary",
            ["node-standby-a", "node-standby-b"], chunk_size=8192,
        )
        self.assertEqual(receipt["file_count"], 4)
        self.assertEqual(len(receipt["files"]), 4)
        materialized = gateway.materialize_model_files(receipt, "node-standby-a")
        self.assertTrue(materialized["verified"])
        self.assertEqual(materialized["file_count"], 4)
        for filename, expected in contents.items():
            destination = (
                self.stores["node-standby-a"].root / "materialized" / filename
            )
            self.assertEqual(destination.read_bytes(), expected)

        # The small model index itself is a replicated blob and can be used
        # by a replacement controller to rediscover every shard identifier.
        index = self.nodes["node-standby-b"].verify(receipt["model_blob_id"])
        self.assertTrue(index["verified"])
        self.assertEqual(index["sha256"], receipt["manifest_sha256"])

    def test_auto_discovery_resolves_commit_and_caches_all_safetensors_shards(self):
        repository = "matrixflow-test/auto-discovery"
        requested_revision = "main"
        commit = "0123456789abcdef0123456789abcdef01234567"
        contents = {
            "config.json": b'{"model_type":"test"}',
            "tokenizer.json": b'{"tokenizer_class":"TestTokenizer"}',
            "model.safetensors.index.json": b'{"metadata":{"total_size":100}}',
            "model-00001-of-00002.safetensors": bytes((i * 13 + 7) & 255 for i in range(25_013)),
            "model-00002-of-00002.safetensors": bytes((i * 19 + 2) & 255 for i in range(27_019)),
        }
        siblings = []
        for filename, payload in contents.items():
            siblings.append({
                "rfilename": filename, "size": len(payload),
                "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
            })
        siblings.append({"rfilename": "README.md", "size": 123})
        # Force the metadata response above one short-read block. urllib
        # responses may legally return fewer bytes than the requested amount.
        for index in range(40):
            siblings.append({
                "rfilename": f"docs/reference-{index:02d}.md",
                "size": 100 + index,
            })
        model_info = {"sha": commit, "siblings": siblings}

        def fake_opener(request, timeout=120.0):
            if "/api/models/" in request.full_url:
                encoded = json.dumps(model_info).encode("utf-8")
                return MemoryResponse(encoded, {"Content-Length": str(len(encoded))})
            filename = request.full_url.split("?")[0].rsplit("/", 1)[-1]
            payload = contents[filename]
            digest = hashlib.sha256(payload).hexdigest()
            return MemoryResponse(payload, {
                "Content-Length": str(len(payload)),
                "X-Linked-ETag": f'"{digest}"',
            })

        gateway = ModelCacheGateway(self.volume, opener=fake_opener)
        receipt = gateway.cache_huggingface_model(
            repository, requested_revision, "node-primary",
            ["node-standby-a", "node-standby-b"], chunk_size=8192,
        )
        self.assertEqual(receipt["requested_revision"], "main")
        self.assertEqual(receipt["resolved_revision"], commit)
        self.assertEqual(receipt["revision"], commit)
        self.assertEqual(receipt["file_count"], 5)
        self.assertEqual(set(receipt["selected_weight_files"]), {
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        })
        self.assertEqual(
            receipt["known_total_size_bytes"],
            sum(len(value) for value in contents.values()),
        )
        worker_result = gateway.materialize_model_files(receipt, "node-standby-b")
        self.assertTrue(worker_result["verified"])
        for filename, expected in contents.items():
            path = self.stores["node-standby-b"].root / "materialized" / filename
            self.assertEqual(path.read_bytes(), expected)

        gguf = [
            {"rfilename": "model-Q4_K_M.gguf"},
            {"rfilename": "model-Q8_0.gguf"},
        ]
        with self.assertRaises(StorageProtocolError):
            gateway.select_model_files(gguf)
        self.assertEqual(
            gateway.select_model_files(gguf, ["*Q4_K_M.gguf"]),
            ["model-Q4_K_M.gguf"],
        )

    def test_durable_archive_survives_complete_runner_cohort_replacement(self):
        data = bytes((i * 47 + 23) & 255 for i in range(233_117))
        digest = hashlib.sha256(data).hexdigest()
        spec = HuggingFaceModelFile(
            "matrixflow-test/durable-cache", "0123456789abcdef0123456789abcdef01234567",
            "weights/durable-model.safetensors", expected_sha256=digest,
        )
        archive = S3CompatibleObjectStore(FakeS3Client(), "matrixflow-test-bucket")
        gateway = ModelCacheGateway(self.volume, durable_store=archive)
        receipt = gateway.cache_response(
            spec,
            MemoryResponse(data, {
                "Content-Length": str(len(data)),
                "X-Linked-ETag": f'"{digest}"',
            }),
            "node-primary", ["node-standby-a", "node-standby-b"],
            chunk_size=8192,
        )
        self.assertTrue(receipt["durable_archive"]["durable"])
        self.assertTrue(archive.has_blob(spec.blob_id))
        object_keys = list(archive.client.objects)
        self.assertGreater(len(object_keys), 1)  # chunks plus the manifest

        # Simulate the complete ephemeral runner cohort disappearing.
        for mux in self.client_muxes.values():
            mux.close(graceful=True, shutdown_timeout=0.5)
        for mux in self.server_muxes.values():
            mux.close(graceful=True, shutdown_timeout=0.5)

        replacement = {
            name: self.add_node(name)
            for name in ("replacement-primary", "replacement-standby-a", "replacement-standby-b")
        }
        replacement_volume = DistributedStorageVolume(replacement, replica_count=3)

        def no_upstream_network(*args, **kwargs):
            raise AssertionError("durable swarm cache should not redownload the model")

        recovered_gateway = ModelCacheGateway(
            replacement_volume, opener=no_upstream_network, durable_store=archive,
        )
        recovered = recovered_gateway.cache_file(
            spec, "replacement-primary",
            ["replacement-standby-a", "replacement-standby-b"],
            chunk_size=8192,
        )
        self.assertTrue(recovered["already_cached"])
        self.assertTrue(recovered["durable_archived"])
        self.assertEqual(recovered["sha256"], digest)
        self.assertEqual(len(recovered["replica_acknowledgements"]), 2)

        materialized = recovered_gateway.materialize_file(
            spec, "replacement-standby-b",
        )
        self.assertTrue(materialized["verified"])
        local_path = (
            self.stores["replacement-standby-b"].root
            / "materialized" / spec.filename
        )
        self.assertEqual(local_path.read_bytes(), data)

    def test_object_archive_rejects_bad_content_address(self):
        archive = S3CompatibleObjectStore(FakeS3Client(), "matrixflow-test-bucket")
        with self.assertRaises(IntegrityError):
            archive.put_chunk(hashlib.sha256(b"original").hexdigest(), b"tampered")
        with self.assertRaises(ValueError):
            archive.put_chunk("../not-a-digest", b"data")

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



    def test_authenticated_delete_reclaims_only_unreferenced_chunks_and_reports_capacity(self):
        payload = b"shared-content-addressed-chunk" * 256
        digest = hashlib.sha256(payload).hexdigest()
        for blob_id in ("delete-shared-a", "delete-shared-b"):
            self.stores["node-primary"].begin_blob(
                blob_id, blob_id + ".bin", len(payload), len(payload),
                digest, {"kind": "delete-test"},
            )
            self.stores["node-primary"].put_chunk(blob_id, 0, payload)
            self.stores["node-primary"].finalize(blob_id)

        before = self.nodes["node-primary"].disk_usage()
        self.assertEqual(before["node_id"], "node-primary")
        self.assertGreaterEqual(before["free_bytes"], 0)
        result = self.nodes["node-primary"].delete_blob("delete-shared-a")
        self.assertTrue(result["deleted"])
        self.assertEqual(result["chunks_reclaimed"], 0)
        self.assertEqual(result["shared_chunks_retained"], 1)
        self.assertTrue(self.nodes["node-primary"].verify("delete-shared-b")["verified"])

        final = self.nodes["node-primary"].delete_blob("delete-shared-b")
        self.assertEqual(final["chunks_reclaimed"], 1)
        self.assertEqual(final["bytes_reclaimed"], len(payload))
        with self.assertRaises(StorageRemoteError):
            self.nodes["node-primary"].head("delete-shared-b")

    def test_policy_evict_replica_refuses_pinned_or_last_healthy_copy(self):
        source, _ = self.make_source()
        receipt = self.volume.upload_file(
            source, "policy-delete-test", primary_node="node-primary",
            replica_nodes=["node-standby-a", "node-standby-b"],
            chunk_size=4096,
        )
        index = ModelCacheIndex(self.root / "eviction-policy.sqlite3")
        cache_receipt = {
            "blob_id": receipt["blob_id"], "repository": "org/model",
            "revision": "abc123", "filename": "weights.bin",
            "size_bytes": receipt["size_bytes"], "sha256": receipt["sha256"],
            "primary_node": "node-primary",
            "replica_nodes": ["node-standby-a", "node-standby-b"],
        }
        index.register(cache_receipt)
        index.pin(receipt["blob_id"], "node-primary", True)
        with self.assertRaises(CachePolicyError):
            index.evict_replica(self.nodes["node-primary"], receipt["blob_id"])
        index.pin(receipt["blob_id"], "node-primary", False)
        # Two healthy copies remain after this eviction; the final copy is protected.
        removed = index.evict_replica(self.nodes["node-primary"], receipt["blob_id"])
        self.assertEqual(removed["node"], "node-primary")
        self.assertEqual(len(removed["remaining_healthy_nodes"]), 2)
        index.evict_replica(self.nodes["node-standby-a"], receipt["blob_id"])
        with self.assertRaises(CachePolicyError):
            index.evict_replica(self.nodes["node-standby-b"], receipt["blob_id"])


    def test_policy_recovers_missing_replica_from_verified_worker(self):
        source, expected = self.make_source()
        uploaded = self.volume.upload_file(
            source, "recover-replica-test", primary_node="node-primary",
            replica_nodes=["node-standby-a", "node-standby-b"],
            chunk_size=4096,
        )
        index = ModelCacheIndex(self.root / "replica-recovery.sqlite3")
        index.register({
            "blob_id": uploaded["blob_id"], "repository": "org/model",
            "revision": "immutable-revision", "filename": "model.gguf",
            "size_bytes": uploaded["size_bytes"], "sha256": uploaded["sha256"],
            "primary_node": "node-primary",
            "replica_nodes": ["node-standby-a", "node-standby-b"],
        })
        replacement = self.add_node("node-replacement")
        recovered = index.recover_replica(
            self.nodes["node-primary"], replacement, uploaded["blob_id"],
        )
        self.assertTrue(recovered["verified"])
        self.assertEqual(recovered["sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(recovered["target_node"], "node-replacement")
        self.assertIn("node-replacement", index.healthy_nodes(uploaded["blob_id"]))
        destination = self.root / "recovered-replica.gguf"
        replacement.materialize(uploaded["blob_id"], "recovered/model.gguf")
        materialized = (
            self.stores["node-replacement"].root / "materialized"
            / "recovered" / "model.gguf"
        )
        self.assertEqual(materialized.read_bytes(), expected)


    def test_health_audit_and_bounded_recovery_cycle_repair_lost_worker_copy(self):
        source, expected = self.make_source()
        uploaded = self.volume.upload_file(
            source, "scheduled-recovery-test", primary_node="node-primary",
            replica_nodes=["node-standby-a", "node-standby-b"],
            chunk_size=4096,
        )
        index = ModelCacheIndex(self.root / "scheduled-recovery.sqlite3")
        index.register({
            "blob_id": uploaded["blob_id"], "repository": "org/model",
            "revision": "immutable-revision", "filename": "model.gguf",
            "size_bytes": uploaded["size_bytes"], "sha256": uploaded["sha256"],
            "primary_node": "node-primary",
            "replica_nodes": ["node-standby-a", "node-standby-b"],
        })
        # Simulate a worker disappearing; its indexed copy must be marked down.
        self.client_muxes["node-standby-b"].close()
        audit = index.audit_replicas(self.nodes, [uploaded["blob_id"]])
        self.assertIn("node-standby-b", audit["unhealthy_nodes"])
        self.assertEqual(
            set(index.healthy_nodes(uploaded["blob_id"])),
            {"node-primary", "node-standby-a"},
        )

        replacement = self.add_node("node-recovery-target")
        index.set_node_policy(
            "node-recovery-target", quota_bytes=10_000_000,
            measured_used_bytes=0, latency_ms=4.0,
        )
        cycle = index.run_recovery_cycle(self.nodes)
        self.assertEqual(cycle["planned"], 1)
        self.assertEqual(cycle["recovered"], 1)
        self.assertEqual(cycle["failed"], 0)
        self.assertIn("node-recovery-target", index.healthy_nodes(uploaded["blob_id"]))
        recovered = self.nodes["node-recovery-target"].verify(uploaded["blob_id"])
        self.assertTrue(recovered["verified"])
        self.assertEqual(recovered["sha256"], hashlib.sha256(expected).hexdigest())

if __name__ == "__main__":
    unittest.main()
