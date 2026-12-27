from __future__ import annotations

import argparse
import hashlib
import json
import socket
import tempfile
import threading
import time
import unittest

from mf_tcp_protocol import HELLO, TASK, TASK_REQUEST, Frame, recv_frame, send_frame
from odc_memory import (
    ContentAddressedMemory, MemoryCapacityError, MemoryIntegrityError,
    PersistentContentAddressedStore, WorkerObjectCache,
)
from odc_runtime import (
    ODCServer, hash_batch, json_bytes, make_demo_tasks, make_fp4_tasks,
    call_service, discover_service, run_service_provider, run_worker, worker_pool_main,
)


def register_idle_worker(host: str, port: int, worker_id: int, auth_token: str):
    conn = socket.create_connection((host, port), timeout=5)
    metadata = {
        "worker_id": worker_id,
        "hostname": "quorum-test-worker",
        "cpu_count": 2,
        "memory_bytes": 0,
        "roles": ["compute"],
        "capabilities": ["sha256_batch", "fp4_transform", "logical-memory"],
        "auth_token": auth_token,
    }
    send_frame(conn, Frame(HELLO, worker_id, 0, json_bytes(metadata)))
    return conn


def crash_after_first_lease(host: str, port: int, worker_id: int, auth_token: str) -> int:
    """Connect as a normal worker, accept one lease, then disappear."""
    conn = socket.create_connection((host, port), timeout=5)
    metadata = {
        "worker_id": worker_id,
        "hostname": "intentional-crash-test",
        "cpu_count": 1,
        "memory_bytes": 0,
        "roles": ["compute"],
        "capabilities": ["sha256_batch"],
        "auth_token": auth_token,
    }
    send_frame(conn, Frame(HELLO, worker_id, 0, json_bytes(metadata)))
    send_frame(conn, Frame(TASK_REQUEST, worker_id, 1, b""))
    frame = recv_frame(conn)
    if frame.frame_type != TASK:
        conn.close()
        raise AssertionError("crash-test worker did not receive a task")
    task = json.loads(frame.payload.decode("utf-8"))["task"]
    task_id = int(task["task_id"])
    conn.close()
    return task_id


class TestOpenDistributedComputer(unittest.TestCase):
    def test_hash_batch_is_deterministic(self):
        task = make_demo_tasks(total=1, count=4, rounds=7)[0]
        self.assertEqual(hash_batch(task), hash_batch(task))

    def test_cluster_keeps_running_after_minimum_quorum_then_node_loss(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=8, count=4, rounds=8),
            required_workers=3,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
        )
        host, port = server.start()
        idle_connections = []
        try:
            idle_connections.append(register_idle_worker(host, port, 2, "test-session"))
            idle_connections.append(register_idle_worker(host, port, 3, "test-session"))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with server.lock:
                    if len(server.workers) == 2:
                        break
                time.sleep(0.02)
            self.assertEqual(server.summary()["workers_connected"], 2)

            lost_task_id = crash_after_first_lease(host, port, 4, "test-session")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and server.summary()["requeued"] == 0:
                time.sleep(0.02)
            self.assertEqual(server.summary()["requeued"], 1)

            for conn in idle_connections:
                conn.close()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with server.lock:
                    if not server.workers:
                        break
                time.sleep(0.02)

            # Only one worker returns after quorum was reached. It must be
            # allowed to finish the requeued job and all remaining work.
            outcome = run_worker(
                host, port, 2, heartbeat_interval=0.1, auth_token="test-session"
            )
            self.assertTrue(server.done.wait(5))
            summary = server.summary()
            self.assertEqual(summary["completed"], 8)
            self.assertEqual(summary["verified_results"], 8)
            self.assertEqual(summary["requeued"], 1)
            self.assertEqual(summary["attempts"], 9)
            self.assertEqual(outcome["tasks"], 8)
            self.assertEqual(server.tasks[lost_task_id].attempts, 2)
            self.assertEqual(summary["errors"], [])
        finally:
            server.stop()

    def test_content_addressed_memory_deduplicates_and_enforces_capacity(self):
        memory = ContentAddressedMemory(capacity_bytes=8)
        digest = memory.put(b"abcd")
        self.assertEqual(digest, memory.put(b"abcd"))
        self.assertEqual(memory.get(digest), b"abcd")
        self.assertTrue(memory.contains(digest))
        self.assertEqual(memory.stats().object_count, 1)
        self.assertEqual(memory.stats().used_bytes, 4)
        self.assertEqual(memory.stats().deduplicated_puts, 1)
        with self.assertRaises(MemoryIntegrityError):
            memory.put(b"wrong", expected_digest=digest)
        with self.assertRaises(MemoryCapacityError):
            memory.put(b"12345")
        self.assertTrue(memory.delete(digest))
        self.assertEqual(memory.stats().used_bytes, 0)

    def test_two_workers_run_native_fp4_through_logical_memory(self):
        memory = ContentAddressedMemory(capacity_bytes=2 * 1024 * 1024)
        tasks = make_fp4_tasks(memory, total=12, node_count=4097, shared_input=True)
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=tasks,
            required_workers=2,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
            memory_store=memory,
        )
        host, port = server.start()
        outcomes: dict[int, dict] = {}
        failures: list[BaseException] = []

        def run(worker_id: int):
            try:
                outcomes[worker_id] = run_worker(
                    host, port, worker_id, heartbeat_interval=0.1, auth_token="test-session"
                )
            except BaseException as exc:
                failures.append(exc)

        threads = [
            threading.Thread(target=run, args=(worker_id,), daemon=True)
            for worker_id in (12, 13)
        ]
        try:
            for thread in threads:
                thread.start()
            self.assertTrue(server.done.wait(15), "FP4 workers did not finish")
            for thread in threads:
                thread.join(timeout=5)
            self.assertFalse(failures, repr(failures))
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            summary = server.summary()
            self.assertEqual(summary["completed"], 12)
            self.assertEqual(summary["verified_results"], 12)
            self.assertEqual(summary["errors"], [])
            stored_keys = {record.spec["input_key"] for record in server.tasks.values()}
            stored_keys.update(record.result for record in server.tasks.values())
            self.assertEqual(summary["logical_memory"]["object_count"], len(stored_keys))
            self.assertEqual(summary["logical_memory"]["puts"], 13)
            self.assertEqual(summary["logical_memory"]["misses"], 0)
            self.assertEqual(len({record.spec["input_key"] for record in server.tasks.values()}), 1)
            self.assertEqual(set(outcomes), {12, 13})
            cache_stats = [item["object_cache"] for item in outcomes.values()]
            self.assertEqual(sum(item["misses"] for item in cache_stats), 2)
            self.assertEqual(sum(item["hits"] for item in cache_stats), 10)
            self.assertEqual(sum(item["bytes_fetched"] for item in cache_stats), 4098)
            for record in server.tasks.values():
                self.assertIsNotNone(record.result)
                self.assertTrue(memory.contains(record.result))
                output = memory.get(record.result)
                self.assertEqual(len(output), (record.spec["node_count"] + 1) // 2)
                self.assertEqual(memory.digest(output), record.result)
        finally:
            server.stop()

    def test_service_registry_discovers_and_expires_providers(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=1, count=1, rounds=1),
            required_workers=1,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
        )
        host, port = server.start()
        provider = socket.create_connection((host, port), timeout=5)
        metadata = {
            "worker_id": 78,
            "node_id": "storage-node-1",
            "hostname": "local-storage-node",
            "cpu_count": 1,
            "host_cpu_count": 4,
            "memory_bytes": 0,
            "roles": ["compute"],
            "capabilities": ["sha256_batch"],
            "services": [{
                "name": "matrixflow-object-store",
                "version": "v1",
                "capabilities": ["object-get", "object-put"],
            }],
            "auth_token": "test-session",
        }
        try:
            send_frame(provider, Frame(HELLO, 78, 0, json_bytes(metadata)))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with server.lock:
                    if "matrixflow-object-store" in server.services:
                        break
                time.sleep(0.02)

            found = discover_service(
                host, port, 79, "matrixflow-object-store", "test-session"
            )
            self.assertTrue(found["available"])
            self.assertEqual(len(found["providers"]), 1)
            self.assertEqual(found["providers"][0]["worker_id"], 78)
            self.assertEqual(found["providers"][0]["node_id"], "storage-node-1")
            self.assertEqual(
                found["providers"][0]["capabilities"],
                ["object-get", "object-put"],
            )

            provider.close()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with server.lock:
                    if "matrixflow-object-store" not in server.services:
                        break
                time.sleep(0.02)

            missing = discover_service(
                host, port, 80, "matrixflow-object-store", "test-session"
            )
            self.assertFalse(missing["available"])
            self.assertEqual(missing["providers"], [])
        finally:
            try:
                provider.close()
            except OSError:
                pass
            server.stop()

    def test_worker_pool_registers_advertised_service(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=12, count=512, rounds=3000),
            required_workers=2,
            heartbeat_timeout=8,
            lease_seconds=20,
            auth_token="test-session",
        )
        host, port = server.start()
        pool_results: list[int] = []
        pool_errors: list[BaseException] = []

        def start_pool():
            try:
                pool_results.append(worker_pool_main(argparse.Namespace(
                    host=host,
                    port=port,
                    worker_id_base=101,
                    count=2,
                    heartbeat_interval=0.1,
                    cache_capacity_mb=1,
                    auth_token="test-session",
                    node_id="service-node",
                    service=["matrixflow-object-store"],
                )))
            except BaseException as exc:
                pool_errors.append(exc)

        pool_thread = threading.Thread(target=start_pool, daemon=True)
        try:
            pool_thread.start()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with server.lock:
                    provider_ids = set(server.services.get("matrixflow-object-store", {}))
                if provider_ids == {101, 102}:
                    break
                time.sleep(0.02)

            self.assertEqual(provider_ids, {101, 102})
            discovered = discover_service(
                host, port, 109, "matrixflow-object-store", "test-session"
            )
            self.assertTrue(discovered["available"])
            self.assertEqual(
                {item["worker_id"] for item in discovered["providers"]},
                {101, 102},
            )
            self.assertTrue(server.done.wait(20))
            pool_thread.join(timeout=10)
            self.assertFalse(pool_thread.is_alive())
            self.assertFalse(pool_errors, repr(pool_errors))
            self.assertEqual(pool_results, [0])
            self.assertEqual(server.summary()["completed"], 12)
        finally:
            server.stop()

    def test_routed_object_store_service_put_get_and_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            server = ODCServer(
                host="127.0.0.1",
                port=0,
                tasks=make_demo_tasks(total=1, count=1, rounds=1),
                required_workers=1,
                heartbeat_timeout=5,
                lease_seconds=5,
                auth_token="test-session",
            )
            host, port = server.start()
            stop_provider = threading.Event()
            provider_results: list[dict] = []
            provider_errors: list[BaseException] = []

            def provider_main():
                try:
                    provider_results.append(run_service_provider(
                        host=host,
                        port=port,
                        worker_id=91,
                        node_id="persistent-store-node",
                        service_names=["matrixflow-object-store", "odc.node-info"],
                        auth_token="test-session",
                        store_dir=directory,
                        capacity_mb=2,
                        heartbeat_interval=0.1,
                        stop_event=stop_provider,
                    ))
                except BaseException as exc:
                    provider_errors.append(exc)

            thread = threading.Thread(target=provider_main, daemon=True)
            try:
                thread.start()
                ready = False
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with server.lock:
                        ready = 91 in server.services.get("matrixflow-object-store", {})
                    if ready:
                        break
                    time.sleep(0.02)
                self.assertTrue(ready, "object-store service provider did not register")

                payload = b"MatrixFlow distributed object storage"
                expected = hashlib.sha256(payload).hexdigest()
                stored = call_service(
                    host, port, 92, "matrixflow-object-store", "put",
                    {"data_hex": payload.hex(), "expected_digest": expected},
                    "test-session",
                )
                self.assertEqual(stored["result"]["digest"], expected)
                self.assertTrue(stored["result"]["stored"])

                fetched = call_service(
                    host, port, 93, "matrixflow-object-store", "get",
                    {"digest": expected}, "test-session",
                )
                self.assertEqual(bytes.fromhex(fetched["result"]["data_hex"]), payload)
                self.assertEqual(fetched["provider_worker_id"], 91)

                info = call_service(
                    host, port, 94, "odc.node-info", "info", {}, "test-session"
                )
                self.assertEqual(info["result"]["node_id"], "persistent-store-node")

                stats = call_service(
                    host, port, 95, "matrixflow-object-store", "stats", {}, "test-session"
                )
                self.assertEqual(stats["result"]["object_count"], 1)

                stop_provider.set()
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
                self.assertFalse(provider_errors, repr(provider_errors))
                self.assertEqual(provider_results[0]["calls"], 4)

                deadline = time.monotonic() + 5
                registered = True
                while time.monotonic() < deadline:
                    with server.lock:
                        registered = 91 in server.services.get("matrixflow-object-store", {})
                    if not registered:
                        break
                    time.sleep(0.02)
                self.assertFalse(registered)
                with self.assertRaises(LookupError):
                    call_service(
                        host, port, 96, "matrixflow-object-store", "stats", {},
                        "test-session",
                    )
            finally:
                stop_provider.set()
                thread.join(timeout=5)
                server.stop()

    def test_persistent_object_store_recovers_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            first = PersistentContentAddressedStore(directory, capacity_bytes=32)
            digest = first.put(b"persistent-matrix")
            self.assertEqual(first.put(b"persistent-matrix"), digest)
            self.assertEqual(first.stats().object_count, 1)
            self.assertEqual(first.stats().deduplicated_puts, 1)
            with self.assertRaises(MemoryCapacityError):
                first.put(b"x" * 64)

            restarted = PersistentContentAddressedStore(directory, capacity_bytes=32)
            self.assertEqual(restarted.get(digest), b"persistent-matrix")
            self.assertTrue(restarted.contains(digest))
            self.assertEqual(restarted.stats().object_count, 1)
            self.assertTrue(restarted.delete(digest))
            with self.assertRaises(KeyError):
                restarted.get(digest)

    def test_worker_object_cache_is_bounded_lru_and_integrity_checked(self):
        cache = WorkerObjectCache(capacity_bytes=6)
        objects = {
            "a": b"aaa",
            "b": b"bb",
            "c": b"c",
            "d": b"ddd",
        }
        digests = {name: hashlib.sha256(payload).hexdigest() for name, payload in objects.items()}
        self.assertTrue(cache.put(digests["a"], objects["a"]))
        self.assertTrue(cache.put(digests["b"], objects["b"]))
        self.assertTrue(cache.put(digests["c"], objects["c"]))
        self.assertEqual(cache.get(digests["a"]), objects["a"])
        self.assertTrue(cache.put(digests["d"], objects["d"]))
        self.assertTrue(cache.contains(digests["a"]))
        self.assertTrue(cache.contains(digests["d"]))
        self.assertFalse(cache.contains(digests["b"]))
        self.assertFalse(cache.contains(digests["c"]))
        with self.assertRaises(MemoryIntegrityError):
            cache.put(digests["a"], b"corrupted")
        with self.assertRaises(KeyError):
            cache.get(digests["b"])
        stats = cache.stats()
        self.assertEqual(stats.object_count, 2)
        self.assertEqual(stats.used_bytes, 6)
        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.misses, 1)
        self.assertEqual(stats.evictions, 2)
        self.assertEqual(stats.bytes_fetched, 9)

    def test_worker_pool_uses_multiple_independent_cpu_sessions(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=16, count=8, rounds=16),
            required_workers=4,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
        )
        host, port = server.start()
        try:
            rc = worker_pool_main(argparse.Namespace(
                host=host,
                port=port,
                worker_id_base=50,
                count=4,
                heartbeat_interval=0.1,
                auth_token="test-session",
            ))
            self.assertEqual(rc, 0)
            self.assertTrue(server.done.wait(2))
            summary = server.summary()
            self.assertEqual(summary["completed"], 16)
            self.assertEqual(summary["verified_results"], 16)
            self.assertEqual(summary["errors"], [])
        finally:
            server.stop()

    def test_three_workers_execute_verified_tasks(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=24, count=32, rounds=256),
            required_workers=3,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
        )
        host, port = server.start()
        outcomes: dict[int, dict] = {}
        failures: list[BaseException] = []

        def run(worker_id: int):
            try:
                outcomes[worker_id] = run_worker(host, port, worker_id, heartbeat_interval=0.1, auth_token="test-session")
            except BaseException as exc:
                failures.append(exc)

        threads = [
            threading.Thread(target=run, args=(worker_id,), daemon=True)
            for worker_id in (2, 3, 4)
        ]
        try:
            for thread in threads:
                thread.start()
            self.assertTrue(server.done.wait(15), "coordinator did not finish the task set")
            for thread in threads:
                thread.join(timeout=10)
            self.assertFalse(failures, repr(failures))
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            summary = server.summary()
            self.assertEqual(summary["completed"], 24)
            self.assertEqual(summary["verified_results"], 24)
            self.assertEqual(summary["queued"], 0)
            self.assertEqual(summary["running"], 0)
            self.assertEqual(summary["requeued"], 0)
            self.assertEqual(set(outcomes), {2, 3, 4})
            self.assertEqual(sum(item["tasks"] for item in outcomes.values()), 24)
            self.assertTrue(all(item["tasks"] > 0 for item in outcomes.values()))
            self.assertEqual(summary["errors"], [])
        finally:
            server.stop()

    def test_disconnected_worker_task_is_requeued_and_verified(self):
        server = ODCServer(
            host="127.0.0.1",
            port=0,
            tasks=make_demo_tasks(total=6, count=3, rounds=5),
            required_workers=1,
            heartbeat_timeout=5,
            lease_seconds=5,
            auth_token="test-session",
        )
        host, port = server.start()
        try:
            lost_task_id = crash_after_first_lease(host, port, 91, "test-session")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and server.summary()["requeued"] == 0:
                time.sleep(0.05)
            self.assertEqual(server.summary()["requeued"], 1)

            result = run_worker(host, port, 1, heartbeat_interval=0.1, auth_token="test-session")
            self.assertTrue(server.done.wait(5))
            summary = server.summary()
            self.assertEqual(summary["completed"], 6)
            self.assertEqual(summary["verified_results"], 6)
            self.assertEqual(summary["requeued"], 1)
            self.assertEqual(summary["attempts"], 7)
            self.assertEqual(result["tasks"], 6)
            self.assertEqual(server.tasks[lost_task_id].attempts, 2)
            self.assertEqual(server.tasks[lost_task_id].status, "complete")
            self.assertEqual(summary["errors"], [])
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
