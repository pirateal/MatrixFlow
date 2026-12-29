#!/usr/bin/env python3
"""Local C-library and persistent-stream tests for distributed FP4 shards."""
import hashlib
import json
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from fp4_distributed_overlay import (
    FP4Kernel, FP4ShardServer, request_fp4_shard, _plan_fp4_shards,
    run_distributed_fp4, _close_rpc_sessions
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments" / "cache_circuits" / "fp4_logic_fabric.c"


class FP4DistributedOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="matrixflow-fp4-")
        cls.library_path = Path(cls.temp.name) / "libmatrixflow_fp4.so"
        subprocess.run([
            "cc", "-O3", "-std=c11", "-fPIC", "-shared",
            "-DMATRIXFLOW_FP4_LIBRARY", "-Wno-unused-function",
            str(SOURCE), "-o", str(cls.library_path),
        ], check=True)
        cls.kernel = FP4Kernel(cls.library_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_shard_count_and_work_ranges_are_worker_count_invariant(self):
        for worker_count in (1, 2, 4):
            workers = ["worker-%02d" % (index + 1)
                       for index in range(worker_count)]
            plan = _plan_fp4_shards(1003, workers, slots_per_worker=4)
            self.assertEqual(len(plan), 16)
            self.assertEqual(sum(item[3] for item in plan), 1003)
            self.assertEqual(
                [(item[2], item[2] + item[3]) for item in plan],
                [(0, 63), (63, 126), (126, 189), (189, 252),
                 (252, 315), (315, 378), (378, 441), (441, 504),
                 (504, 567), (567, 630), (630, 693), (693, 755),
                 (755, 817), (817, 879), (879, 941), (941, 1003)],
            )
            per_worker = {
                worker: sum(1 for item in plan if item[0] == worker)
                for worker in workers
            }
            self.assertEqual(set(per_worker.values()), {16 // worker_count})

    def test_disjoint_shards_reassemble_exactly(self):
        for mode in ("lut2", "alu4"):
            expected, _ = self.kernel.compute(0, 257, 0x4D465034, 7, mode)
            left, _ = self.kernel.compute(0, 128, 0x4D465034, 7, mode)
            right, _ = self.kernel.compute(128, 129, 0x4D465034, 7, mode)
            self.assertEqual(left + right, expected)
            self.assertEqual(hashlib.sha256(left + right).hexdigest(),
                             hashlib.sha256(expected).hexdigest())

    def test_repetition_batch_preserves_exact_output(self):
        for mode in ("lut2", "alu4"):
            one, _ = self.kernel.compute(128, 257, 0x4D465034, 1, mode)
            batched, _ = self.kernel.compute(128, 257, 0x4D465034, 64, mode)
            self.assertEqual(batched, one)
            self.assertEqual(hashlib.sha256(batched).digest(),
                             hashlib.sha256(one).digest())

    def test_rpc_reconnects_once_after_transport_loss(self):
        server = FP4ShardServer(("127.0.0.1", 0), "worker-03", self.library_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener_calls = []

        def flaky_opener(timeout):
            opener_calls.append(len(opener_calls) + 1)
            if len(opener_calls) == 1:
                dead, peer = socket.socketpair()
                peer.close()
                return dead
            return socket.create_connection(server.server_address, timeout)

        try:
            task = {
                "task_id": "rpc-reconnect-once",
                "mode": "alu4",
                "start": 17,
                "count": 91,
                "seed": 0x4D465034,
                "repetitions": 9,
            }
            result = request_fp4_shard(
                "worker-03", task, flaky_opener, timeout=10
            )
            expected, _ = self.kernel.compute(
                task["start"], task["count"], task["seed"],
                task["repetitions"], task["mode"]
            )
            self.assertEqual(result["payload"], expected)
            self.assertEqual(result["reconnect_attempts"], 1)
            self.assertEqual(len(opener_calls), 2)
            self.assertEqual(result["sha256"], hashlib.sha256(expected).hexdigest())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_case_report_aggregates_reconnect_attempts(self):
        servers = {}
        threads = []
        for worker in ("worker-02", "worker-03", "worker-04"):
            server = FP4ShardServer(("127.0.0.1", 0), worker, self.library_path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            servers[worker] = server
            threads.append(thread)

        opener_lock = threading.Lock()
        failed_once = {"value": False}

        def opener_for(worker):
            def open_stream(timeout):
                with opener_lock:
                    inject = worker == "worker-02" and not failed_once["value"]
                    if inject:
                        failed_once["value"] = True
                if inject:
                    dead, peer = socket.socketpair()
                    peer.close()
                    return dead
                return socket.create_connection(servers[worker].server_address, timeout)
            return open_stream

        report = Path(self.temp.name) / "reconnect-report.json"
        try:
            cases = run_distributed_fp4(
                "worker-01", ["worker-02", "worker-03", "worker-04"],
                {worker: opener_for(worker)
                 for worker in ("worker-02", "worker-03", "worker-04")},
                self.library_path,
                working_sets=(4096,), worker_counts=(1, 2, 4),
                modes=("alu4",), work_scales=(1,),
                report_path=str(report),
            )
            self.assertEqual(cases["case_count"], 3)
            saved = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(saved["all_hashes_match"])
            remote = [
                worker for worker in saved["cases"][1]["workers"]
                if worker["worker"] == "worker-02"
            ][0]
            self.assertGreaterEqual(remote["reconnect_attempts"], 1)
            self.assertEqual(
                sum(w["reconnect_attempts"] for w in saved["cases"][1]["workers"]),
                1,
            )
        finally:
            _close_rpc_sessions()
            for server in servers.values():
                server.shutdown()
                server.server_close()
            for thread in threads:
                thread.join(timeout=2)

    def test_persistent_worker_rpc_returns_verified_payload(self):
        server = FP4ShardServer(("127.0.0.1", 0), "worker-02", self.library_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for mode in ("lut2", "alu4"):
                expected, _ = self.kernel.compute(0, 257, 0x4D465034, 5, mode)
                scale = 2 if mode == "lut2" else 1
                task = {
                    "task_id": "rpc-" + mode,
                    "mode": mode,
                    "start": 32,
                    "count": 65,
                    "seed": 0x4D465034,
                    "repetitions": 5,
                }
                result = request_fp4_shard(
                    "worker-02", task,
                    lambda timeout: socket.create_connection(server.server_address, timeout),
                    timeout=10,
                )
                begin = task["start"] * scale
                end = begin + task["count"] * scale
                self.assertEqual(result["payload"], expected[begin:end])
                self.assertEqual(result["worker"], "worker-02")
                self.assertEqual(result["connection_reused"], mode == "alu4")
                self.assertEqual(result["sha256"],
                                 hashlib.sha256(result["payload"]).hexdigest())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
