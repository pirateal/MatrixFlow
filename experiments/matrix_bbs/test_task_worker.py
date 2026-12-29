import contextlib
import hashlib
import io
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path

from bbs import BBS, Handler, initialise
from task_worker import _request, execute, run_once


class TaskWorkerTest(unittest.TestCase):
    def test_transport_retry_reuses_the_same_claim_request(self):
        with patch("task_worker.api",
                   side_effect=[RuntimeError("Cannot reach BBS: timed out"), {"task": None}]) as call:
            with patch("task_worker.time.sleep"):
                result = _request("http://bbs", "token", "POST", "/api/v1/tasks/claim",
                                  {"request_id": "stable-claim"})
        self.assertEqual(result, {"task": None})
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args_list[0].args, call.call_args_list[1].args)

    def test_sha256_operation(self):
        result = execute({"operation": "sha256", "data": "MatrixFlow"})
        self.assertEqual(result["sha256"], hashlib.sha256(b"MatrixFlow").hexdigest())
        self.assertEqual(result["bytes"], 10)

    def test_sum_i64_operation(self):
        self.assertEqual(execute({"operation": "sum_i64", "values": [1, -2, 5]})["sum"], 4)

    def test_unknown_operation_rejected_without_execution(self):
        with self.assertRaisesRegex(ValueError, "OPERATION_NOT_ALLOWLISTED"):
            execute({"operation": "shell", "command": "echo unsafe"})

    def test_invalid_payloads_rejected(self):
        for payload in (
            {"operation": "sha256", "data": 123},
            {"operation": "sum_i64", "values": [True]},
            {"operation": "sum_i64", "values": [1] * 4097},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                execute(payload)

    def test_worker_claims_executes_and_submits_over_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "bbs.sqlite3")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                initialise(db_path)
            tokens = {}
            for line in output.getvalue().splitlines():
                if "_TOKEN=" in line:
                    name, value = line.split("=", 1)
                    tokens[name.removesuffix("_TOKEN")] = value
            app = BBS(db_path)
            admin = app.principal(tokens["HUMAN-ADMIN"])
            app.handle("POST", "/api/v1/tasks", admin, {
                "project": "worker-test", "title": "remote checksum",
                "payload": {"operation": "sha256", "data": "remote payload"},
            })
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            server.app = app
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                submitted = run_once(url, tokens["AGENT-01"], request_id="http-worker-test")
                self.assertEqual(submitted["status"], "submitted")
                self.assertTrue(submitted["result"]["ok"])
                self.assertEqual(
                    submitted["result"]["output"]["sha256"],
                    hashlib.sha256(b"remote payload").hexdigest(),
                )
                self.assertIsNone(run_once(url, tokens["AGENT-01"]))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
