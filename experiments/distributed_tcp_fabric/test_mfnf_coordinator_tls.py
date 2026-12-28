"""TLS loopback integration for the existing outbound MFNF WorkerSession."""
import os
import socket
import threading
import unittest
from pathlib import Path

from mfnf_coordinator_session import accept_worker
from mfnf_durable_session import execute_worker_session_message
from mfnf_worker_session import WorkerConfig, WorkerSession, recv_record, send_record


class CoordinatorTLSIntegrationTests(unittest.TestCase):
    def test_verified_worker_registration_and_result_exchange(self):
        required = ("MFNF_TLS_CERT", "MFNF_TLS_KEY", "MFNF_TLS_CA")
        if any(not os.environ.get(name) for name in required):
            self.skipTest("CI TLS certificate environment is not configured")

        secret = b"test-worker-secret-for-ci"
        server_context = __import__("ssl").SSLContext(__import__("ssl").PROTOCOL_TLS_SERVER)
        server_context.minimum_version = __import__("ssl").TLSVersion.TLSv1_2
        server_context.load_cert_chain(os.environ["MFNF_TLS_CERT"], os.environ["MFNF_TLS_KEY"])

        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        server_result = {}
        server_errors = []

        def coordinator():
            conn = None
            try:
                conn, worker_id = accept_worker(
                    listener, server_context, {"worker-tls-test": secret}
                )
                server_result["worker_id"] = worker_id
                send_record(conn, {
                    "kind": "task",
                    "task_id": "tls-tile-1",
                    "tile": {
                        "task_type": "matrixflow.int4_matmul.v1",
                        "payload_b64": "EjQ1Nnc=",
                        "payload_sha256": __import__("hashlib").sha256(bytes.fromhex("12 34 56 77")).hexdigest(),
                    },
                })
                server_result["result"] = recv_record(conn)
            except Exception as exc:
                server_errors.append(exc)
            finally:
                if conn is not None:
                    conn.close()
                listener.close()

        thread = threading.Thread(target=coordinator, daemon=True)
        thread.start()
        config = WorkerConfig(
            coordinator_host="localhost",
            coordinator_port=port,
            worker_id="worker-tls-test",
            shared_secret=secret,
            ca_file=os.environ["MFNF_TLS_CA"],
        )
        worker = WorkerSession(config)
        try:
            registration = worker.connect()
            self.assertEqual(registration["kind"], "registered")
            task = worker.receive()
            # Use the production session adapter; task payload and result digest
            # are validated by the same code used by durable task execution.
            execute_worker_session_message(worker, task)
        finally:
            worker.close()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "coordinator TLS thread did not finish")
        if server_errors:
            raise server_errors[0]
        self.assertEqual(server_result["worker_id"], "worker-tls-test")
        self.assertEqual(server_result["result"]["kind"], "result")
        self.assertEqual(server_result["result"]["task_id"], "tls-tile-1")
        self.assertEqual(server_result["result"]["result"]["result_sha256"],
                         __import__("hashlib").sha256(
                             __import__("base64").b64decode(
                                 server_result["result"]["result"]["result_b64"]
                             )
                         ).hexdigest())


if __name__ == "__main__":
    unittest.main()
