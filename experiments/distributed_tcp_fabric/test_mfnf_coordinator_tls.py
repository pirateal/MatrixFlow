"""TLS + SQLite integration for a durable MFNF tile worker session."""
import os
import socket
import ssl
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "network_controller"))

from durable_task_queue import DurableTaskQueue
from mfnf_coordinator_session import accept_worker, dispatch_one_queued_tile
from mfnf_durable_task_bridge import enqueue_tile, verify_completed_tile
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import pack_i4
from mfnf_worker_session import WorkerConfig, WorkerSession


class CoordinatorTLSIntegrationTests(unittest.TestCase):
    def test_durable_queue_tile_executes_over_verified_tls_session(self):
        required = ("MFNF_TLS_CERT", "MFNF_TLS_KEY", "MFNF_TLS_CA")
        if any(not os.environ.get(name) for name in required):
            self.skipTest("CI TLS certificate environment is not configured")

        with tempfile.TemporaryDirectory() as temp_dir:
            queue = DurableTaskQueue(Path(temp_dir) / "mfnf-tasks.sqlite")
            envelope = TileEnvelope(
                session_id="tls-session", task_id="tls-tile-1",
                source_worker="coordinator", destination_worker="worker-tls-test",
                sequence=1, tensor_id="tls-tensor", tile_index=(0, 0, 0),
                dtype="int4", shape=(2, 2, 2),
                payload=pack_i4((1, 2, 3, 4, 5, 6, 7, 7)),
            )
            enqueue_tile(queue, envelope)

            secret = b"test-worker-secret-for-ci"
            server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_context.minimum_version = ssl.TLSVersion.TLSv1_2
            server_context.load_cert_chain(
                os.environ["MFNF_TLS_CERT"], os.environ["MFNF_TLS_KEY"]
            )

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
                    server_result["completion"] = dispatch_one_queued_tile(
                        conn, queue, worker_id, lease_seconds=30
                    )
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
                from mfnf_durable_session import execute_worker_session_message
                execute_worker_session_message(worker, task)
            finally:
                worker.close()

            thread.join(5)
            self.assertFalse(thread.is_alive(), "coordinator TLS thread did not finish")
            if server_errors:
                raise server_errors[0]

            self.assertEqual(server_result["worker_id"], "worker-tls-test")
            self.assertEqual(server_result["completion"]["values"], [19, 20, 43, 46])
            self.assertTrue(server_result["completion"]["completed"])
            self.assertTrue(
                verify_completed_tile(queue, envelope.task_id, envelope)["verified"]
            )


if __name__ == "__main__":
    unittest.main()
