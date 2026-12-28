"""TLS loopback integration for the existing outbound MFNF WorkerSession."""
import base64
import hashlib
import os
import socket
import ssl
import threading
import unittest

from mfnf_coordinator_session import accept_worker
from mfnf_durable_session import execute_worker_session_message
from mfnf_durable_task_bridge import TASK_TYPE
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import pack_i4
from mfnf_worker_session import WorkerConfig, WorkerSession, recv_record, send_record


class CoordinatorTLSIntegrationTests(unittest.TestCase):
    def test_verified_worker_registration_and_result_exchange(self):
        required = ("MFNF_TLS_CERT", "MFNF_TLS_KEY", "MFNF_TLS_CA")
        if any(not os.environ.get(name) for name in required):
            self.skipTest("CI TLS certificate environment is not configured")

        secret = b"test-worker-secret-for-ci"
        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.minimum_version = ssl.TLSVersion.TLSv1_2
        server_context.load_cert_chain(os.environ["MFNF_TLS_CERT"], os.environ["MFNF_TLS_KEY"])
        envelope = TileEnvelope(
            session_id="tls-session", task_id="tls-tile-1",
            source_worker="coordinator", destination_worker="worker-tls-test",
            sequence=1, tensor_id="tls-tensor", tile_index=(0, 0, 0),
            dtype="int4", shape=(2, 2, 2),
            payload=pack_i4((1, 2, 3, 4, 5, 6, 7, 7)),
        )
        payload = envelope.encode()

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
                    "task_id": envelope.task_id,
                    "tile": {
                        "task_type": TASK_TYPE,
                        "payload_b64": base64.b64encode(payload).decode("ascii"),
                        "payload_sha256": hashlib.sha256(payload).hexdigest(),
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
            execute_worker_session_message(worker, task)
        finally:
            worker.close()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "coordinator TLS thread did not finish")
        if server_errors:
            raise server_errors[0]
        returned = server_result["result"]
        body = returned["result"]
        result_bytes = base64.b64decode(body["result_b64"], validate=True)
        self.assertEqual(server_result["worker_id"], "worker-tls-test")
        self.assertEqual(returned["kind"], "result")
        self.assertEqual(returned["task_id"], envelope.task_id)
        self.assertEqual(body["worker_id"], "worker-tls-test")
        self.assertEqual(body["result_sha256"], hashlib.sha256(result_bytes).hexdigest())


if __name__ == "__main__":
    unittest.main()
