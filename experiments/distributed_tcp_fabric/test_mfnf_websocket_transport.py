"""Loopback verification for the MFNF WebSocket byte-stream adapter."""
import os
import socket
import ssl
import threading
import unittest

from mfnf_websocket_transport import accept_websocket, connect_websocket
from mfnf_worker_session import recv_record, send_record


class WebSocketTransportTests(unittest.TestCase):
    def test_verified_wss_round_trip_preserves_framed_records(self):
        required = ("MFNF_TLS_CERT", "MFNF_TLS_KEY", "MFNF_TLS_CA")
        if any(not os.environ.get(name) for name in required):
            self.skipTest("CI TLS certificate environment is not configured")

        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.load_cert_chain(
            os.environ["MFNF_TLS_CERT"], os.environ["MFNF_TLS_KEY"]
        )
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        errors = []
        received = {}

        def serve():
            raw = None
            stream = None
            try:
                raw, _ = listener.accept()
                tls = server_context.wrap_socket(raw, server_side=True)
                stream = accept_websocket(tls)
                received["request"] = recv_record(stream)
                send_record(stream, {
                    "kind": "echo",
                    "payload": received["request"]["payload"],
                })
            except Exception as exc:
                errors.append(exc)
            finally:
                if stream is not None:
                    stream.close()
                elif raw is not None:
                    raw.close()
                listener.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        client = connect_websocket(f"wss://localhost:{port}", ca_file=os.environ["MFNF_TLS_CA"])
        payload = "MatrixFlow-" + ("0123456789abcdef" * 2048)
        try:
            send_record(client, {"kind": "probe", "payload": payload})
            reply = recv_record(client)
        finally:
            client.close()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "WebSocket server did not finish")
        if errors:
            raise errors[0]
        self.assertEqual(received["request"]["kind"], "probe")
        self.assertEqual(reply, {"kind": "echo", "payload": payload})


if __name__ == "__main__":
    unittest.main()
