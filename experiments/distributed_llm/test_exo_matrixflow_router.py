import socket
import threading
import unittest

from exo_matrixflow_router import bridge_stream, parse_service


class MatrixFlowExoRouterTests(unittest.TestCase):
    def test_named_service_requires_loopback_endpoint(self):
        self.assertEqual(parse_service("zenoh=127.0.0.1:7447"), ("zenoh", ("127.0.0.1", 7447)))
        self.assertEqual(parse_service("zenoh=[::1]:7447"), ("zenoh", ("::1", 7447)))
        with self.assertRaises(ValueError):
            parse_service("zenoh=0.0.0.0:7447")
        with self.assertRaises(ValueError):
            parse_service("zenoh=127.0.0.1:0")

    def test_bidirectional_stream_preserves_half_close(self):
        client, left = socket.socketpair()
        right, server = socket.socketpair()
        finished = threading.Event()
        errors = []

        def run():
            try:
                bridge_stream(left, right)
            except Exception as exc:
                errors.append(exc)
            finally:
                finished.set()

        thread = threading.Thread(target=run)
        thread.start()
        # The bridge forwards bytes independently in both directions.
        client.sendall(b"worker-to-router")
        self.assertEqual(server.recv(64), b"worker-to-router")
        server.sendall(b"router-to-worker")
        self.assertEqual(client.recv(64), b"router-to-worker")
        client.shutdown(socket.SHUT_WR)
        server.shutdown(socket.SHUT_WR)
        thread.join(3)
        self.assertTrue(finished.is_set())
        self.assertFalse(errors)


if __name__ == "__main__":
    unittest.main()
