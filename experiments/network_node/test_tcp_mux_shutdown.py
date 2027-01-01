import socket
import unittest

from tcp_mux import MuxTunnel


class MuxShutdownTests(unittest.TestCase):
    def test_shutdown_ack_survives_simultaneous_close_and_inflight_ping(self):
        left, right = socket.socketpair()
        controller = MuxTunnel(left, heartbeat_interval=60)
        worker = MuxTunnel(right, heartbeat_interval=60)
        try:
            # Model the race where both peers have begun closing and a PING
            # arrives just before the SHUTDOWN frame.
            controller._closing.set()
            worker._send({"t": "PING", "id": 0, "ts": 1})
            worker._closing.set()

            controller.close(graceful=True, shutdown_timeout=2.0)
            self.assertTrue(controller._shutdown_ack.is_set())
        finally:
            controller.close()
            worker.close()


if __name__ == "__main__":
    unittest.main()
