import socket
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO

from reverse_tcp_bridge import BridgeController
from tcp_mux import MuxTunnel


class _FakeMux:
    def __init__(self, owner):
        self.owner = owner
        self.controller_done_during_close = None

    def close(self, graceful=False, shutdown_timeout=1.0):
        self.controller_done_during_close = self.owner.done.is_set()


class _FakeServer:
    def __init__(self, owner):
        self.owner = owner

    def shutdown(self):
        if not self.owner.done.is_set():
            raise AssertionError("server shutdown began before handlers were released")

    def server_close(self):
        if not self.owner.done.is_set():
            raise AssertionError("server close began before handlers were released")


class MuxShutdownTests(unittest.TestCase):
    def test_controller_releases_handlers_after_mux_shutdown(self):
        controller = object.__new__(BridgeController)
        controller.closed = False
        controller.done = threading.Event()
        controller.lock = threading.RLock()
        mux = _FakeMux(controller)
        controller.muxes = {"worker-1": mux}
        controller.server = _FakeServer(controller)

        controller.close()

        self.assertFalse(mux.controller_done_during_close)
        self.assertTrue(controller.done.is_set())

    def test_expected_peer_close_during_shutdown_is_not_reported_as_read_error(self):
        left, right = socket.socketpair()
        mux = MuxTunnel(left, heartbeat_interval=60)
        output = StringIO()
        try:
            mux._closing.set()
            with redirect_stdout(output):
                right.close()
                self.assertTrue(mux._closed.wait(2))
            self.assertIn("MUX_PEER_CLOSED_DURING_SHUTDOWN", output.getvalue())
            self.assertNotIn("MUX_READ_ERROR", output.getvalue())
        finally:
            mux.close()
            right.close()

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
