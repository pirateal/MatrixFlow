#!/usr/bin/env python3
"""Packet-switch and worker-handshake unit tests without TUN privileges."""
import ipaddress
import json
import socket
import struct
import threading
import time
import unittest

from tun_mux_overlay import (
    MTU, OverlayController, OverlayRouter, await_worker_welcome, recv_ip_packet,
    recv_ip_packet_or_shutdown, validate_ipv4, wait_for_generation_drain,
    wait_for_generation_ready,
)


def make_ipv4(source, destination, payload=b"test-payload", protocol=6):
    packet_length = 20 + len(payload)
    header = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, packet_length, 0x1234, 0, 64, protocol, 0,
        ipaddress.IPv4Address(source).packed,
        ipaddress.IPv4Address(destination).packed,
    )
    return header + payload


class FakeFrameSocket:
    def __init__(self, messages):
        self.buffer = bytearray()
        for message in messages:
            payload = json.dumps(message, separators=(",", ":")).encode()
            self.buffer.extend(struct.pack("!I", len(payload)))
            self.buffer.extend(payload)

    def recv(self, size):
        if not self.buffer:
            return b""
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result


class ControllerHandlerLifecycleTests(unittest.TestCase):
    def test_worker_failure_does_not_release_other_handlers_before_drain(self):
        done = threading.Event()
        drained = threading.Event()
        failure = threading.Event()
        result = []
        thread = threading.Thread(
            target=lambda: result.append(
                wait_for_generation_drain(done, drained, poll_interval=0.01)
            )
        )
        thread.start()
        # A MuxTunnel failure is a controller wake-up only. The handler must
        # retain its socket until the supervisor explicitly completes drain.
        failure.set()
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())
        self.assertEqual(result, [])
        drained.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ["generation_drained"])

    def test_final_controller_shutdown_releases_handler(self):
        done = threading.Event()
        drained = threading.Event()
        result = []
        thread = threading.Thread(
            target=lambda: result.append(
                wait_for_generation_drain(done, drained, poll_interval=0.01)
            )
        )
        thread.start()
        done.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ["controller_closed"])


class GenerationOpenReadinessTests(unittest.TestCase):
    def test_current_generation_open_waits_for_ready(self):
        from overlay_generation import OverlayGenerationFence
        fence = OverlayGenerationFence(("worker-01",))
        snapshot = fence.snapshot()
        result = []
        thread = threading.Thread(target=lambda: result.append(
            wait_for_generation_ready(
                fence, snapshot.generation, snapshot.epoch,
                timeout=1.0, poll_interval=0.001,
            )
        ))
        thread.start()
        time.sleep(0.02)
        self.assertTrue(fence.admit(
            "worker-01", snapshot.generation, snapshot.epoch
        ))
        self.assertTrue(fence.mark_ready(
            snapshot.generation, snapshot.epoch
        ))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result[0].state, "READY")

    def test_stale_generation_open_is_rejected_without_waiting(self):
        from overlay_generation import OverlayGenerationFence
        fence = OverlayGenerationFence(("worker-01",))
        snapshot = fence.snapshot()
        with self.assertRaises(PermissionError):
            wait_for_generation_ready(
                fence, snapshot.generation - 1, snapshot.epoch,
                timeout=1.0,
            )

    def test_worker01_completion_open_is_allowed_after_peer_degrades_generation(self):
        from overlay_generation import OverlayGenerationFence
        workers = ("worker-01", "worker-02", "worker-03", "worker-04")
        fence = OverlayGenerationFence(workers)
        snapshot = fence.snapshot()
        for worker in workers:
            self.assertTrue(fence.admit(worker, snapshot.generation, snapshot.epoch))
        self.assertTrue(fence.mark_ready(snapshot.generation, snapshot.epoch))
        self.assertTrue(fence.degrade(
            snapshot.generation, snapshot.epoch, "worker-04 transport closed"
        ))

        controller = OverlayController.__new__(OverlayController)
        controller.generation_fence = fence
        controller.router = OverlayRouter()
        digest = "a" * 64
        report = {
            "image_sha256": digest,
            "reference_sha256": digest,
            "workers": list(workers),
            "total_pixels": 7680 * 4320,
            "tiles": {
                worker: {"sha256": (str(index) * 64)[:64]}
                for index, worker in enumerate(workers, start=1)
            },
        }
        try:
            stream = controller._handle_generation_open(
                "worker-01", {
                    "kind": "mandelbrot_complete", "node_id": "worker-01",
                    "status": "done", "detail": "", "report": report,
                }, snapshot.generation, snapshot.epoch,
            )
            stream.sendall(b"ACK")
            stream.close()
            self.assertTrue(controller.router.mandelbrot_done.wait(1))
            self.assertEqual(
                controller.router.mandelbrot_completion["report"]["image_sha256"],
                digest,
            )
        finally:
            controller.router.close()

    def test_degraded_generation_rejects_non_completion_and_other_workers(self):
        from overlay_generation import OverlayGenerationFence
        workers = ("worker-01", "worker-02", "worker-03", "worker-04")
        fence = OverlayGenerationFence(workers)
        snapshot = fence.snapshot()
        for worker in workers:
            self.assertTrue(fence.admit(worker, snapshot.generation, snapshot.epoch))
        self.assertTrue(fence.mark_ready(snapshot.generation, snapshot.epoch))
        self.assertTrue(fence.degrade(
            snapshot.generation, snapshot.epoch, "worker-04 transport closed"
        ))
        controller = OverlayController.__new__(OverlayController)
        controller.generation_fence = fence
        controller.router = OverlayRouter()
        try:
            with self.assertRaises(PermissionError):
                controller._handle_generation_open(
                    "worker-01", {
                        "kind": "fabric_ready", "node_id": "worker-01",
                    }, snapshot.generation, snapshot.epoch,
                )
            with self.assertRaises(PermissionError):
                controller._handle_generation_open(
                    "worker-02", {
                        "kind": "mandelbrot_complete", "node_id": "worker-02",
                        "status": "done", "detail": "", "report": {},
                    }, snapshot.generation, snapshot.epoch,
                )
        finally:
            controller.router.close()


class WorkerShutdownTests(unittest.TestCase):
    def test_expected_mux_shutdown_turns_stream_eof_into_clean_exit(self):
        sender, receiver = socket.socketpair()
        sender.close()
        class ClosedMux:
            _closed = __import__("threading").Event()
        mux = ClosedMux()
        mux._closed.set()
        try:
            packet, closed = recv_ip_packet_or_shutdown(receiver, mux)
            self.assertIsNone(packet)
            self.assertTrue(closed)
        finally:
            receiver.close()

    def test_unexpected_stream_eof_remains_a_connection_error(self):
        sender, receiver = socket.socketpair()
        sender.close()
        class LiveMux:
            _closed = __import__("threading").Event()
        try:
            with self.assertRaises(ConnectionError):
                recv_ip_packet_or_shutdown(receiver, LiveMux(), shutdown_grace=0.01)
        finally:
            receiver.close()


class WorkerHandshakeTests(unittest.TestCase):
    def test_auth_pending_and_waiting_frames_are_ignored_until_welcome(self):
        stream = FakeFrameSocket([
            {"type": "auth_pending"},
            {"type": "waiting"},
            {"type": "waiting"},
            {"type": "welcome", "worker": "worker-03"},
        ])
        result = await_worker_welcome(stream, "worker-03")
        self.assertEqual(result, {"type": "welcome", "worker": "worker-03"})

    def test_wrong_worker_welcome_is_rejected(self):
        stream = FakeFrameSocket([
            {"type": "welcome", "worker": "worker-02"},
        ])
        with self.assertRaises(PermissionError):
            await_worker_welcome(stream, "worker-03")


class OverlayPacketRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = OverlayRouter()
        self.peer_sockets = {}
        for node_id in self.router.node_ips:
            peer, router_end = socket.socketpair()
            self.peer_sockets[node_id] = peer
            self.router.register_link(node_id, router_end, start_reader=False)

    def tearDown(self):
        self.router.close()
        for peer in self.peer_sockets.values():
            peer.close()

    def test_routes_packet_to_exact_virtual_ip(self):
        packet = make_ipv4("10.239.0.11", "10.239.0.13", b"source-01-to-03")
        self.assertTrue(self.router.route_packet("worker-01", packet))
        received = recv_ip_packet(self.peer_sockets["worker-03"])
        self.assertEqual(received, packet)
        self.assertEqual(self.router.stats()["total_packets"], 1)

    def test_reverse_direction_is_independent(self):
        outbound = make_ipv4("10.239.0.11", "10.239.0.12", b"alpha")
        inbound = make_ipv4("10.239.0.12", "10.239.0.11", b"bravo")
        self.router.route_packet("worker-01", outbound)
        self.router.route_packet("worker-02", inbound)
        self.assertEqual(recv_ip_packet(self.peer_sockets["worker-02"]), outbound)
        self.assertEqual(recv_ip_packet(self.peer_sockets["worker-01"]), inbound)

    def test_source_ip_spoofing_is_rejected(self):
        packet = make_ipv4("10.239.0.99", "10.239.0.12")
        with self.assertRaises(PermissionError):
            self.router.route_packet("worker-01", packet)

    def test_unregistered_destination_is_dropped(self):
        packet = make_ipv4("10.239.0.11", "10.239.0.99")
        self.assertFalse(self.router.route_packet("worker-01", packet))
        self.assertEqual(self.router.stats()["nodes"]["worker-01"]["dropped"], 1)

    def test_unsupported_ip_protocol_is_rejected(self):
        packet = make_ipv4("10.239.0.11", "10.239.0.12", protocol=47)
        with self.assertRaises(PermissionError):
            self.router.route_packet("worker-01", packet)

    def test_packet_over_mtu_is_rejected(self):
        packet = make_ipv4("10.239.0.11", "10.239.0.12", b"x" * (MTU - 19))
        self.assertGreater(len(packet), MTU)
        with self.assertRaises(ValueError):
            self.router.route_packet("worker-01", packet)

    def test_ipv6_frame_is_ignored_without_closing_stream(self):
        ipv6 = bytes([0x60]) + bytes(39)
        sender, receiver = socket.socketpair()
        try:
            sender.sendall(struct.pack("!H", len(ipv6)) + ipv6)
            self.assertIsNone(recv_ip_packet(receiver))
            packet = make_ipv4("10.239.0.11", "10.239.0.12", b"still-alive")
            sender.sendall(struct.pack("!H", len(packet)) + packet)
            self.assertEqual(recv_ip_packet(receiver), packet)
        finally:
            sender.close()
            receiver.close()

    def test_malformed_ipv4_length_is_rejected(self):
        packet = bytearray(make_ipv4("10.239.0.11", "10.239.0.12"))
        packet[3] += 1
        with self.assertRaises(ValueError):
            validate_ipv4(bytes(packet))

    def test_worker01_completion_report_releases_controller_wait(self):
        stream = self.router.handle_open("worker-01", {
            "kind": "slurm_complete", "node_id": "worker-01",
            "status": "done", "detail": "",
            "report": {"four_nodes_four_tasks_median_seconds": 1.25},
        })
        stream.sendall(b"ACK")
        stream.close()
        self.assertTrue(self.router.slurm_done.wait(1))
        self.assertEqual(self.router.slurm_completion["status"], "done")
        self.assertEqual(
            self.router.slurm_completion["report"]["four_nodes_four_tasks_median_seconds"],
            1.25,
        )

    def test_mandelbrot_start_control_is_restricted_to_worker01(self):
        stream = self.router.handle_open("worker-01", {
            "kind": "mandelbrot_start", "node_id": "worker-01",
        })
        stream.close()
        with self.assertRaises(PermissionError):
            self.router.handle_open("worker-02", {
                "kind": "mandelbrot_start", "node_id": "worker-02",
            })
        with self.assertRaises(PermissionError):
            self.router.handle_open("worker-01", {
                "kind": "mandelbrot_start", "node_id": "worker-02",
            })

    def test_worker01_mandelbrot_completion_requires_matching_image_digest(self):
        digest = "a" * 64
        workers = ["worker-01", "worker-02", "worker-03", "worker-04"]
        report = {
            "image_sha256": digest,
            "reference_sha256": digest,
            "workers": workers,
            "total_pixels": 7680 * 4320,
            "tiles": {
                node: {"sha256": (str(index) * 64)[:64], "pixels": 400}
                for index, node in enumerate(workers, start=1)
            },
        }
        stream = self.router.handle_open("worker-01", {
            "kind": "mandelbrot_complete", "node_id": "worker-01",
            "status": "done", "detail": "", "report": report,
        })
        stream.sendall(b"ACK")
        stream.close()
        self.assertTrue(self.router.mandelbrot_done.wait(1))
        self.assertEqual(self.router.mandelbrot_completion["status"], "done")
        self.assertEqual(
            self.router.mandelbrot_completion["report"]["image_sha256"], digest
        )

    def test_mandelbrot_completion_rejects_pixels_above_8k_square(self):
        digest = "a" * 64
        workers = ["worker-01", "worker-02", "worker-03", "worker-04"]
        report = {
            "image_sha256": digest,
            "reference_sha256": digest,
            "workers": workers,
            "total_pixels": 8192 * 8192 + 1,
            "tiles": {node: {"sha256": "c" * 64} for node in workers},
        }
        with self.assertRaises(ValueError):
            self.router.handle_open("worker-01", {
                "kind": "mandelbrot_complete", "node_id": "worker-01",
                "status": "done", "detail": "", "report": report,
            })

    def test_mandelbrot_completion_rejects_wrong_worker_or_digest(self):
        with self.assertRaises(PermissionError):
            self.router.handle_open("worker-02", {
                "kind": "mandelbrot_complete", "node_id": "worker-02",
                "status": "done", "detail": "", "report": {},
            })
        workers = ["worker-01", "worker-02", "worker-03", "worker-04"]
        report = {
            "image_sha256": "a" * 64,
            "reference_sha256": "b" * 64,
            "workers": workers,
            "total_pixels": 1600,
            "tiles": {node: {"sha256": "c" * 64} for node in workers},
        }
        with self.assertRaises(ValueError):
            self.router.handle_open("worker-01", {
                "kind": "mandelbrot_complete", "node_id": "worker-01",
                "status": "done", "detail": "", "report": report,
            })

    def test_non_controller_worker_cannot_report_slurm_completion(self):
        with self.assertRaises(PermissionError):
            self.router.handle_open("worker-02", {
                "kind": "slurm_complete", "node_id": "worker-02",
                "status": "done", "detail": "", "report": {},
            })


if __name__ == "__main__":
    unittest.main(verbosity=2)
