#!/usr/bin/env python3
"""Four-worker IPv4 overlay over authenticated outbound MatrixFlow MuxTunnel links.

This is a restricted L3 packet switch for one fixed virtual subnet. It does
not forward the host's default route or arbitrary internet traffic.
"""
import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import select
import socket
import socketserver
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tcp_mux import MuxTunnel
from overlay_generation import OverlayGenerationFence
from routed_device import MatrixFlowRoutedDevice
from virtual_port_map import VirtualPortRegistry
from secure_tls_stream import TLSByteStream, certificate_sha256
from dual_ic import Server as DualICServer, Client as DualICClient, transform as dual_ic_transform
from ingress_watchdog import read_ready_state
from mandelbrot_overlay import MandelbrotTileServer, run_distributed_mandelbrot
from fp4_distributed_overlay import FP4ShardServer, run_distributed_fp4
from lattice_distributed_overlay import LatticeShardServer, run_distributed_lattice
from reverse_tcp_bridge import (
    accept_websocket,
    connect_websocket_retry,
    find_rendezvous,
    publish_rendezvous,
    recv_frame,
    send_frame,
    token_proof,
    verify_worker_github_token,
)

MTU = 1400
SERVICE_PORT = 24000
ISSUE_NUMBER = 526
DIRECT_TILE_PORT = 24002
DIRECT_FP4_PORT = 24003
DIRECT_LATTICE_PORT = 24004
NODE_IPS = {
    "worker-01": "10.239.0.11",
    "worker-02": "10.239.0.12",
    "worker-03": "10.239.0.13",
    "worker-04": "10.239.0.14",
}
# Keep the default packet fabric tightly bounded. The distributed-LLM pilot may
# raise these limits explicitly for its single, short-lived authenticated run.
def _quota(name, default, ceiling):
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"invalid overlay quota: {name}")
    if value < default or value > ceiling:
        raise ValueError(f"overlay quota {name} must be between {default} and {ceiling}")
    return value


MAX_TOTAL_PACKETS = _quota("MATRIXFLOW_OVERLAY_MAX_TOTAL_PACKETS", 200_000, 40_000_000)
MAX_TOTAL_BYTES = _quota("MATRIXFLOW_OVERLAY_MAX_TOTAL_BYTES", 256 * 1024 * 1024, 48 * 1024**3)
MAX_NODE_PACKETS = _quota("MATRIXFLOW_OVERLAY_MAX_NODE_PACKETS", 80_000, 32_000_000)
MAX_NODE_BYTES = _quota("MATRIXFLOW_OVERLAY_MAX_NODE_BYTES", 64 * 1024 * 1024, 40 * 1024**3)


def recv_exact(sock, size):
    parts = []
    while size:
        data = sock.recv(size)
        if not data:
            raise ConnectionError("overlay stream closed")
        parts.append(data)
        size -= len(data)
    return b"".join(parts)


def send_ip_packet(sock, packet, lock=None):
    if not packet:
        raise ValueError("empty IP packet")
    # The first prototype is deliberately IPv4-only. Linux may emit IPv6
    # control traffic (for example link-local neighbour discovery) on a TUN
    # interface; discard it without taking down the worker's overlay link.
    if packet[0] >> 4 == 6:
        return False
    if len(packet) > MTU:
        raise ValueError("IP packet exceeds overlay MTU")
    if packet[0] >> 4 != 4:
        raise ValueError("unsupported IP version")
    frame = struct.pack("!H", len(packet)) + packet
    if lock is None:
        sock.sendall(frame)
    else:
        with lock:
            sock.sendall(frame)


def recv_ip_packet(sock):
    size = struct.unpack("!H", recv_exact(sock, 2))[0]
    if size < 20 or size > MTU:
        raise ValueError("invalid framed IPv4 packet length")
    packet = recv_exact(sock, size)
    # Ignore IPv6 frames while keeping the framed stream synchronized.
    if packet[0] >> 4 == 6:
        return None
    validate_ipv4(packet)
    return packet

def recv_ip_packet_or_shutdown(sock, mux, shutdown_grace=1.0):
    """Return (packet, closed); distinguish orderly mux teardown from link loss."""
    try:
        return recv_ip_packet(sock), False
    except ConnectionError:
        if mux._closed.wait(shutdown_grace):
            return None, True
        raise


def validate_ipv4(packet):
    if len(packet) < 20 or packet[0] >> 4 != 4:
        raise ValueError("only IPv4 packets are accepted")
    header_length = (packet[0] & 0x0F) * 4
    if header_length < 20 or header_length > len(packet):
        raise ValueError("invalid IPv4 header length")
    total_length = struct.unpack("!H", packet[2:4])[0]
    if total_length != len(packet) or total_length > MTU:
        raise ValueError("IPv4 total length does not match packet frame")
    protocol = packet[9]
    if protocol not in (1, 6, 17):
        raise PermissionError("only ICMP, TCP, and UDP are allowed")
    source = str(ipaddress.IPv4Address(packet[12:16]))
    destination = str(ipaddress.IPv4Address(packet[16:20]))
    return source, destination


class OverlayRouter:
    """Fixed-address packet switch with per-node and global resource limits."""

    def __init__(self, node_ips=None, route_authorizer=None):
        self.node_ips = dict(node_ips or NODE_IPS)
        self.route_authorizer = route_authorizer
        self.ip_nodes = {address: node for node, address in self.node_ips.items()}
        if len(self.ip_nodes) != len(self.node_ips):
            raise ValueError("virtual IP addresses must be unique")
        for address in self.node_ips.values():
            ipaddress.IPv4Address(address)
        self.links = {}
        self.lock = threading.RLock()
        self.total_packets = 0
        self.total_bytes = 0
        self.node_stats = {
            node: {"packets": 0, "bytes": 0, "dropped": 0}
            for node in self.node_ips
        }
        self.links_ready = threading.Event()
        self.reports = {}
        self.reports_ready = threading.Event()
        self.slurm_done = threading.Event()
        self.slurm_completion = None
        self.mandelbrot_done = threading.Event()
        self.mandelbrot_completion = None
        self.fp4_done = threading.Event()
        self.fp4_completion = None
        self.lattice_done = threading.Event()
        self.lattice_completion = None
        self.closed = False

    def register_link(self, node_id, stream_socket, start_reader=True):
        if node_id not in self.node_ips:
            raise PermissionError("worker is not in the virtual-address registry")
        with self.lock:
            if node_id in self.links:
                raise PermissionError("worker already has an overlay link")
            link = {"socket": stream_socket, "send_lock": threading.Lock()}
            self.links[node_id] = link
            if len(self.links) == len(self.node_ips):
                self.links_ready.set()
        if start_reader:
            threading.Thread(
                target=self._read_link, args=(node_id, link),
                name=f"tun-rx-{node_id}", daemon=True
            ).start()
        print(json.dumps({"event": "tun_link_registered", "worker": node_id,
                          "virtual_ip": self.node_ips[node_id]}), flush=True)
        return link

    def _read_link(self, node_id, link):
        try:
            while not self.closed:
                packet = recv_ip_packet(link["socket"])
                if packet is None:
                    continue
                self.route_packet(node_id, packet)
        except (OSError, ValueError, ConnectionError, PermissionError) as exc:
            if not self.closed:
                print(json.dumps({"event": "tun_link_error", "worker": node_id,
                                  "error": type(exc).__name__,
                                  "detail": str(exc)[:180]}), flush=True)
        finally:
            try:
                link["socket"].close()
            except OSError:
                pass

    def route_packet(self, source_node, packet):
        source_ip, destination_ip = validate_ipv4(packet)
        if source_ip != self.node_ips[source_node]:
            with self.lock:
                self.node_stats[source_node]["dropped"] += 1
            raise PermissionError(
                f"source spoofing rejected: {source_ip} is not {self.node_ips[source_node]}"
            )
        target_node = self.ip_nodes.get(destination_ip)
        if target_node is None or target_node == source_node:
            with self.lock:
                self.node_stats[source_node]["dropped"] += 1
            return False
        if self.route_authorizer is not None:
            route = self.route_authorizer(source_node, destination_ip)
            if route.get("destination_worker") != target_node:
                raise PermissionError("shared routed-device registry rejected destination")

        with self.lock:
            if self.closed:
                raise ConnectionError("overlay router is closed")
            stats = self.node_stats[source_node]
            if self.total_packets >= MAX_TOTAL_PACKETS or self.total_bytes + len(packet) > MAX_TOTAL_BYTES:
                raise RuntimeError("global overlay traffic quota exceeded")
            if stats["packets"] >= MAX_NODE_PACKETS or stats["bytes"] + len(packet) > MAX_NODE_BYTES:
                raise RuntimeError(f"overlay traffic quota exceeded for {source_node}")
            target = self.links.get(target_node)
            if target is None:
                stats["dropped"] += 1
                return False
            self.total_packets += 1
            self.total_bytes += len(packet)
            stats["packets"] += 1
            stats["bytes"] += len(packet)

        send_ip_packet(target["socket"], packet, target["send_lock"])
        return True

    def handle_open(self, source_node, metadata):
        if not isinstance(metadata, dict):
            raise TypeError("overlay OPEN metadata must be an object")
        kind = metadata.get("kind")
        if kind == "tun_link":
            expected = {
                "kind": "tun_link",
                "node_id": source_node,
                "virtual_ip": self.node_ips[source_node],
                "mtu": MTU,
            }
            if metadata != expected:
                raise PermissionError("TUN link metadata does not match worker registry")
            mux_end, router_end = socket.socketpair()
            try:
                self.register_link(source_node, router_end)
            except Exception:
                mux_end.close()
                router_end.close()
                raise
            return mux_end

        if kind == "test_report":
            if metadata.get("node_id") != source_node:
                raise PermissionError("report worker identity mismatch")
            results = metadata.get("results")
            expected_peers = set(self.node_ips) - {source_node}
            if not isinstance(results, list) or len(results) != len(expected_peers):
                raise ValueError("worker must report one TCP test for each peer")
            seen = set()
            for item in results:
                if not isinstance(item, dict):
                    raise ValueError("malformed peer result")
                peer = item.get("peer")
                digest = item.get("sha256")
                count = item.get("bytes")
                if peer not in expected_peers or peer in seen:
                    raise ValueError("duplicate or unexpected peer result")
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError("invalid peer result digest")
                if type(count) is not int or count <= 0 or count > 1 << 20:
                    raise ValueError("invalid peer result byte count")
                seen.add(peer)
            with self.lock:
                if source_node in self.reports:
                    raise PermissionError("duplicate worker report")
                self.reports[source_node] = results
                if len(self.reports) == len(self.node_ips):
                    self.reports_ready.set()
            print(json.dumps({"event": "worker_report", "worker": source_node,
                              "peer_tests": len(results)}), flush=True)
            mux_end, closed_end = socket.socketpair()
            closed_end.close()
            return mux_end

        if kind == "lattice_start":
            if source_node != "worker-01" or metadata != {
                    "kind": "lattice_start", "node_id": "worker-01"}:
                raise PermissionError("lattice start is restricted to worker-01")
            mux_end, closed_end = socket.socketpair()
            closed_end.close()
            print("LATTICE_START_BARRIER_ACCEPTED worker-01", flush=True)
            return mux_end

        if kind == "lattice_complete":
            if source_node != "worker-01" or metadata.get("node_id") != source_node:
                raise PermissionError("only worker-01 may report lattice completion")
            status = metadata.get("status")
            detail = metadata.get("detail", "")
            report = metadata.get("report")
            if status not in ("done", "failed"):
                raise ValueError("invalid lattice completion status")
            if not isinstance(detail, str) or len(detail) > 1200:
                raise ValueError("invalid lattice completion detail")
            if status == "done":
                if (not isinstance(report, dict) or
                        report.get("schema") != "matrixflow-distributed-lattice-v1" or
                        report.get("request_count") != 256 or
                        report.get("remote_pair_rpc_count") != 768 or
                        report.get("mux_streams_opened") != 3 or
                        report.get("unique_outputs") != 256 or
                        report.get("all_exact") is not True):
                    raise ValueError("lattice report is incomplete or not exact")
                for field in ("request_bytes", "response_bytes", "wire_bytes_total"):
                    if type(report.get(field)) is not int or report[field] < 0:
                        raise ValueError("lattice byte accounting is invalid")
                if report["wire_bytes_total"] != report["request_bytes"] + report["response_bytes"]:
                    raise ValueError("lattice wire-byte totals do not reconcile")
            if report is not None and (
                not isinstance(report, dict) or
                len(json.dumps(report, sort_keys=True)) > 8192
            ):
                raise ValueError("lattice report summary is invalid or too large")
            completion = {"worker": source_node, "status": status,
                          "detail": detail, "report": report}
            with self.lock:
                if self.lattice_completion is not None:
                    raise PermissionError("lattice completion was already reported")
                self.lattice_completion = completion
            print("LATTICE_COMPLETION_RECEIVED " +
                  json.dumps(completion, sort_keys=True), flush=True)
            mux_end, ack_end = socket.socketpair()

            def confirm_lattice_completion():
                try:
                    ack_end.settimeout(10)
                    if ack_end.recv(16) != b"ACK":
                        raise PermissionError("lattice completion acknowledgement is invalid")
                    self.lattice_done.set()
                    print("LATTICE_COMPLETION_ACKED " + source_node, flush=True)
                except (OSError, ConnectionError, PermissionError) as exc:
                    print("LATTICE_COMPLETION_ACK_ERROR " +
                          type(exc).__name__ + " " + str(exc)[:160], flush=True)
                finally:
                    ack_end.close()

            threading.Thread(target=confirm_lattice_completion, daemon=True).start()
            return mux_end

        if kind == "mandelbrot_start":
            if source_node != "worker-01" or metadata != {
                    "kind": "mandelbrot_start", "node_id": "worker-01"}:
                raise PermissionError("Mandelbrot start is restricted to worker-01")
            mux_end, closed_end = socket.socketpair()
            closed_end.close()
            print("MANDELBROT_START_BARRIER_ACCEPTED worker-01", flush=True)
            return mux_end

        if kind == "mandelbrot_complete":
            if source_node != "worker-01" or metadata.get("node_id") != source_node:
                raise PermissionError("only worker-01 may report Mandelbrot completion")
            status = metadata.get("status")
            detail = metadata.get("detail", "")
            report = metadata.get("report")
            if status not in ("done", "failed"):
                raise ValueError("invalid Mandelbrot completion status")
            if not isinstance(detail, str) or len(detail) > 1200:
                raise ValueError("invalid Mandelbrot completion detail")
            if status == "done":
                if not isinstance(report, dict):
                    raise ValueError("successful Mandelbrot completion requires a report")
                digest = report.get("image_sha256")
                reference = report.get("reference_sha256")
                workers = report.get("workers")
                tiles = report.get("tiles")
                pixels = report.get("total_pixels")
                if (not isinstance(digest, str) or len(digest) != 64 or digest != reference or
                        type(pixels) is not int or pixels <= 0 or pixels > (8192 * 8192) or
                        not isinstance(workers, list) or set(workers) != set(self.node_ips) or
                        not isinstance(tiles, dict) or set(tiles) != set(self.node_ips)):
                    raise ValueError("Mandelbrot result failed coordinator validation")
                if any(not isinstance(tile, dict) or
                       not isinstance(tile.get("sha256"), str) or len(tile["sha256"]) != 64
                       for tile in tiles.values()):
                    raise ValueError("Mandelbrot tile digest metadata is invalid")
            if report is not None and (
                not isinstance(report, dict) or
                len(json.dumps(report, sort_keys=True)) > 8192
            ):
                raise ValueError("Mandelbrot report is invalid or too large")
            completion = {"worker": source_node, "status": status,
                          "detail": detail, "report": report}
            with self.lock:
                if self.mandelbrot_completion is not None:
                    raise PermissionError("Mandelbrot completion was already reported")
                self.mandelbrot_completion = completion
            print("MANDELBROT_COMPLETION_RECEIVED " +
                  json.dumps(completion, sort_keys=True), flush=True)
            mux_end, ack_end = socket.socketpair()

            def confirm_mandelbrot_completion():
                try:
                    ack_end.settimeout(10)
                    if ack_end.recv(16) != b"ACK":
                        raise PermissionError("Mandelbrot completion acknowledgement is invalid")
                    self.mandelbrot_done.set()
                    print("MANDELBROT_COMPLETION_ACKED " + source_node, flush=True)
                except (OSError, ConnectionError, PermissionError) as exc:
                    print("MANDELBROT_COMPLETION_ACK_ERROR " +
                          type(exc).__name__ + " " + str(exc)[:160], flush=True)
                finally:
                    ack_end.close()

            threading.Thread(target=confirm_mandelbrot_completion, daemon=True).start()
            return mux_end


        if kind == "fp4_start":
            if source_node != "worker-01" or metadata != {
                    "kind": "fp4_start", "node_id": "worker-01"}:
                raise PermissionError("FP4 start is restricted to worker-01")
            mux_end, closed_end = socket.socketpair()
            closed_end.close()
            print("FP4_START_BARRIER_ACCEPTED worker-01", flush=True)
            return mux_end

        if kind == "fp4_complete":
            if source_node != "worker-01" or metadata.get("node_id") != source_node:
                raise PermissionError("only worker-01 may report FP4 completion")
            status = metadata.get("status")
            detail = metadata.get("detail", "")
            report = metadata.get("report")
            if status not in ("done", "failed"):
                raise ValueError("invalid FP4 completion status")
            if not isinstance(detail, str) or len(detail) > 1200:
                raise ValueError("invalid FP4 completion detail")
            if status == "done":
                if not isinstance(report, dict) or report.get("schema") != "matrixflow-distributed-fp4-v2":
                    raise ValueError("successful FP4 completion requires a schema-v2 report")
                cases = report.get("cases")
                work_scales = report.get("work_scales")
                expected_scales = [1, 4, 16]
                expected_working_sets = (4096, 16384, 65536, 262144, 1048576, 4194304)
                if (report.get("case_count") != 108 or
                        report.get("all_hashes_match") is not True or
                        work_scales != expected_scales or
                        not isinstance(cases, list) or len(cases) != 108):
                    raise ValueError("FP4 benchmark matrix is incomplete or not hash-verified")
                seen = set()
                for item in cases:
                    if not isinstance(item, dict) or item.get("status") != "PASS":
                        raise ValueError("FP4 case did not pass")
                    mode = item.get("mode")
                    working_set = item.get("working_set_bytes")
                    requested_scale = item.get("requested_work_scale")
                    effective_scale = item.get("effective_work_scale")
                    work_operations = item.get("work_operations")
                    worker_count = item.get("worker_count")
                    digest = item.get("sha256")
                    reference = item.get("reference_sha256")
                    valid_digest = lambda value: (
                        isinstance(value, str) and len(value) == 64 and
                        all(char in "0123456789abcdef" for char in value)
                    )
                    if (mode not in ("lut2", "alu4") or
                            working_set not in expected_working_sets or
                            requested_scale not in expected_scales or
                            type(effective_scale) not in (int, float) or
                            not 0 < effective_scale <= requested_scale or
                            type(work_operations) is not int or
                            not 1 <= work_operations <= 4294967296 or
                            worker_count not in (1, 2, 4) or
                            not valid_digest(digest) or not valid_digest(reference) or
                            digest != reference):
                        raise ValueError("FP4 case metadata or output digest is invalid")
                    key = (mode, working_set, requested_scale, worker_count)
                    if key in seen:
                        raise ValueError("duplicate FP4 benchmark case")
                    seen.add(key)
                expected_cases = {
                    (mode, size, scale, count)
                    for mode in ("lut2", "alu4")
                    for size in expected_working_sets
                    for scale in expected_scales
                    for count in (1, 2, 4)
                }
                if seen != expected_cases:
                    raise ValueError("FP4 benchmark matrix does not cover every mode/size/scale/worker count")
            if report is not None and (
                not isinstance(report, dict) or
                len(json.dumps(report, sort_keys=True)) > 65536
            ):
                raise ValueError("FP4 report summary is invalid or too large")
            completion = {"worker": source_node, "status": status,
                          "detail": detail, "report": report}
            with self.lock:
                if self.fp4_completion is not None:
                    raise PermissionError("FP4 completion was already reported")
                self.fp4_completion = completion
            print("FP4_COMPLETION_RECEIVED " +
                  json.dumps(completion, sort_keys=True), flush=True)
            mux_end, ack_end = socket.socketpair()

            def confirm_fp4_completion():
                try:
                    ack_end.settimeout(10)
                    if ack_end.recv(16) != b"ACK":
                        raise PermissionError("FP4 completion acknowledgement is invalid")
                    self.fp4_done.set()
                    print("FP4_COMPLETION_ACKED " + source_node, flush=True)
                except (OSError, ConnectionError, PermissionError) as exc:
                    print("FP4_COMPLETION_ACK_ERROR " +
                          type(exc).__name__ + " " + str(exc)[:160], flush=True)
                finally:
                    ack_end.close()

            threading.Thread(target=confirm_fp4_completion, daemon=True).start()
            return mux_end

        if kind == "slurm_complete":
            if source_node != "worker-01" or metadata.get("node_id") != source_node:
                raise PermissionError("only worker-01 may report Slurm completion")
            status = metadata.get("status")
            detail = metadata.get("detail", "")
            report = metadata.get("report")
            if status not in ("done", "failed"):
                raise ValueError("invalid Slurm completion status")
            if not isinstance(detail, str) or len(detail) > 1200:
                raise ValueError("invalid Slurm completion detail")
            if status == "done" and not isinstance(report, dict):
                raise ValueError("successful Slurm completion requires a benchmark report")
            if report is not None and (
                not isinstance(report, dict) or
                len(json.dumps(report, sort_keys=True)) > 8192
            ):
                raise ValueError("Slurm benchmark report is invalid or too large")
            completion = {"worker": source_node, "status": status,
                          "detail": detail, "report": report}
            with self.lock:
                if self.slurm_completion is not None:
                    raise PermissionError("Slurm completion was already reported")
                self.slurm_completion = completion
            print("SLURM_COMPLETION_RECEIVED " +
                  json.dumps(completion, sort_keys=True), flush=True)
            mux_end, ack_end = socket.socketpair()

            def confirm_completion():
                try:
                    ack_end.settimeout(10)
                    if ack_end.recv(16) != b"ACK":
                        raise PermissionError("Slurm completion acknowledgement is invalid")
                    self.slurm_done.set()
                    print("SLURM_COMPLETION_ACKED " + source_node, flush=True)
                except (OSError, ConnectionError, PermissionError) as exc:
                    print("SLURM_COMPLETION_ACK_ERROR " +
                          type(exc).__name__ + " " + str(exc)[:160], flush=True)
                finally:
                    ack_end.close()

            threading.Thread(target=confirm_completion, daemon=True).start()
            return mux_end

        raise PermissionError("overlay stream type is not allowlisted")

    def stats(self):
        with self.lock:
            return {
                "total_packets": self.total_packets,
                "total_bytes": self.total_bytes,
                "nodes": {key: dict(value) for key, value in self.node_stats.items()},
            }

    def close(self):
        self.closed = True
        with self.lock:
            links = list(self.links.values())
            self.links.clear()
        for link in links:
            try:
                link["socket"].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                link["socket"].close()
            except OSError:
                pass


class OverlayController:
    def __init__(self, repo, run_id, branch, head_sha, certfile, keyfile,
                 auth_validator=None, bind="127.0.0.1", port=8766):
        self.repo, self.run_id = repo, str(run_id)
        self.branch, self.head_sha = branch, head_sha
        if not certfile or not keyfile:
            raise ValueError("controller TLS certificate and private key are required")
        self.certfile, self.keyfile = certfile, keyfile
        self.auth_validator = auth_validator or verify_worker_github_token
        self.virtual_ports = VirtualPortRegistry(
            list(NODE_IPS),
            network="10.239.0.0/24",
            port_services={SERVICE_PORT: "overlay"},
            addresses=NODE_IPS,
        )
        self.routed_device = MatrixFlowRoutedDevice(
            list(NODE_IPS),
            {SERVICE_PORT: "overlay"},
            network="10.239.0.0/24",
            run_id=self.run_id,
            lease_seconds=3600,
            registry=self.virtual_ports,
        )
        self.route_sessions = {}
        self.router = OverlayRouter(
            node_ips=self.virtual_ports.addresses,
            route_authorizer=self.routed_device.resolve_worker,
        )
        self.generation_fence = OverlayGenerationFence(self.router.node_ips)
        self.pending = {}
        self.pending_keepalive_stop = {}
        self.muxes = {}
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.done = threading.Event()
        self.generation_failed = threading.Event()
        self.generation_failure = None
        self.generation_failure_workers = set()
        # Handler threads stay attached to their TLS sockets until the
        # supervisor has explicitly drained that generation. A single failed
        # worker must not make socketserver close every healthy peer session.
        self.generation_drained = threading.Event()
        self.closed = False
        self.connection_slots = threading.BoundedSemaphore(8)
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                if not owner.connection_slots.acquire(blocking=False):
                    self.request.close()
                    print(json.dumps({"event": "worker_connection_limit"}), flush=True)
                    return
                try:
                    owner.handle_worker(self.request)
                finally:
                    owner.connection_slots.release()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server((bind, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def port(self):
        return self.server.server_address[1]

    def start(self):
        self.thread.start()
        return self.port

    def handle_worker(self, connection):
        ws = None
        node_id = None
        try:
            connection.settimeout(10)
            raw_ws = accept_websocket(connection)
            ws = TLSByteStream(
                raw_ws, server_side=True, certfile=self.certfile, keyfile=self.keyfile
            )
            ws.settimeout(15)
            nonce = os.urandom(24).hex()
            generation = self.generation_fence.snapshot()
            generation_drained_event = self.generation_drained
            send_frame(ws, {"type": "challenge", "nonce": nonce,
                            "generation": generation.generation,
                            "epoch": generation.epoch})
            hello = recv_frame(ws)
            ws.settimeout(None)
            node_id = hello.get("node_id")
            if node_id not in self.router.node_ips:
                raise PermissionError("worker ID is not authorized")
            if hello.get("repo") != self.repo or str(hello.get("run_id")) != self.run_id:
                raise PermissionError("worker run identity mismatch")
            github_token = hello.get("github_token")
            expected = token_proof(github_token or "", nonce, node_id, self.run_id)
            if (hello.get("generation") != generation.generation or
                    hello.get("epoch") != generation.epoch):
                raise PermissionError("worker presented a stale overlay generation")
            if not hmac.compare_digest(hello.get("proof") or "", expected):
                raise PermissionError("worker proof-of-possession failed")
            # Tell the client that authentication is being checked. This is
            # a binary WebSocket frame, not an application stream.
            send_frame(ws, {"type": "auth_pending"})
            self.auth_validator(
                github_token, self.repo, self.run_id, node_id,
                self.branch, self.head_sha
            )

            keepalive_stop = threading.Event()
            with self.lock:
                if self.ready.is_set():
                    raise PermissionError("cluster is already in ready state")
                if not self.generation_fence.admit(
                        node_id, generation.generation, generation.epoch):
                    raise PermissionError("worker is not admissible in the current generation")
                session_id = (
                    str(generation.generation) + ":" + generation.epoch + ":" +
                    os.urandom(16).hex()
                )
                self.routed_device.register_authenticated_worker(
                    node_id, node_id, self.run_id, session_id
                )
                self.route_sessions[node_id] = session_id
                previous = self.pending.get(node_id)
                if previous is not None and previous is not ws:
                    old_stop = self.pending_keepalive_stop.get(node_id)
                    if old_stop is not None:
                        old_stop.set()
                    try:
                        previous.close()
                    except OSError:
                        pass
                    print(json.dumps({"event": "worker_session_replaced",
                                      "worker": node_id}), flush=True)
                self.pending[node_id] = ws
                self.pending_keepalive_stop[node_id] = keepalive_stop
                print(json.dumps({"event": "worker_authenticated",
                                  "worker": node_id,
                                  "authenticated": len(self.pending),
                                  "expected": len(self.router.node_ips)}), flush=True)

                if len(self.pending) == len(self.router.node_ips):
                    # Stop every pending-session heartbeat while holding the
                    # same lock used by heartbeat writers. No pending ping
                    # can race the transition to MuxTunnel readers.
                    for stop_event in self.pending_keepalive_stop.values():
                        stop_event.set()
                    self.pending_keepalive_stop.clear()
                    # Complete the raw control-plane welcome before
                    # starting MuxTunnel readers. Otherwise a reader can
                    # consume the welcome JSON as the first Mux frame.
                    for worker in sorted(self.router.node_ips):
                        send_frame(self.pending[worker],
                                   {"type": "welcome", "worker": worker})
                    for worker in sorted(self.router.node_ips):
                        self.muxes[worker] = MuxTunnel(
                            self.pending[worker],
                            on_open=lambda metadata, source=worker,
                                gen=generation.generation, ep=generation.epoch:
                                self._handle_generation_open(source, metadata, gen, ep),
                            stream_id_start=1,
                            on_failure=lambda exc, source=worker,
                                gen=generation.generation, ep=generation.epoch:
                                self._on_mux_failure(source, gen, ep, exc),
                        )
                    if not self.generation_fence.mark_ready(
                            generation.generation, generation.epoch):
                        raise RuntimeError("generation could not transition to READY")
                    self.ready.set()
                    print("ALL_WORKERS_READY", flush=True)

            if not self.ready.is_set():
                threading.Thread(
                    target=self._keep_pending_session_alive,
                    args=(node_id, ws, keepalive_stop,
                          generation.generation, generation.epoch),
                    name=f"overlay-wait-{node_id}", daemon=True
                ).start()
            if not self.ready.wait(240):
                raise TimeoutError("all four workers did not authenticate")
            # Do not return merely because another worker failed. Returning
            # would make socketserver close this handler's socket, creating
            # artificial MuxTunnel failures for every healthy worker and
            # falsely classifying one worker loss as a relay-wide outage.
            wait_for_generation_drain(self.done, generation_drained_event)

        except Exception as exc:
            print(json.dumps({"event": "worker_session_error", "worker": node_id,
                              "error": type(exc).__name__,
                              "detail": str(exc)[:200]}), flush=True)
            if ws is not None and not self.ready.is_set():
                ws.close()
            elif ws is None:
                try:
                    connection.close()
                except OSError:
                    pass
        finally:
            if node_id is not None and ws is not None:
                with self.lock:
                    if self.pending.get(node_id) is ws and not self.ready.is_set():
                        self.pending.pop(node_id, None)
                        stop_event = self.pending_keepalive_stop.pop(node_id, None)
                        if stop_event is not None:
                            stop_event.set()
                        session_id = self.route_sessions.pop(node_id, None)
                        if session_id is not None:
                            self.routed_device.unregister_worker(node_id, session_id)
                        self.generation_fence.release(
                            node_id, generation.generation, generation.epoch
                        )

    def _on_mux_failure(self, worker, generation, epoch, exc):
        """Fence a READY generation and count links lost in the same outage."""
        snapshot = self.generation_fence.snapshot()
        if (snapshot.generation == generation and snapshot.epoch == epoch and
                snapshot.state in ("READY", "DEGRADED")):
            with self.lock:
                self.generation_failure_workers.add(worker)
        if self.generation_fence.degrade(
                generation, epoch,
                f"{worker}: {type(exc).__name__}: {str(exc)[:120]}"):
            self.generation_failure = {
                "worker": worker, "generation": generation, "epoch": epoch,
                "error": type(exc).__name__, "detail": str(exc)[:160],
            }
            self.generation_failed.set()
            print(json.dumps({"event": "OVERLAY_GENERATION_DEGRADED",
                              **self.generation_failure}), flush=True)

    def _handle_generation_open(self, worker, metadata, generation, epoch):
        # A worker may finish the complete render after another peer's
        # transport has dropped. The generation is then DEGRADED, but the
        # still-authenticated worker-01 session must be able to deliver its
        # final result so the controller can distinguish a completed job
        # from a failed one. Keep this exception limited to completion
        # control messages; never reopen TUN/data-plane streams in DEGRADED.
        snapshot = self.generation_fence.snapshot()
        completion_kinds = {"mandelbrot_complete", "slurm_complete", "fp4_complete", "lattice_complete"}
        if (snapshot.generation == generation and snapshot.epoch == epoch and
                snapshot.state == "DEGRADED" and worker == "worker-01" and
                isinstance(metadata, dict) and
                metadata.get("kind") in completion_kinds):
            return self.router.handle_open(worker, metadata)
        wait_for_generation_ready(
            self.generation_fence, generation, epoch, timeout=5.0
        )

        if isinstance(metadata, dict) and metadata.get("kind") == "lattice_shard_proxy":
            if worker != "worker-01" or metadata != {
                "kind": "lattice_shard_proxy",
                "node_id": "worker-01",
                "target": metadata.get("target"),
                "generation": generation,
                "epoch": epoch,
            }:
                raise PermissionError("invalid lattice shard proxy request")
            target = metadata.get("target")
            if target not in ("worker-02", "worker-03", "worker-04"):
                raise PermissionError("lattice shard target is not an authorized peer")
            with self.lock:
                target_mux = self.muxes.get(target)
            if target_mux is None:
                raise ConnectionError("target worker Mux session is unavailable")
            target_stream = target_mux.open_stream({
                "kind": "lattice_shard_service",
                "node_id": target,
                "requester": "worker-01",
                "generation": generation,
                "epoch": epoch,
            }, timeout=25)
            print(json.dumps({
                "event": "LATTICE_AUTHENTICATED_MUX_PROXY_OPEN",
                "source": worker, "target": target, "generation": generation,
            }), flush=True)
            return target_stream
        if isinstance(metadata, dict) and metadata.get("kind") == "fp4_shard_proxy":
            if worker != "worker-01" or metadata != {
                "kind": "fp4_shard_proxy",
                "node_id": "worker-01",
                "target": metadata.get("target"),
                "generation": generation,
                "epoch": epoch,
            }:
                raise PermissionError("invalid FP4 shard proxy request")
            target = metadata.get("target")
            if target not in ("worker-02", "worker-03", "worker-04"):
                raise PermissionError("FP4 shard proxy target is not an authorized peer")
            with self.lock:
                target_mux = self.muxes.get(target)
            if target_mux is None:
                raise ConnectionError("target worker Mux session is unavailable")
            target_stream = target_mux.open_stream({
                "kind": "fp4_shard_service",
                "node_id": target,
                "requester": "worker-01",
                "generation": generation,
                "epoch": epoch,
            }, timeout=25)
            print(json.dumps({
                "event": "FP4_AUTHENTICATED_MUX_PROXY_OPEN",
                "source": worker,
                "target": target,
                "generation": generation,
            }), flush=True)
            return target_stream
        if isinstance(metadata, dict) and metadata.get("kind") == "mandelbrot_tile_proxy":
            if worker != "worker-01" or metadata != {
                "kind": "mandelbrot_tile_proxy",
                "node_id": "worker-01",
                "target": metadata.get("target"),
                "generation": generation,
                "epoch": epoch,
            }:
                raise PermissionError("invalid Mandelbrot tile proxy request")
            target = metadata.get("target")
            if target not in ("worker-02", "worker-03", "worker-04"):
                raise PermissionError("Mandelbrot tile proxy target is not an authorized peer")
            with self.lock:
                target_mux = self.muxes.get(target)
            if target_mux is None:
                raise ConnectionError("target worker Mux session is unavailable")
            target_stream = target_mux.open_stream({
                "kind": "mandelbrot_tile_service",
                "node_id": target,
                "requester": "worker-01",
                "generation": generation,
                "epoch": epoch,
            }, timeout=25)
            print(json.dumps({
                "event": "MANDELBROT_DIRECT_MUX_PROXY_OPEN",
                "source": worker,
                "target": target,
                "generation": generation,
            }), flush=True)
            return target_stream
        return self.router.handle_open(worker, metadata)

    def _keep_pending_session_alive(self, node_id, ws, stop_event,
                                    generation, epoch):
        while not stop_event.wait(8):
            with self.lock:
                if self.ready.is_set() or self.pending.get(node_id) is not ws:
                    return
                try:
                    # WSByteStream handles the matching pong transparently;
                    # no extra MuxTunnel bytes enter the receive stream.
                    ws.send_websocket_ping(b"matrixflow-auth-pending")
                except (OSError, ConnectionError) as exc:
                    if self.pending.get(node_id) is ws:
                        self.pending.pop(node_id, None)
                        self.pending_keepalive_stop.pop(node_id, None)
                        self.generation_fence.release(node_id, generation, epoch)
                    stop_event.set()
                    try:
                        ws.close()
                    except OSError:
                        pass
                    print(json.dumps({"event": "worker_keepalive_lost",
                                      "worker": node_id,
                                      "error": type(exc).__name__,
                                      "detail": str(exc)[:160]}), flush=True)
                    return

    def drain_and_reform(self):
        """Close every resource in a degraded generation and start a fresh epoch.

        The caller must be the single controller supervisor. No worker is
        admitted while the fence is DRAINING; old callbacks are fenced by the
        generation/epoch pair before sockets are closed.
        """
        snapshot = self.generation_fence.snapshot()
        if not self.generation_fence.begin_drain(
                snapshot.generation, snapshot.epoch):
            raise RuntimeError("only the degraded current generation can be drained")
        with self.lock:
            muxes = list(self.muxes.values())
            pending = list(self.pending.values())
            drained_event = self.generation_drained
            self.muxes.clear()
            self.pending.clear()
            keepalive = list(self.pending_keepalive_stop.values())
            self.pending_keepalive_stop.clear()
            route_sessions = list(self.route_sessions.items())
            self.route_sessions.clear()
        for worker, session_id in route_sessions:
            self.routed_device.unregister_worker(worker, session_id)
        for stop_event in keepalive:
            stop_event.set()
        for mux in muxes:
            mux.close(graceful=True)
        for stream in pending:
            try:
                stream.close()
            except OSError:
                pass
        self.router.close()
        # The old handler threads may now return: all MuxTunnel shutdowns and
        # underlying stream closes have completed. Signal only this generation.
        # New handlers will capture a fresh event after the fence reforms.
        self.generation_failed = threading.Event()
        self.generation_failure = None
        self.generation_failure_workers = set()
        next_generation = self.generation_fence.reform()
        self.generation_drained = threading.Event()
        drained_event.set()
        # Reset every generation-scoped event and report by replacing the
        # router rather than trying to reuse queues or sockets from old links.
        self.router = OverlayRouter(
            node_ips=self.virtual_ports.addresses,
            route_authorizer=self.routed_device.resolve_worker,
        )
        self.ready.clear()
        # Replace, do not clear, the event. Old handler threads retain the
        # generation-specific event they are waiting on and cannot miss the
        # transition if they are descheduled during the drain.
        print(json.dumps({
            "event": "OVERLAY_GENERATION_REFORMED",
            "generation": next_generation.generation,
            "epoch": next_generation.epoch,
        }), flush=True)
        return next_generation

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Keep the socketserver handler threads alive while each mux performs
        # its SHUTDOWN/ACK exchange. Setting done first lets TCPServer close
        # request sockets underneath the handshake, producing peer-closed EOF.
        with self.lock:
            muxes = list(self.muxes.values())
            route_sessions = list(self.route_sessions.items())
            self.route_sessions.clear()
        for mux in muxes:
            mux.close(graceful=True)
        for worker, session_id in route_sessions:
            self.routed_device.unregister_worker(worker, session_id)
        self.done.set()
        self.router.close()
        self.server.shutdown()
        self.server.server_close()


def wait_for_generation_ready(generation_fence, generation, epoch,
                               timeout=5.0, poll_interval=0.005):
    """Wait for the current authenticated generation to become READY.

    A worker may send its first OPEN immediately after the control-plane
    welcome, while the controller is still constructing the final MuxTunnel.
    Permit only that short FORMING-to-READY window; generation/epoch changes
    and every non-FORMING failure state remain fail-closed.
    """
    if timeout <= 0 or poll_interval <= 0:
        raise ValueError("generation readiness timeout and poll interval must be positive")
    deadline = time.monotonic() + timeout
    while True:
        snapshot = generation_fence.snapshot()
        if (snapshot.generation != generation or snapshot.epoch != epoch):
            raise PermissionError("stale-generation stream OPEN rejected")
        if snapshot.state == "READY":
            return snapshot
        if snapshot.state != "FORMING":
            raise PermissionError("stream OPEN rejected outside generation formation")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("current overlay generation did not become ready")
        time.sleep(min(poll_interval, remaining))


def wait_for_generation_drain(done_event, drained_event, poll_interval=0.25):
    """Keep a healthy session handler alive until its generation is drained.

    A generation failure is a controller signal, not permission to close
    every worker socket. The supervisor closes the generation's MuxTunnels
    first, then sets drained_event. The controller's final done_event also
    releases handlers during orderly shutdown.
    """
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    while not done_event.is_set():
        if drained_event.wait(poll_interval):
            return "generation_drained"
    return "controller_closed"


class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        parts = []
        count = 0
        while True:
            data = self.request.recv(8192)
            if not data:
                break
            count += len(data)
            if count > 1 << 20:
                return
            parts.append(data)
        self.request.sendall(b"".join(parts).upper())


class OverlayEchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def open_tun(device):
    tun_path = "/dev/net/tun"
    fd = os.open(tun_path, os.O_RDWR)
    request = struct.pack("16sH", device.encode("ascii"), 0x0001 | 0x1000)
    try:
        response = __import__("fcntl").ioctl(fd, 0x400454CA, request)
    except Exception:
        os.close(fd)
        raise
    actual = response[:16].split(b"\0", 1)[0].decode("ascii")
    if actual != device:
        os.close(fd)
        raise RuntimeError(f"attached to unexpected TUN device {actual}")
    return fd


def test_peer_tcp(node_id, peer_id, peer_ip, timeout=50):
    payload = (f"MatrixFlow IPv4 overlay {node_id} -> {peer_id}:".encode()
               + bytes(range(256)) * 64)
    expected = payload.upper()
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((peer_ip, SERVICE_PORT), timeout=5) as stream:
                stream.settimeout(10)
                stream.sendall(payload)
                stream.shutdown(socket.SHUT_WR)
                parts = []
                total = 0
                while True:
                    data = stream.recv(8192)
                    if not data:
                        break
                    parts.append(data)
                    total += len(data)
                    if total > 1 << 20:
                        raise ValueError("TCP echo response exceeded 1 MiB")
            actual = b"".join(parts)
            if actual != expected:
                raise AssertionError(f"TCP overlay payload mismatch for {peer_id}")
            return {
                "peer": peer_id,
                "bytes": len(actual),
                "sha256": hashlib.sha256(actual).hexdigest(),
            }
        except (OSError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            time.sleep(0.4)
    raise TimeoutError(f"{node_id} could not reach {peer_id}: {last_error}")


def await_worker_welcome(ws, node_id):
    """Consume non-final auth/keepalive messages until this worker is welcomed."""
    while True:
        reply = recv_frame(ws)
        reply_type = reply.get("type")
        if reply_type in ("auth_pending", "waiting"):
            continue
        if reply_type == "welcome" and reply.get("worker") == node_id:
            return reply
        raise PermissionError("controller returned an invalid worker-session response")


def establish_worker_session(url, github_token, repo, run_id, node_id,
                             tls_fingerprint, generation, epoch, timeout=180):
    """Retry a pinned TLS 1.3 + run-scoped GitHub worker handshake."""
    deadline = time.monotonic() + max(30, min(180, timeout - 20))
    last_error = None
    attempt = 0
    while time.monotonic() < deadline:
        ws = None
        attempt += 1
        try:
            remaining = max(5, deadline - time.monotonic())
            raw_ws = connect_websocket_retry(url, timeout=min(60, remaining))
            ws = TLSByteStream(
                raw_ws, expected_fingerprint=tls_fingerprint
            )
            ws.settimeout(25)
            challenge = recv_frame(ws)
            nonce = challenge.get("nonce")
            if challenge.get("type") != "challenge" or not isinstance(nonce, str) or len(nonce) != 48:
                raise PermissionError("controller challenge is invalid")
            if (challenge.get("generation") != generation or
                    challenge.get("epoch") != epoch):
                raise PermissionError("controller generation does not match rendezvous")
            send_frame(ws, {
                "type": "hello", "node_id": node_id, "repo": repo,
                "generation": generation, "epoch": epoch,
                "run_id": str(run_id), "github_token": github_token,
                "proof": token_proof(github_token, nonce, node_id, str(run_id)),
            })
            await_worker_welcome(ws, node_id)
            ws.settimeout(None)
            print(json.dumps({"event": "worker_authenticated_with_controller",
                              "worker": node_id, "attempt": attempt}), flush=True)
            return ws
        except PermissionError:
            if ws is not None:
                ws.close()
            raise
        except (OSError, TimeoutError) as exc:
            last_error = exc
            if ws is not None:
                try:
                    ws.close()
                except OSError:
                    pass
            print(json.dumps({"event": "worker_handshake_retry",
                              "worker": node_id, "attempt": attempt,
                              "error": type(exc).__name__,
                              "detail": str(exc)[:160]}), flush=True)
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    raise TimeoutError("worker could not complete authenticated handshake: " + str(last_error))


def _worker_main_once(args, tun_fd=None):
    node_id = args.node_id
    virtual_ip = NODE_IPS[node_id]
    supplied_ip = str(ipaddress.ip_interface(args.virtual_ip).ip)
    if supplied_ip != virtual_ip:
        raise ValueError("worker virtual IP does not match the fixed registry")
    if (args.mandelbrot_test and
            os.getenv("MATRIXFLOW_MANDELBROT_BACKEND", "python").strip().lower() == "native"):
        from native_fractal import prepare_native_kernel
        native_status = prepare_native_kernel()
        print("MATRIXFLOW_NATIVE_KERNEL_READY " + json.dumps(native_status), flush=True)
    echo = OverlayEchoServer((virtual_ip, SERVICE_PORT), EchoHandler)
    echo_thread = threading.Thread(target=echo.serve_forever, daemon=True)
    echo_thread.start()
    tile_server = MandelbrotTileServer((virtual_ip, 24001), node_id) if args.mandelbrot_test else None
    tile_thread = None
    direct_tile_server = (
        MandelbrotTileServer(("127.0.0.1", DIRECT_TILE_PORT), node_id)
        if args.mandelbrot_test else None
    )
    direct_tile_thread = None
    fp4_server = (
        FP4ShardServer(("127.0.0.1", DIRECT_FP4_PORT), node_id, args.fp4_library)
        if args.fp4_test else None
    )
    lattice_server = (
        LatticeShardServer(("127.0.0.1", DIRECT_LATTICE_PORT), node_id)
        if args.lattice_test else None
    )
    lattice_server_thread = None
    if lattice_server is not None:
        lattice_server_thread = threading.Thread(
            target=lattice_server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"lattice-pair-service-{node_id}",
        )
        lattice_server_thread.start()
        print("LATTICE_PAIR_SERVER_READY " + node_id + " 127.0.0.1:" +
              str(DIRECT_LATTICE_PORT), flush=True)
    fp4_server_thread = None
    if fp4_server is not None:
        fp4_server_thread = threading.Thread(
            target=fp4_server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"fp4-shard-service-{node_id}",
        )
        fp4_server_thread.start()
        print("FP4_SHARD_SERVER_READY " + node_id + " 127.0.0.1:" +
              str(DIRECT_FP4_PORT), flush=True)
    if tile_server is not None:
        tile_thread = threading.Thread(
            target=tile_server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"mandelbrot-tile-{node_id}",
        )
        tile_thread.start()
        print("MANDELBROT_TILE_SERVER_READY " + node_id + " " + virtual_ip + ":24001", flush=True)
    if direct_tile_server is not None:
        direct_tile_thread = threading.Thread(
            target=direct_tile_server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"mandelbrot-direct-tile-{node_id}",
        )
        direct_tile_thread.start()
        print("MANDELBROT_DIRECT_TILE_SERVER_READY " + node_id +
              " 127.0.0.1:" + str(DIRECT_TILE_PORT), flush=True)
    dual_ic_server = None
    dual_ic_thread = None
    if args.dual_ic_test and node_id == "worker-02":
        dual_ic_server = DualICServer((virtual_ip, 19091))
        dual_ic_thread = threading.Thread(
            target=dual_ic_server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        dual_ic_thread.start()
        print("DUAL_IC_SERVER_READY " + virtual_ip + ":19091", flush=True)
    owns_tun_fd = tun_fd is None
    if owns_tun_fd:
        tun_fd = open_tun(args.device)
    mux = None
    stream = None
    stop = threading.Event()
    outbound_errors = []

    try:
        rendezvous = find_rendezvous(
            args.github_token, args.repo, args.run_id, args.issue_number,
            args.timeout, require_tls=True, return_record=True,
            require_generation=True, allow_plain_ws=args.allow_plain_ws
        )
        ws = establish_worker_session(
            rendezvous["url"], args.github_token, args.repo, args.run_id,
            node_id, rendezvous["tls_fingerprint"],
            rendezvous["generation"], rendezvous["epoch"], args.timeout
        )
        fabric_ready_event = threading.Event()
        mandelbrot_start_event = threading.Event()
        fp4_start_event = threading.Event()
        lattice_start_event = threading.Event()

        def worker_stream_open(metadata):
            expected_ready = {
                "kind": "fabric_ready",
                "node_id": node_id,
                "generation": rendezvous["generation"],
                "epoch": rendezvous["epoch"],
            }
            if metadata == expected_ready:
                fabric_ready_event.set()
                mux_end, closed_end = socket.socketpair()
                closed_end.close()
                print(json.dumps({
                    "event": "OVERLAY_FABRIC_READY_RECEIVED",
                    "worker": node_id,
                    "generation": rendezvous["generation"],
                }), flush=True)
                return mux_end
            if (args.mandelbrot_test and node_id == "worker-01" and
                    metadata == {"kind": "mandelbrot_start", "node_id": "worker-01"}):
                mandelbrot_start_event.set()
                mux_end, closed_end = socket.socketpair()
                closed_end.close()
                print("MANDELBROT_START_BARRIER_RECEIVED worker-01", flush=True)
                return mux_end

            if (args.lattice_test and node_id == "worker-01" and
                    metadata == {"kind": "lattice_start", "node_id": "worker-01"}):
                lattice_start_event.set()
                mux_end, closed_end = socket.socketpair()
                closed_end.close()
                print("LATTICE_START_BARRIER_RECEIVED worker-01", flush=True)
                return mux_end

            if (args.fp4_test and node_id == "worker-01" and
                    metadata == {"kind": "fp4_start", "node_id": "worker-01"}):
                fp4_start_event.set()
                mux_end, closed_end = socket.socketpair()
                closed_end.close()
                print("FP4_START_BARRIER_RECEIVED worker-01", flush=True)
                return mux_end
            expected_lattice_service = {
                "kind": "lattice_shard_service",
                "node_id": node_id,
                "requester": "worker-01",
                "generation": rendezvous["generation"],
                "epoch": rendezvous["epoch"],
            }
            if args.lattice_test and node_id != "worker-01" and metadata == expected_lattice_service:
                service = socket.create_connection(("127.0.0.1", DIRECT_LATTICE_PORT), timeout=15)
                print(json.dumps({
                    "event": "LATTICE_MUX_SHARD_SERVICE_OPEN",
                    "worker": node_id,
                    "generation": rendezvous["generation"],
                }), flush=True)
                return service

            expected_fp4_service = {
                "kind": "fp4_shard_service",
                "node_id": node_id,
                "requester": "worker-01",
                "generation": rendezvous["generation"],
                "epoch": rendezvous["epoch"],
            }
            if args.fp4_test and node_id != "worker-01" and metadata == expected_fp4_service:
                service = socket.create_connection(("127.0.0.1", DIRECT_FP4_PORT), timeout=15)
                print(json.dumps({
                    "event": "FP4_MUX_SHARD_SERVICE_OPEN",
                    "worker": node_id,
                    "generation": rendezvous["generation"],
                }), flush=True)
                return service

            expected_tile_service = {
                "kind": "mandelbrot_tile_service",
                "node_id": node_id,
                "requester": "worker-01",
                "generation": rendezvous["generation"],
                "epoch": rendezvous["epoch"],
            }
            if args.mandelbrot_test and node_id != "worker-01" and metadata == expected_tile_service:
                service = socket.create_connection(("127.0.0.1", DIRECT_TILE_PORT), timeout=15)
                print(json.dumps({
                    "event": "MANDELBROT_DIRECT_MUX_SERVICE_OPEN",
                    "worker": node_id,
                    "generation": rendezvous["generation"],
                }), flush=True)
                return service
            raise PermissionError("worker-side stream OPEN is not allowlisted")

        mux = MuxTunnel(
            ws,
            on_open=worker_stream_open,
            stream_id_start=2,
        )
        stream = mux.open_stream({
            "kind": "tun_link", "node_id": node_id,
            "virtual_ip": virtual_ip, "mtu": MTU,
        }, timeout=25)
        print(json.dumps({"event": "overlay_link_up", "worker": node_id,
                          "virtual_ip": virtual_ip, "mtu": MTU}), flush=True)

        def tun_to_mux():
            try:
                while not stop.is_set() and not mux._closed.is_set():
                    readable, _, _ = select.select([tun_fd], [], [], 0.1)
                    if not readable:
                        continue
                    packet = os.read(tun_fd, 65535)
                    if packet:
                        send_ip_packet(stream, packet)
            except Exception as exc:
                if not stop.is_set():
                    outbound_errors.append(exc)
                    print(json.dumps({"event": "tun_tx_error", "worker": node_id,
                                      "error": type(exc).__name__,
                                      "detail": str(exc)[:180]}), flush=True)
                    stop.set()

        tx_thread = threading.Thread(target=tun_to_mux, daemon=True)
        tx_thread.start()

        results = []
        failures = []

        def run_tests():
            try:
                if not fabric_ready_event.wait(args.timeout):
                    raise TimeoutError(
                        f"{node_id} did not receive the controller fabric-ready barrier"
                    )
                # Staggered starts are used by the hosted qualification to
                # prove early-finishing workers keep forwarding for late peers.
                if args.probe_delay:
                    time.sleep(args.probe_delay)
                time.sleep(3)
                peers = [(peer, ip) for peer, ip in NODE_IPS.items() if peer != node_id]
                # Keep one in-flight peer flow per worker while validating the
                # initial four-node fabric. This isolates routing correctness
                # from simultaneous TCP probe pressure; concurrency is measured
                # separately by the transport/multiplexer qualification.
                for peer_id, peer_ip in peers:
                    results.append(
                        test_peer_tcp(node_id, peer_id, peer_ip, args.test_timeout)
                    )
            except Exception as exc:
                failures.append(exc)

        test_thread = threading.Thread(target=run_tests, daemon=True)
        test_thread.start()

        # RX remains active while the TCP probes run; each packet is injected
        # into the Linux kernel through this worker's TUN file descriptor.
        while test_thread.is_alive() and not mux._closed.is_set():
            readable, _, _ = select.select([stream], [], [], 0.1)
            if readable:
                packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                if link_closed:
                    break
                if packet is None:
                    continue
                source_ip, destination_ip = validate_ipv4(packet)
                if destination_ip != virtual_ip:
                    raise PermissionError(
                        f"packet for {destination_ip} arrived at {virtual_ip}"
                    )
                os.write(tun_fd, packet)
        test_thread.join(args.test_timeout * (len(NODE_IPS) - 1) + 5)
        if test_thread.is_alive():
            raise TimeoutError("TCP probe thread did not finish")
        if failures:
            raise failures[0]
        if outbound_errors:
            raise outbound_errors[0]
        if len(results) != len(NODE_IPS) - 1:
            raise AssertionError("not all peer TCP tests completed")
        report = mux.open_stream({
            "kind": "test_report", "node_id": node_id, "results": results,
        }, timeout=15)
        report.close()
        print(json.dumps({"event": "OVERLAY_TCP_REACHABILITY_PASS",
                          "worker": node_id, "results": results}), flush=True)

        if (args.inject_disconnect_after_report and
                rendezvous["generation"] == 1):
            print(json.dumps({
                "event": "RECOVERY_TEST_INJECT_DISCONNECT",
                "worker": node_id, "generation": rendezvous["generation"],
            }), flush=True)
            # Keep the worker fully live during the fault-injection delay.
            # Other workers still need to route TCP probes through this node;
            # sleeping here would silently black-hole its TUN receive path.
            disconnect_deadline = (
                time.monotonic() + max(2.0, float(args.inject_disconnect_delay))
            )
            while (time.monotonic() < disconnect_deadline and
                   not mux._closed.is_set()):
                readable, _, _ = select.select([stream], [], [], 0.1)
                if not readable:
                    if outbound_errors:
                        raise outbound_errors[0]
                    continue
                packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                if link_closed:
                    break
                if packet is not None:
                    _, destination_ip = validate_ipv4(packet)
                    if destination_ip != virtual_ip:
                        raise PermissionError(
                            f"packet for {destination_ip} arrived at {virtual_ip}"
                        )
                    os.write(tun_fd, packet)
                if outbound_errors:
                    raise outbound_errors[0]
            mux.close(graceful=False)
            return int(rendezvous["generation"])

        if args.dual_ic_test:
            benchmark_done = threading.Event()
            benchmark_errors = []
            benchmark_thread = None

            def run_dual_ic_benchmark():
                client = None
                try:
                    if node_id != "worker-01":
                        return
                    values = bytes((i * 7 + 3) & 15 for i in range(4096))
                    iterations = 16

                    # Same-machine CPU baseline: same input, operation and
                    # iteration count, measured separately from network I/O.
                    local_started = time.perf_counter()
                    expected = b""
                    for _ in range(iterations):
                        expected = dual_ic_transform(values, "nonlinear")
                    local_elapsed = time.perf_counter() - local_started

                    deadline = time.monotonic() + 45
                    last_error = None
                    while time.monotonic() < deadline:
                        try:
                            client = DualICClient("10.239.0.12", 19091, timeout=5)
                            break
                        except OSError as exc:
                            last_error = exc
                            time.sleep(0.5)
                    if client is None:
                        raise TimeoutError("Dual-IC worker-02 unavailable: " + str(last_error))

                    hello, _ = client.call("HELLO")
                    caps, _ = client.call("CAPS")
                    tile_id = "overlay-" + str(time.time_ns())
                    tile_ack, _ = client.call("TILE", values, tile_id=tile_id)
                    remote_started = time.perf_counter()
                    result = b""
                    for _ in range(iterations):
                        meta, result = client.call(
                            "EXEC", tile_id=tile_id, operation="nonlinear"
                        )
                    remote_elapsed = time.perf_counter() - remote_started
                    if result != expected:
                        raise AssertionError(
                            "Dual-IC remote result differs from local reference"
                        )

                    report = {
                        "protocol": "MF-ICP/1",
                        "path": "10.239.0.11 -> 10.239.0.12 via mftun0",
                        "payload_bytes": len(values),
                        "iterations": iterations,
                        "operation": "nonlinear",
                        "checksum_match": hashlib.sha256(result).hexdigest()
                            == hashlib.sha256(expected).hexdigest(),
                        "result_sha256": hashlib.sha256(result).hexdigest(),
                        "remote_round_trips_per_second": iterations / remote_elapsed,
                        "remote_elements_per_second": iterations * len(result) / remote_elapsed,
                        "remote_elapsed_seconds": remote_elapsed,
                        "local_cpu_elapsed_seconds": local_elapsed,
                        "remote_vs_local_speedup": local_elapsed / remote_elapsed,
                        "tile_ack": tile_ack,
                        "remote_caps": caps,
                        "hello": hello,
                    }
                    os.makedirs("reports", exist_ok=True)
                    with open("reports/dual-ic-overlay.json", "w", encoding="utf-8") as output:
                        json.dump(report, output, indent=2, sort_keys=True)
                    print("DUAL_IC_OVERLAY_PASS " + json.dumps(report, sort_keys=True),
                          flush=True)
                except Exception as exc:
                    benchmark_errors.append(exc)
                    print(json.dumps({
                        "event": "dual_ic_overlay_error",
                        "worker": node_id,
                        "error": type(exc).__name__,
                        "detail": str(exc)[:240],
                    }), flush=True)
                finally:
                    if client is not None:
                        client.close()
                    benchmark_done.set()

            if node_id == "worker-01":
                benchmark_thread = threading.Thread(
                    target=run_dual_ic_benchmark,
                    name="dual-ic-overlay-benchmark",
                    daemon=True,
                )
                benchmark_thread.start()
            else:
                benchmark_done.set()

            # Keep receiving packets while the benchmark thread performs
            # blocking TCP calls. Without this independent RX pump, the
            # client cannot receive its own TCP responses and other peers
            # cannot continue probing this worker.
            while not benchmark_done.is_set() and not mux._closed.is_set():
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    try:
                        packet = recv_ip_packet(stream)
                    except ConnectionError:
                        if mux._closed.wait(0.5):
                            break
                        raise
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        os.write(tun_fd, packet)
                if benchmark_errors:
                    raise benchmark_errors[0]

            if benchmark_thread is not None:
                benchmark_thread.join(timeout=2)
                if benchmark_thread.is_alive():
                    raise TimeoutError("Dual-IC benchmark thread did not finish")
            if benchmark_errors:
                raise benchmark_errors[0]


        if args.lattice_test and node_id == "worker-01":
            lattice_compute_done = threading.Event()
            lattice_compute_errors = []

            def run_lattice_benchmark():
                report = None
                status = "done"
                detail = ""
                try:
                    if not lattice_start_event.wait(args.timeout + args.test_timeout + 120):
                        raise TimeoutError("controller did not release lattice start barrier")
                    print("LATTICE_START_BARRIER_RELEASED worker-01", flush=True)
                    remote_stream_openers = {}
                    for target_worker in ("worker-02", "worker-03", "worker-04"):
                        def open_remote_lattice_stream(stream_timeout, target=target_worker):
                            return mux.open_stream({
                                "kind": "lattice_shard_proxy",
                                "node_id": node_id,
                                "target": target,
                                "generation": rendezvous["generation"],
                                "epoch": rendezvous["epoch"],
                            }, timeout=min(35, stream_timeout))
                        remote_stream_openers[target_worker] = open_remote_lattice_stream
                    report = run_distributed_lattice(
                        node_id, remote_stream_openers,
                        report_path="reports/distributed-lattice-overlay.json",
                        timeout=60,
                    )
                    print("MATRIXFLOW_DISTRIBUTED_LATTICE_REPORT " + json.dumps({
                        key: value for key, value in report.items() if key != "results"
                    }, sort_keys=True), flush=True)
                except Exception as exc:
                    status = "failed"
                    detail = str(exc)[:1200]
                    lattice_compute_errors.append(exc)
                finally:
                    try:
                        summary = None
                        if report is not None:
                            summary = {key: value for key, value in report.items()
                                       if key not in ("results", "worker_wire_bytes")}
                            summary["worker_wire_bytes"] = report["worker_wire_bytes"]
                        completion = mux.open_stream({
                            "kind": "lattice_complete", "node_id": node_id,
                            "status": status, "detail": detail, "report": summary,
                        }, timeout=25)
                        completion.sendall(b"ACK")
                        completion.close()
                        print("LATTICE_COMPLETION_SENT worker-01 " + status, flush=True)
                    except Exception as exc:
                        lattice_compute_errors.append(exc)
                    lattice_compute_done.set()

            lattice_thread = threading.Thread(
                target=run_lattice_benchmark, daemon=True,
                name="matrixflow-distributed-lattice-coordinator",
            )
            lattice_thread.start()
            while not lattice_compute_done.is_set() and not mux._closed.is_set():
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                    if link_closed:
                        break
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        send_ip_packet(stream, packet)
            lattice_thread.join(timeout=5)
            if lattice_thread.is_alive():
                raise TimeoutError("distributed lattice coordinator did not finish")
            if lattice_compute_errors:
                raise lattice_compute_errors[0]

        if args.fp4_test and node_id == "worker-01":
            fp4_compute_done = threading.Event()
            fp4_compute_errors = []

            def run_fp4_benchmark():
                report = None
                status = "done"
                detail = ""
                try:
                    if not fp4_start_event.wait(args.timeout + args.test_timeout + 120):
                        raise TimeoutError("controller did not release FP4 start barrier")
                    print("FP4_START_BARRIER_RELEASED worker-01", flush=True)
                    remote_stream_openers = {}
                    for target_worker in ("worker-02", "worker-03", "worker-04"):
                        def open_remote_fp4_stream(stream_timeout, target=target_worker):
                            return mux.open_stream({
                                "kind": "fp4_shard_proxy",
                                "node_id": node_id,
                                "target": target,
                                "generation": rendezvous["generation"],
                                "epoch": rendezvous["epoch"],
                            }, timeout=min(35, stream_timeout))
                        remote_stream_openers[target_worker] = open_remote_fp4_stream
                    report = run_distributed_fp4(
                        node_id,
                        ["worker-02", "worker-03", "worker-04"],
                        remote_stream_openers,
                        args.fp4_library,
                        slots_per_worker=4,
                        timeout=180,
                    )
                    print("MATRIXFLOW_DISTRIBUTED_FP4_REPORT " +
                          json.dumps(report, sort_keys=True), flush=True)
                except Exception as exc:
                    status = "failed"
                    detail = str(exc)[:1200]
                    fp4_compute_errors.append(exc)
                finally:
                    try:
                        summary = None
                        if report is not None:
                            summary = {
                                "schema": report["schema"],
                                "case_count": report["case_count"],
                                "all_hashes_match": report["all_hashes_match"],
                                "work_scales": report["work_scales"],
                                "cases": [{
                                    "status": item["status"],
                                    "mode": item["mode"],
                                    "working_set_bytes": item["working_set_bytes"],
                                    "requested_work_scale": item["requested_work_scale"],
                                    "effective_work_scale": item["effective_work_scale"],
                                    "work_operations": item["work_operations"],
                                    "worker_count": item["worker_count"],
                                    "sha256": item["sha256"],
                                    "reference_sha256": item["reference_sha256"],
                                } for item in report["cases"]],
                            }
                        completion = mux.open_stream({
                            "kind": "fp4_complete", "node_id": node_id,
                            "status": status, "detail": detail, "report": summary,
                        }, timeout=25)
                        completion.sendall(b"ACK")
                        completion.close()
                        print("FP4_COMPLETION_SENT worker-01 " + status, flush=True)
                    except Exception as exc:
                        fp4_compute_errors.append(exc)
                    fp4_compute_done.set()

            fp4_thread = threading.Thread(
                target=run_fp4_benchmark, daemon=True,
                name="matrixflow-distributed-fp4-coordinator",
            )
            fp4_thread.start()
            while not fp4_compute_done.is_set() and not mux._closed.is_set():
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                    if link_closed:
                        break
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        os.write(tun_fd, packet)
                if outbound_errors:
                    raise outbound_errors[0]
            fp4_thread.join(timeout=5)
            if fp4_thread.is_alive():
                raise TimeoutError("FP4 coordinator did not finish")
            if fp4_compute_errors:
                raise fp4_compute_errors[0]
            print("FP4_OVERLAY_WORKER_CLOSE_PASS worker-01", flush=True)

        if args.mandelbrot_test and node_id == "worker-01":
            compute_done = threading.Event()
            compute_errors = []

            def run_mandelbrot():
                report = None
                status = "done"
                detail = ""
                try:
                    # The coordinator is released only after the controller
                    # has received peer-probe reports from all four workers.
                    if not mandelbrot_start_event.wait(args.timeout + args.test_timeout + 120):
                        raise TimeoutError("controller did not release Mandelbrot start barrier")
                    print("MANDELBROT_START_BARRIER_RELEASED worker-01", flush=True)
                    transport = os.getenv(
                        "MATRIXFLOW_MANDELBROT_TRANSPORT", "tcp_tun"
                    ).strip().lower()
                    remote_stream_openers = {}
                    if transport == "mux_stream":
                        for target_worker in ("worker-02", "worker-03", "worker-04"):
                            def open_remote_tile_stream(
                                stream_timeout, target=target_worker
                            ):
                                return mux.open_stream({
                                    "kind": "mandelbrot_tile_proxy",
                                    "node_id": node_id,
                                    "target": target,
                                    "generation": rendezvous["generation"],
                                    "epoch": rendezvous["epoch"],
                                }, timeout=min(35, stream_timeout))
                            remote_stream_openers[target_worker] = open_remote_tile_stream
                    elif transport != "tcp_tun":
                        raise ValueError("unsupported Mandelbrot transport: " + transport)
                    report = run_distributed_mandelbrot(
                        NODE_IPS,
                        image_width=int(os.getenv("MATRIXFLOW_MANDELBROT_WIDTH", "320")),
                        image_height=int(os.getenv("MATRIXFLOW_MANDELBROT_HEIGHT", "240")),
                        max_iter=int(os.getenv("MATRIXFLOW_MANDELBROT_MAX_ITER", "96")),
                        image_path=os.getenv("MATRIXFLOW_MANDELBROT_OUTPUT"),
                        compute_backend=os.getenv("MATRIXFLOW_MANDELBROT_BACKEND", "python").strip().lower(),
                        local_slots=int(os.getenv("MATRIXFLOW_MANDELBROT_LOCAL_SLOTS", "1")),
                        remote_slots=int(os.getenv("MATRIXFLOW_MANDELBROT_REMOTE_SLOTS", "2")),
                        remote_stream_openers=remote_stream_openers,
                        remote_transport=transport,
                    )
                    print("MATRIXFLOW_MANDELBROT_DISTRIBUTED_PASS " +
                          json.dumps(report, sort_keys=True), flush=True)
                except Exception as exc:
                    status = "failed"
                    detail = str(exc)[:1200]
                    compute_errors.append(exc)
                finally:
                    try:
                        completion = mux.open_stream({
                            "kind": "mandelbrot_complete", "node_id": node_id,
                            "status": status, "detail": detail, "report": report,
                        }, timeout=25)
                        completion.sendall(b"ACK")
                        completion.close()
                        print("MANDELBROT_COMPLETION_SENT worker-01 " + status, flush=True)
                    except Exception as exc:
                        compute_errors.append(exc)
                    compute_done.set()

            compute_thread = threading.Thread(
                target=run_mandelbrot, daemon=True, name="matrixflow-mandelbrot-coordinator"
            )
            compute_thread.start()
            while not compute_done.is_set() and not mux._closed.is_set():
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                    if link_closed:
                        break
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        os.write(tun_fd, packet)
                if outbound_errors:
                    raise outbound_errors[0]
            compute_thread.join(timeout=5)
            if compute_thread.is_alive():
                raise TimeoutError("Mandelbrot coordinator did not finish")
            if compute_errors:
                raise compute_errors[0]
            print("MANDELBROT_OVERLAY_WORKER_CLOSE_PASS worker-01", flush=True)
        elif args.slurm_test:
            # Keep the original packet pump running continuously from peer
            # probes through MUNGE distribution, Slurm registration and jobs.
            from slurm_overlay import run_worker
            slurm_done = threading.Event()
            slurm_errors = []

            def run_slurm():
                report = None
                status = "done"
                detail = ""
                try:
                    report = run_worker(node_id)
                except Exception as exc:
                    status = "failed"
                    detail = str(exc)[:1200]
                    slurm_errors.append(exc)
                finally:
                    if node_id == "worker-01":
                        try:
                            completion = mux.open_stream({
                                "kind": "slurm_complete", "node_id": node_id,
                                "status": status, "detail": detail, "report": report,
                            }, timeout=25)
                            completion.sendall(b"ACK")
                            completion.close()
                            print("SLURM_COMPLETION_SENT worker-01 " + status, flush=True)
                        except Exception as exc:
                            slurm_errors.append(exc)
                    slurm_done.set()

            slurm_thread = threading.Thread(target=run_slurm, daemon=True)
            slurm_thread.start()
            while not mux._closed.wait(0.05):
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    try:
                        packet = recv_ip_packet(stream)
                    except ConnectionError:
                        if slurm_done.wait(2):
                            break
                        raise
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        os.write(tun_fd, packet)
                if outbound_errors:
                    raise outbound_errors[0]
                if slurm_done.is_set() and slurm_errors:
                    raise slurm_errors[0]
            slurm_thread.join(timeout=2)
            if slurm_done.is_set() and not slurm_errors:
                print("SLURM_OVERLAY_WORKER_CLOSE_PASS " + node_id, flush=True)
        else:
            # Keep both TUN TX and RX active until the controller closes the
            # fabric. A worker that finishes its own probes early must still
            # answer probes initiated later by the other workers.
            while not mux._closed.wait(0.25):
                readable, _, _ = select.select([stream], [], [], 0.1)
                if readable:
                    packet, link_closed = recv_ip_packet_or_shutdown(stream, mux)
                    if link_closed:
                        break
                    if packet is not None:
                        _, destination_ip = validate_ipv4(packet)
                        if destination_ip != virtual_ip:
                            raise PermissionError(
                                f"packet for {destination_ip} arrived at {virtual_ip}"
                            )
                        os.write(tun_fd, packet)
        tx_thread.join(timeout=1)
    finally:
        stop.set()
        if mux is not None:
            mux.close(graceful=True)
        elif stream is not None:
            stream.close()
        if owns_tun_fd:
            os.close(tun_fd)
        echo.shutdown()
        echo_thread.join(timeout=2)
        echo.server_close()
        if tile_server is not None:
            tile_server.shutdown()
            if tile_thread is not None:
                tile_thread.join(timeout=2)
            tile_server.server_close()
        if direct_tile_server is not None:
            direct_tile_server.shutdown()
            if direct_tile_thread is not None:
                direct_tile_thread.join(timeout=2)
            direct_tile_server.server_close()
        if fp4_server is not None:
            fp4_server.shutdown()
            if fp4_server_thread is not None:
                fp4_server_thread.join(timeout=2)
            fp4_server.server_close()
        if lattice_server is not None:
            lattice_server.shutdown()
            if lattice_server_thread is not None:
                lattice_server_thread.join(timeout=2)
            lattice_server.server_close()
        if dual_ic_server is not None:
            dual_ic_server.shutdown()
            if dual_ic_thread is not None:
                dual_ic_thread.join(timeout=2)
            dual_ic_server.server_close()
    return int(rendezvous["generation"])


def worker_main(args):
    """Follow authenticated controller generations and stop after the final one."""
    max_generations = max(1, int(args.max_generations))
    completed_generation = 0
    deadline = time.monotonic() + max(30, int(args.recovery_timeout))
    attempt = 0
    # Keep the same TUN queue attached across controller generations.
    # Closing the last descriptor during a retry can detach the virtual IP
    # from the device, making the next generation fail before it can rejoin.
    tun_fd = open_tun(args.device)
    try:
        while completed_generation < max_generations:
            attempt += 1
            try:
                print(json.dumps({
                    "event": "WORKER_GENERATION_ATTEMPT",
                    "worker": args.node_id,
                    "generation_index": completed_generation + 1,
                    "attempt": attempt,
                }), flush=True)
                observed_generation = int(_worker_main_once(args, tun_fd=tun_fd))
                if observed_generation <= completed_generation:
                    raise RuntimeError(
                        f"stale controller generation {observed_generation}; "
                        f"already completed {completed_generation}"
                    )
                if observed_generation > max_generations:
                    raise RuntimeError(
                        f"controller generation {observed_generation} exceeds "
                        f"configured maximum {max_generations}"
                    )
                completed_generation = observed_generation
                print(json.dumps({
                    "event": "WORKER_GENERATION_SESSION_CLOSED",
                    "worker": args.node_id,
                    "generation_index": completed_generation,
                }), flush=True)
                deadline = time.monotonic() + max(30, int(args.recovery_timeout))
                attempt = 0
            except Exception as exc:
                # Retry failed sessions against the newest rendezvous, but never
                # count a failed connection attempt as a completed generation.
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{args.node_id} could not join generation "
                        f"{completed_generation + 1} before recovery deadline: {exc}"
                    ) from exc
                print(json.dumps({
                    "event": "WORKER_REJOIN_RETRY",
                    "worker": args.node_id,
                    "generation_index": completed_generation + 1,
                    "attempt": attempt,
                    "error": type(exc).__name__,
                    "detail": str(exc)[:160],
                }), flush=True)
                time.sleep(min(3.0, 0.5 * attempt))
    finally:
        os.close(tun_fd)
    print(json.dumps({
        "event": "WORKER_ALL_GENERATIONS_COMPLETE",
        "worker": args.node_id,
        "generation": completed_generation,
    }), flush=True)
    return 0


def _controller_ingress_state(args, after_generation=None):
    if args.public_url_file:
        return read_ready_state(
            args.public_url_file,
            timeout=args.relay_url_timeout,
            after_generation=after_generation,
        )
    return {"provider": "static", "generation": 0,
            "status": "ready", "url": args.public_url}


def controller_main(args):
    workers = [item.strip() for item in args.workers.split(",") if item.strip()]
    if set(workers) != set(NODE_IPS):
        raise ValueError("controller worker list must match the fixed four-node registry")
    controller = OverlayController(
        args.repo, args.run_id, args.branch, args.head_sha,
        certfile=args.tls_cert, keyfile=args.tls_key,
        bind=args.bind, port=args.port
    )
    controller.start()
    ingress_state = _controller_ingress_state(args)
    print(json.dumps({
        "event": "INGRESS_RENDEZVOUS_TARGET_SELECTED",
        "provider": ingress_state.get("provider"),
        "ingress_generation": ingress_state.get("generation"),
        "url": ingress_state["url"],
    }), flush=True)
    publish_rendezvous(
        ingress_state["url"], args.github_token, args.repo, args.run_id,
        args.issue_number, workers, args.timeout + 60, args.branch, args.head_sha,
        tls_fingerprint=certificate_sha256(args.tls_cert),
        generation=controller.generation_fence.snapshot().generation,
        epoch=controller.generation_fence.snapshot().epoch,
    )
    print(json.dumps({"event": "overlay_controller_listening",
                      "bind": args.bind, "port": controller.port,
                      "workers": NODE_IPS}), flush=True)
    try:
        generations = max(1, int(args.max_generations))
        for generation_index in range(generations):
            snapshot = controller.generation_fence.snapshot()
            generation = snapshot.generation
            print(json.dumps({
                "event": "OVERLAY_GENERATION_WAITING",
                "generation": generation, "epoch": snapshot.epoch,
            }), flush=True)
            if not controller.ready.wait(args.timeout):
                raise TimeoutError(f"generation {generation}: workers did not authenticate")
            if not controller.router.links_ready.wait(args.timeout):
                raise TimeoutError(f"generation {generation}: TUN links did not become ready")
            print("ALL_FOUR_TUN_LINKS_READY generation=" + str(generation), flush=True)
            # The controller is the only component that can know the complete
            # four-link fabric is installed. Send a run/generation-scoped OPEN
            # over each pinned MuxTunnel; workers must not start peer probes
            # until their own controller-issued readiness signal arrives.
            for worker in sorted(NODE_IPS):
                worker_mux = controller.muxes.get(worker)
                if worker_mux is None:
                    raise RuntimeError(f"{worker} MuxTunnel missing after TUN link barrier")
                ready_stream = worker_mux.open_stream({
                    "kind": "fabric_ready",
                    "node_id": worker,
                    "generation": generation,
                    "epoch": snapshot.epoch,
                }, timeout=20)
                ready_stream.close()
                print("OVERLAY_FABRIC_READY_BARRIER_SENT " + worker, flush=True)
            # A worker can fail while peer probes are still running. Do not
            # block until the full report timeout in that case: the supervisor
            # must drain the degraded generation so surviving workers can rejoin.
            reports_deadline = time.monotonic() + args.timeout
            while (not controller.router.reports_ready.is_set() and
                   not controller.generation_failed.is_set()):
                remaining = reports_deadline - time.monotonic()
                if remaining <= 0:
                    break
                controller.router.reports_ready.wait(min(0.25, remaining))
            if controller.generation_failed.is_set():
                print("OVERLAY_GENERATION_DEGRADED_DURING_QUALIFICATION " +
                      json.dumps(controller.generation_failure or {}, sort_keys=True),
                      flush=True)
            elif not controller.router.reports_ready.is_set():
                raise TimeoutError(
                    f"generation {generation}: only {len(controller.router.reports)} of 4 peer reports arrived"
                )
            else:
                time.sleep(0.5)
                if controller.generation_failed.is_set():
                    print("OVERLAY_GENERATION_DEGRADED_DURING_QUALIFICATION " +
                          json.dumps(controller.generation_failure or {}, sort_keys=True),
                          flush=True)
                else:
                    print("OVERLAY_IPV4_ALL_TO_ALL_PASS " + json.dumps({
                        "generation": generation,
                        "epoch": snapshot.epoch,
                        "reports": controller.router.reports,
                        "router_stats": controller.router.stats(),
                    }, sort_keys=True), flush=True)
            if (controller.generation_failed.is_set() and
                    generation_index + 1 >= generations):
                raise RuntimeError(f"generation {generation} degraded during qualification")


            if args.lattice_timeout:
                worker_mux = controller.muxes.get("worker-01")
                if worker_mux is None:
                    raise RuntimeError("worker-01 MuxTunnel is unavailable for lattice start")
                start_stream = worker_mux.open_stream({
                    "kind": "lattice_start", "node_id": "worker-01",
                }, timeout=20)
                start_stream.close()
                print("LATTICE_START_BARRIER_SENT worker-01", flush=True)
                print("LATTICE_OVERLAY_WAITING_FOR_COMPLETION", flush=True)
                if not controller.router.lattice_done.wait(args.lattice_timeout):
                    raise TimeoutError("worker-01 did not report lattice completion")
                completion = controller.router.lattice_completion
                if completion is None:
                    raise AssertionError("lattice completion event was set without a report")
                print("LATTICE_OVERLAY_COMPLETION " +
                      json.dumps(completion, sort_keys=True), flush=True)
                if completion["status"] != "done":
                    raise RuntimeError("distributed lattice computation failed: " + completion["detail"])

            if args.fp4_timeout:
                worker_mux = controller.muxes.get("worker-01")
                if worker_mux is None:
                    raise RuntimeError("worker-01 MuxTunnel is unavailable for FP4 start")
                start_stream = worker_mux.open_stream({
                    "kind": "fp4_start", "node_id": "worker-01",
                }, timeout=20)
                start_stream.close()
                print("FP4_START_BARRIER_SENT worker-01", flush=True)
                print("FP4_OVERLAY_WAITING_FOR_COMPLETION", flush=True)
                if not controller.router.fp4_done.wait(args.fp4_timeout):
                    raise TimeoutError("worker-01 did not report FP4 completion")
                completion = controller.router.fp4_completion
                if completion is None:
                    raise AssertionError("FP4 completion event was set without a report")
                print("FP4_OVERLAY_COMPLETION " +
                      json.dumps(completion, sort_keys=True), flush=True)
                if completion["status"] != "done":
                    raise RuntimeError("FP4 distributed computation failed: " + completion["detail"])

            if args.mandelbrot_timeout:
                # Do not start compute until every worker has completed its
                # own peer probes and the controller has validated all reports.
                worker_mux = controller.muxes.get("worker-01")
                if worker_mux is None:
                    raise RuntimeError("worker-01 MuxTunnel is unavailable for compute start")
                start_stream = worker_mux.open_stream({
                    "kind": "mandelbrot_start", "node_id": "worker-01",
                }, timeout=20)
                start_stream.close()
                print("MANDELBROT_START_BARRIER_SENT worker-01", flush=True)
                print("MANDELBROT_OVERLAY_WAITING_FOR_COMPLETION", flush=True)
                if not controller.router.mandelbrot_done.wait(args.mandelbrot_timeout):
                    raise TimeoutError("worker-01 did not report Mandelbrot completion")
                completion = controller.router.mandelbrot_completion
                if completion is None:
                    raise AssertionError("Mandelbrot completion event was set without a report")
                print("MANDELBROT_OVERLAY_COMPLETION " +
                      json.dumps(completion, sort_keys=True), flush=True)
                if completion["status"] != "done":
                    raise RuntimeError("Mandelbrot computation failed: " + completion["detail"])

            if args.slurm_timeout:
                print("SLURM_OVERLAY_WAITING_FOR_COMPLETION", flush=True)
                if not controller.router.slurm_done.wait(args.slurm_timeout):
                    raise TimeoutError("worker-01 did not report Slurm benchmark completion")
                completion = controller.router.slurm_completion
                if completion is None:
                    raise AssertionError("completion event was set without a report")
                print("SLURM_OVERLAY_COMPLETION " +
                      json.dumps(completion, sort_keys=True), flush=True)
                if completion["status"] != "done":
                    raise RuntimeError("Slurm benchmark failed: " + completion["detail"])

            if generation_index + 1 < generations:
                print("OVERLAY_RECOVERY_WAITING_FOR_FAILURE generation=" + str(generation),
                      flush=True)
                if not controller.generation_failed.wait(args.recovery_timeout):
                    raise TimeoutError(
                        f"generation {generation}: no established-session failure before recovery deadline"
                    )
                if args.relay_failure_window:
                    time.sleep(args.relay_failure_window)
                failed_links = set(controller.generation_failure_workers)
                relay_wide_failure = failed_links.issuperset(set(workers))
                print(json.dumps({
                    "event": "OVERLAY_INGRESS_FAILURE_QUORUM",
                    "failed_workers": sorted(failed_links),
                    "expected_workers": sorted(workers),
                    "relay_wide": relay_wide_failure,
                }), flush=True)
                failure = controller.generation_failure or {}
                print("OVERLAY_RECOVERY_DRAIN_START " +
                      json.dumps(failure, sort_keys=True), flush=True)
                previous_ingress_generation = ingress_state.get("generation", 0)
                next_generation = controller.drain_and_reform()
                try:
                    ingress_state = _controller_ingress_state(
                        args,
                        after_generation=(
                            previous_ingress_generation
                            if relay_wide_failure and args.public_url_file
                            else None
                        ),
                    )
                except TimeoutError:
                    ingress_state = _controller_ingress_state(args)
                    print(json.dumps({
                        "event": "OVERLAY_INGRESS_REUSED_AFTER_WIDE_FAILURE",
                        "provider": ingress_state.get("provider"),
                        "ingress_generation": ingress_state.get("generation"),
                    }), flush=True)
                print(json.dumps({
                    "event": "OVERLAY_RECOVERY_INGRESS_SELECTED",
                    "provider": ingress_state.get("provider"),
                    "ingress_generation": ingress_state.get("generation"),
                    "url": ingress_state["url"],
                }), flush=True)
                publish_rendezvous(
                    ingress_state["url"], args.github_token, args.repo, args.run_id,
                    args.issue_number, workers, args.timeout + 60, args.branch, args.head_sha,
                    tls_fingerprint=certificate_sha256(args.tls_cert),
                    generation=next_generation.generation,
                    epoch=next_generation.epoch,
                )
                print("OVERLAY_RECOVERY_RENDEZVOUS_PUBLISHED " + json.dumps({
                    "generation": next_generation.generation,
                    "epoch": next_generation.epoch,
                }, sort_keys=True), flush=True)
            elif args.hold_after_report:
                print("SLURM_OVERLAY_HOLD_SECONDS " + str(args.hold_after_report), flush=True)
                time.sleep(args.hold_after_report)
        return 0
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("controller")
    c.add_argument("--bind", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8766)
    c.add_argument("--public-url", default=None)
    c.add_argument("--public-url-file", default=None,
                    help="atomic JSON state file from ingress_watchdog.py")
    c.add_argument("--relay-url-timeout", type=float, default=90)
    c.add_argument("--relay-failure-window", type=float, default=2.0)
    c.add_argument("--tls-cert", required=True,
                    help="ephemeral controller TLS certificate (PEM)")
    c.add_argument("--tls-key", required=True,
                    help="ephemeral controller TLS private key (PEM)")
    c.add_argument("--workers", default=",".join(NODE_IPS))
    c.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    c.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    c.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    c.add_argument("--branch", default=os.getenv("GITHUB_REF_NAME"))
    c.add_argument("--head-sha", default=os.getenv("GITHUB_SHA"))
    c.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    c.add_argument("--timeout", type=int, default=210)
    c.add_argument("--hold-after-report", type=int, default=0)
    c.add_argument("--slurm-timeout", type=int, default=0)
    c.add_argument("--mandelbrot-timeout", type=int, default=0)
    c.add_argument("--fp4-timeout", type=int, default=0)
    c.add_argument("--lattice-timeout", type=int, default=0)
    c.add_argument("--max-generations", type=int, default=1)
    c.add_argument("--recovery-timeout", type=int, default=120)

    w = sub.add_parser("worker")
    w.add_argument("--node-id", choices=sorted(NODE_IPS), required=True)
    w.add_argument("--virtual-ip", required=True)
    w.add_argument("--device", default="mftun0")
    w.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    w.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    w.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    w.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    w.add_argument("--timeout", type=int, default=210)
    w.add_argument("--test-timeout", type=int, default=50)
    w.add_argument("--probe-delay", type=float, default=0.0)
    w.add_argument("--max-generations", type=int, default=1)
    w.add_argument("--recovery-timeout", type=int, default=180)
    w.add_argument("--inject-disconnect-after-report", action="store_true")
    w.add_argument("--inject-disconnect-delay", type=float, default=70.0)
    w.add_argument(
        "--allow-plain-ws", action="store_true",
        help="Permit ws:// only for raw TCP relays; pinned MatrixFlow TLS remains mandatory",
    )
    w.add_argument("--slurm-test", action="store_true")
    w.add_argument("--mandelbrot-test", action="store_true")
    w.add_argument("--fp4-test", action="store_true")
    w.add_argument("--lattice-test", action="store_true")
    w.add_argument("--fp4-library", default=os.getenv("MATRIXFLOW_FP4_LIBRARY", "experiments/cache_circuits/libmatrixflow_fp4.so"))
    w.add_argument("--dual-ic-test", action="store_true")

    args = parser.parse_args()
    if args.mode == "controller":
        if not (args.public_url or args.public_url_file):
            parser.error("controller requires --public-url or --public-url-file")
        if args.public_url and args.public_url_file:
            parser.error("controller accepts only one of --public-url or --public-url-file")
        if not all((args.github_token, args.repo, args.run_id, args.branch, args.head_sha)):
            parser.error("controller requires GitHub run identity and token")
        raise SystemExit(controller_main(args))
    if not all((args.github_token, args.repo, args.run_id)):
        parser.error("worker requires GitHub API token and run identity")
    raise SystemExit(worker_main(args))


if __name__ == "__main__":
    main()

