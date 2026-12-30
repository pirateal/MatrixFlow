#!/usr/bin/env python3
"""16-worker authenticated MatrixFlow IPv4 overlay qualification.

Uses the existing MatrixFlow TLS 1.3 certificate-pinned WebSocket/MuxTunnel
controller relay and TUN packet router. Workers initiate outbound sessions;
the controller routes allowlisted IPv4 packets among the 16 registered nodes.
This is a logical hub-and-spoke overlay, not a direct physical full mesh.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import select
import socket
import threading
import time
from pathlib import Path

NETWORK_NODE_DIR = Path(__file__).resolve().parents[1] / "network_node"
if str(NETWORK_NODE_DIR) not in sys.path:
    sys.path.insert(0, str(NETWORK_NODE_DIR))

from tcp_mux import MuxTunnel
from reverse_tcp_bridge import find_rendezvous, publish_rendezvous
from secure_tls_stream import certificate_sha256
from tun_mux_overlay import (
    OverlayController,
    OverlayEchoServer,
    EchoHandler,
    MTU,
    SERVICE_PORT,
    open_tun,
    establish_worker_session,
    test_peer_tcp,
    send_ip_packet,
    recv_ip_packet_or_shutdown,
    validate_ipv4,
)

WORKERS = tuple(f"worker-{index:02d}" for index in range(1, 17))
NODE_IPS_16 = {worker: f"10.239.0.{10 + index}" for index, worker in enumerate(WORKERS, 1)}
ISSUE_NUMBER = 526


class PeerEchoServer(OverlayEchoServer):
    request_queue_size = 64
    daemon_threads = True


def _identity_from_env() -> tuple[str, str, str, str, str]:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    branch = os.environ.get("GITHUB_REF_NAME", "")
    head_sha = os.environ.get("GITHUB_SHA", "")
    if not all((token, repo, run_id, branch, head_sha)):
        raise RuntimeError("missing GitHub Actions run identity environment")
    return token, repo, run_id, branch, head_sha


def _controller(args: argparse.Namespace) -> int:
    token, repo, run_id, branch, head_sha = _identity_from_env()
    if not args.public_url.startswith("wss://"):
        raise ValueError("controller public URL must use wss://")
    controller = OverlayController(
        repo, run_id, branch, head_sha,
        certfile=args.tls_cert,
        keyfile=args.tls_key,
        bind=args.bind,
        port=args.port,
        node_ips=NODE_IPS_16,
    )
    controller.start()
    try:
        snapshot = controller.generation_fence.snapshot()
        fingerprint = certificate_sha256(args.tls_cert)
        publish_rendezvous(
            args.public_url,
            token,
            repo,
            run_id,
            args.issue_number,
            list(WORKERS),
            args.timeout + 180,
            branch,
            head_sha,
            tls_fingerprint=fingerprint,
            generation=snapshot.generation,
            epoch=snapshot.epoch,
        )
        print(json.dumps({
            "event": "MATRIXFLOW_16_RENDEZVOUS_PUBLISHED",
            "worker_count": len(WORKERS),
            "generation": snapshot.generation,
            "tls_fingerprint": fingerprint,
            "endpoint_path": "/mfrpc",
        }), flush=True)

        if not controller.ready.wait(args.timeout):
            raise TimeoutError("not all 16 workers authenticated with the controller")
        if not controller.router.links_ready.wait(args.timeout):
            raise TimeoutError("not all 16 TUN links registered")
        print(json.dumps({
            "event": "MATRIXFLOW_16_TUN_LINKS_READY",
            "workers": len(controller.router.links),
            "virtual_ips": NODE_IPS_16,
        }), flush=True)

        for worker in WORKERS:
            mux = controller.muxes.get(worker)
            if mux is None:
                raise RuntimeError("missing MuxTunnel for " + worker)
            stream = mux.open_stream({
                "kind": "fabric_ready",
                "node_id": worker,
                "generation": snapshot.generation,
                "epoch": snapshot.epoch,
            }, timeout=30)
            stream.close()
        print("MATRIXFLOW_16_ALL_WORKERS_RELEASED", flush=True)

        if not controller.router.reports_ready.wait(args.timeout):
            reports = controller.router.reports
            raise TimeoutError(
                f"only {len(reports)}/16 worker peer reports arrived before deadline"
            )
        reports = controller.router.reports
        expected_peers = set(WORKERS)
        expected_edges = {(a, b) for a in WORKERS for b in WORKERS if a != b}
        seen_edges = set()
        for worker in WORKERS:
            result_rows = reports.get(worker)
            if not isinstance(result_rows, list) or len(result_rows) != 15:
                raise ValueError("incomplete report from " + worker)
            for item in result_rows:
                peer = item["peer"]
                edge = (worker, peer)
                if edge in seen_edges or peer not in expected_peers or peer == worker:
                    raise ValueError("duplicate or invalid directed peer edge")
                seen_edges.add(edge)
        if seen_edges != expected_edges:
            raise ValueError("16-worker directed edge set is incomplete")

        report = {
            "schema": "matrixflow-live-overlay-16-v1",
            "status": "PASS",
            "transport": "pinned inner TLS 1.3 over WebSocket + MatrixFlow MuxTunnel + routed IPv4 TUN",
            "topology": "controller-routed hub-and-spoke logical overlay",
            "worker_count": len(WORKERS),
            "expected_directed_edges": len(expected_edges),
            "verified_directed_edges": len(seen_edges),
            "peer_reports": reports,
            "router_stats": controller.router.stats(),
            "worker_virtual_ips": NODE_IPS_16,
            "security": {
                "controller_tls_fingerprint_pinned": True,
                "worker_github_job_identity_validated": True,
                "worker_sessions_generation_fenced": True,
                "public_ingress_exposes_only_websocket_rendezvous": True,
                "worker_rpc_and_tun_services_publicly_exposed": False,
            },
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("MATRIXFLOW_16_NODE_OVERLAY_PASS " + json.dumps({
            "workers": len(WORKERS),
            "directed_edges": len(seen_edges),
            "total_packets": report["router_stats"]["total_packets"],
            "total_bytes": report["router_stats"]["total_bytes"],
            "output": str(output),
        }, sort_keys=True), flush=True)
        return 0
    finally:
        controller.close()


def _worker(args: argparse.Namespace) -> int:
    token, repo, run_id, branch, head_sha = _identity_from_env()
    if args.node_id not in NODE_IPS_16:
        raise ValueError("unregistered 16-node worker identity")
    expected_ip = NODE_IPS_16[args.node_id]
    if args.virtual_ip != expected_ip:
        raise ValueError("worker virtual IP does not match the fixed 16-node registry")
    rendezvous = find_rendezvous(
        token, repo, run_id, args.issue_number, args.rendezvous_timeout,
        require_tls=True, return_record=True, require_generation=True,
    )
    if set(rendezvous.get("workers", [])) != set(WORKERS):
        raise PermissionError("rendezvous does not authorize the exact 16-worker cohort")
    ws = establish_worker_session(
        rendezvous["url"], token, repo, run_id, args.node_id,
        rendezvous["tls_fingerprint"], rendezvous["generation"],
        rendezvous["epoch"], timeout=args.rendezvous_timeout,
    )

    echo = PeerEchoServer((expected_ip, SERVICE_PORT), EchoHandler)
    echo_thread = threading.Thread(target=echo.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    echo_thread.start()
    tun_fd = None
    mux = None
    link_stream = None
    stop = threading.Event()
    report_done = threading.Event()
    peer_errors: list[BaseException] = []
    outbound_errors: list[BaseException] = []
    generation = rendezvous["generation"]
    epoch = rendezvous["epoch"]
    ready_event = threading.Event()

    def controller_open(metadata: dict):
        expected_ready = {
            "kind": "fabric_ready",
            "node_id": args.node_id,
            "generation": generation,
            "epoch": epoch,
        }
        if metadata == expected_ready:
            ready_event.set()
            endpoint, closed = socket.socketpair()
            closed.close()
            return endpoint
        raise PermissionError("worker received a non-allowlisted controller stream OPEN")

    def run_peer_tests() -> None:
        try:
            if not ready_event.wait(args.timeout):
                raise TimeoutError("controller did not release the 16-worker fabric barrier")
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                future_map = {
                    pool.submit(
                        test_peer_tcp,
                        args.node_id,
                        peer,
                        NODE_IPS_16[peer],
                        args.peer_timeout,
                    ): peer
                    for peer in WORKERS if peer != args.node_id
                }
                for future in concurrent.futures.as_completed(future_map, timeout=args.timeout):
                    results.append(future.result())
            if len(results) != 15:
                raise RuntimeError(f"only {len(results)}/15 peer tests completed")
            results.sort(key=lambda item: item["peer"])
            report_stream = mux.open_stream({
                "kind": "test_report",
                "node_id": args.node_id,
                "results": results,
            }, timeout=30)
            report_stream.close()
            print(json.dumps({
                "event": "MATRIXFLOW_16_WORKER_ALL_PEERS_VERIFIED",
                "worker": args.node_id,
                "directed_edges": len(results),
                "bytes_each": results[0]["bytes"] if results else 0,
            }), flush=True)
        except BaseException as exc:
            peer_errors.append(exc)
            print(json.dumps({
                "event": "MATRIXFLOW_16_WORKER_PEER_TEST_FAILED",
                "worker": args.node_id,
                "error": type(exc).__name__,
                "detail": str(exc)[:240],
            }), flush=True)
        finally:
            report_done.set()

    try:
        tun_fd = open_tun(args.device)
        mux = MuxTunnel(ws, on_open=controller_open, stream_id_start=2)
        link_stream = mux.open_stream({
            "kind": "tun_link",
            "node_id": args.node_id,
            "virtual_ip": expected_ip,
            "mtu": MTU,
        }, timeout=40)
        print(json.dumps({
            "event": "MATRIXFLOW_16_WORKER_TUN_LINK_READY",
            "worker": args.node_id,
            "virtual_ip": expected_ip,
        }), flush=True)

        def tun_to_mux() -> None:
            try:
                while not stop.is_set() and not mux._closed.is_set():
                    readable, _, _ = select.select([tun_fd], [], [], 0.1)
                    if not readable:
                        continue
                    packet = os.read(tun_fd, 65535)
                    if packet:
                        send_ip_packet(link_stream, packet)
            except BaseException as exc:
                if not stop.is_set():
                    outbound_errors.append(exc)

        tx_thread = threading.Thread(target=tun_to_mux, daemon=True, name="mf16-tun-tx")
        tx_thread.start()
        test_thread = threading.Thread(target=run_peer_tests, daemon=True, name="mf16-peer-tests")
        test_thread.start()

        while not mux._closed.wait(0.05):
            readable, _, _ = select.select([link_stream], [], [], 0.1)
            if readable:
                packet, closed = recv_ip_packet_or_shutdown(link_stream, mux)
                if closed:
                    break
                if packet is not None:
                    source_ip, destination_ip = validate_ipv4(packet)
                    if destination_ip != expected_ip:
                        raise PermissionError("routed packet was delivered to the wrong worker")
                    if source_ip not in set(NODE_IPS_16.values()):
                        raise PermissionError("routed packet source is outside the worker subnet")
                    os.write(tun_fd, packet)
            if outbound_errors:
                raise outbound_errors[0]
            if report_done.is_set() and peer_errors:
                raise peer_errors[0]

        test_thread.join(timeout=2)
        tx_thread.join(timeout=1)
        if peer_errors:
            raise peer_errors[0]
        print(json.dumps({
            "event": "MATRIXFLOW_16_WORKER_SESSION_CLOSED",
            "worker": args.node_id,
            "report_submitted": report_done.is_set(),
        }), flush=True)
        return 0
    finally:
        stop.set()
        if mux is not None:
            mux.close(graceful=True)
        else:
            ws.close()
        if tun_fd is not None:
            os.close(tun_fd)
        echo.shutdown()
        echo.server_close()
        echo_thread.join(timeout=2)


def self_test() -> None:
    assert len(NODE_IPS_16) == 16
    assert len(set(NODE_IPS_16.values())) == 16
    assert list(NODE_IPS_16.values())[0] == "10.239.0.11"
    assert list(NODE_IPS_16.values())[-1] == "10.239.0.26"
    directed = {(a, b) for a in WORKERS for b in WORKERS if a != b}
    assert len(directed) == 240
    print("MATRIXFLOW_LIVE_OVERLAY_16_SELF_TEST_PASS")
    print(json.dumps({
        "workers": len(WORKERS),
        "directed_edges": len(directed),
        "controller_plus_workers": 17,
        "virtual_subnet": "10.239.0.0/24",
        "transport": "TLS 1.3 pinned + MuxTunnel + IPv4 TUN",
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("self-test")
    c = sub.add_parser("controller")
    c.add_argument("--public-url", required=True)
    c.add_argument("--tls-cert", required=True)
    c.add_argument("--tls-key", required=True)
    c.add_argument("--output", default="reports/live-overlay-16.json")
    c.add_argument("--bind", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8766)
    c.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    c.add_argument("--timeout", type=int, default=360)
    w = sub.add_parser("worker")
    w.add_argument("--node-id", required=True, choices=WORKERS)
    w.add_argument("--virtual-ip", required=True)
    w.add_argument("--device", default="mftun0")
    w.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    w.add_argument("--rendezvous-timeout", type=int, default=300)
    w.add_argument("--timeout", type=int, default=240)
    w.add_argument("--peer-timeout", type=int, default=70)
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
    elif args.mode == "controller":
        raise SystemExit(_controller(args))
    else:
        raise SystemExit(_worker(args))


if __name__ == "__main__":
    main()
