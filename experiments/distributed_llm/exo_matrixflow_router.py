#!/usr/bin/env python3
"""MatrixFlow user-space TCP router for EXO's Zenoh router link.

This adapter reuses MatrixFlow's authenticated reverse WebSocket/TLS bridge and
MuxTunnel. It exposes only a named loopback service (normally Zenoh TCP/7447)
and a loopback client port. It is not a general proxy or an IP gateway.
"""
import argparse
import json
import os
import socket
import socketserver
import sys
import threading
import time
from pathlib import Path

NETWORK_NODE = Path(__file__).resolve().parents[1] / "network_node"
sys.path.insert(0, str(NETWORK_NODE))

from reverse_tcp_bridge import (  # noqa: E402
    BridgeController,
    connect_websocket_retry,
    find_rendezvous,
    publish_rendezvous,
    recv_frame,
    send_frame,
    token_proof,
)
from secure_tls_stream import TLSByteStream, certificate_sha256  # noqa: E402
from tcp_mux import MuxTunnel  # noqa: E402
from virtual_port_map import VirtualPortRegistry  # noqa: E402


def parse_service(value):
    name, sep, endpoint = value.partition("=")
    host, colon, raw_port = endpoint.rpartition(":")
    if not sep or not name or not colon:
        raise ValueError("service must be NAME=127.0.0.1:PORT")
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("EXO router services must bind to loopback")
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise ValueError("service port must be in 1..65535")
    return name, (host, port)


def bridge_stream(left, right):
    """Copy both directions concurrently and preserve TCP half-close."""
    errors = []

    def pump(source, destination):
        try:
            while True:
                chunk = source.recv(65536)
                if not chunk:
                    break
                destination.sendall(chunk)
        except (OSError, ConnectionError) as exc:
            errors.append(exc)
        finally:
            try:
                destination.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    threads = [
        threading.Thread(target=pump, args=(left, right), daemon=True),
        threading.Thread(target=pump, args=(right, left), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for stream in (left, right):
        try:
            stream.close()
        except OSError:
            pass
    if errors:
        raise errors[0]


class LocalForwardServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32


def worker_main(args):
    token = args.github_token or os.getenv("GITHUB_TOKEN")
    repo = args.repo or os.getenv("GITHUB_REPOSITORY")
    run_id = args.run_id or os.getenv("GITHUB_RUN_ID")
    if not all((token, repo, run_id)):
        raise ValueError("worker requires GitHub token, repository and run ID")

    rendezvous = find_rendezvous(
        token, repo, run_id, args.issue_number, args.timeout,
        require_tls=True, return_record=True,
    )
    raw_ws = connect_websocket_retry(rendezvous["url"], timeout=min(120, args.timeout))
    ws = TLSByteStream(raw_ws, expected_fingerprint=rendezvous["tls_fingerprint"])
    ws.settimeout(25)
    challenge = recv_frame(ws)
    nonce = challenge.get("nonce")
    if challenge.get("type") != "challenge" or not isinstance(nonce, str):
        raise PermissionError("invalid MatrixFlow router challenge")
    node_id = args.node_id
    send_frame(ws, {
        "type": "hello", "node_id": node_id, "repo": repo,
        "run_id": str(run_id), "github_token": token,
        "proof": token_proof(token, nonce, node_id, str(run_id)),
    })
    welcome = recv_frame(ws)
    if welcome.get("type") != "welcome" or welcome.get("worker") != node_id:
        raise PermissionError("MatrixFlow router rejected worker identity")
    ws.settimeout(None)

    services = dict(parse_service(item) for item in args.service)
    if args.role == "router" and not services:
        raise ValueError("router role requires at least one --service")

    def on_open(metadata):
        if metadata.get("kind") != "service":
            raise PermissionError("only named MatrixFlow services are accepted")
        name = metadata.get("service")
        if name not in services or metadata != {"kind": "service", "service": name}:
            raise PermissionError("service is not allowlisted on this worker")
        return socket.create_connection(services[name], timeout=10)

    mux = MuxTunnel(ws, on_open=on_open, stream_id_start=2)
    server = None
    if args.role == "forwarder":
        if not args.target_address or not args.target_port:
            raise ValueError("forwarder role requires target virtual address and port")
        owner = mux
        target_address = args.target_address
        target_port = args.target_port

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                stream = owner.open_stream(
                    {"kind": "vport", "address": target_address, "port": target_port},
                    timeout=25,
                )
                self.request.settimeout(None)
                bridge_stream(self.request, stream)

        server = LocalForwardServer((args.bind, args.local_port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(json.dumps({
            "event": "MATRIXFLOW_EXO_LOCAL_FORWARD_READY",
            "worker": node_id, "bind": args.bind, "port": server.server_address[1],
            "target_address": target_address, "target_port": target_port,
        }), flush=True)

    print(json.dumps({"event": "MATRIXFLOW_EXO_ROUTER_WORKER_READY",
                      "worker": node_id, "role": args.role}), flush=True)
    try:
        if not mux._closed.wait(args.timeout):
            raise TimeoutError("MatrixFlow router session exceeded worker timeout")
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        mux.close()
    return 0


def controller_main(args):
    token = args.github_token or os.getenv("GITHUB_TOKEN")
    repo = args.repo or os.getenv("GITHUB_REPOSITORY")
    run_id = args.run_id or os.getenv("GITHUB_RUN_ID")
    branch = args.branch or os.getenv("GITHUB_REF_NAME")
    head_sha = args.head_sha or os.getenv("GITHUB_SHA")
    if not all((token, repo, run_id, branch, head_sha)):
        raise ValueError("controller requires GitHub run identity and token")
    workers = [part.strip() for part in args.workers.split(",") if part.strip()]
    sources = [part.strip() for part in args.source_workers.split(",") if part.strip()]
    routes = {}
    for item in args.routes.split(","):
        source, sep, target = item.strip().partition(":")
        if not sep or not source or not target:
            raise ValueError("routes must be SOURCE:TARGET pairs")
        routes[source] = target
    port_services = {}
    for item in args.port_service:
        raw_port, sep, service = item.partition("=")
        if not sep or not service:
            raise ValueError("port service must be PORT=NAME")
        port_services[int(raw_port)] = service
    registry = VirtualPortRegistry(workers, port_services=port_services)
    controller = BridgeController(
        workers, repo, run_id, branch, head_sha,
        certfile=args.tls_cert, keyfile=args.tls_key,
        source_workers=sources, routes=routes,
        expected_reports=1, bind=args.bind, port=args.port,
        virtual_ports=registry,
    )
    controller.start()
    publish_rendezvous(
        args.public_url, token, repo, run_id, args.issue_number, workers,
        args.hold_seconds + 120, branch, head_sha,
        tls_fingerprint=certificate_sha256(args.tls_cert),
    )
    print(json.dumps({
        "event": "MATRIXFLOW_EXO_ROUTER_CONTROLLER_READY",
        "bind": args.bind, "port": controller.port,
        "workers": workers, "routes": routes,
        "virtual_ports": registry.snapshot(),
    }), flush=True)
    try:
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("all MatrixFlow EXO router workers did not authenticate")
        print("MATRIXFLOW_EXO_ROUTER_ALL_WORKERS_AUTHENTICATED", flush=True)
        time.sleep(args.hold_seconds)
    finally:
        controller.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    controller = sub.add_parser("controller")
    controller.add_argument("--bind", default="127.0.0.1")
    controller.add_argument("--port", type=int, default=8765)
    controller.add_argument("--workers", required=True)
    controller.add_argument("--source-workers", required=True)
    controller.add_argument("--routes", required=True)
    controller.add_argument("--port-service", action="append", default=[])
    controller.add_argument("--public-url", required=True)
    controller.add_argument("--tls-cert", required=True)
    controller.add_argument("--tls-key", required=True)
    controller.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    controller.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    controller.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    controller.add_argument("--branch", default=os.getenv("GITHUB_REF_NAME"))
    controller.add_argument("--head-sha", default=os.getenv("GITHUB_SHA"))
    controller.add_argument("--issue-number", type=int, default=526)
    controller.add_argument("--timeout", type=int, default=240)
    controller.add_argument("--hold-seconds", type=int, default=900)

    worker = sub.add_parser("worker")
    worker.add_argument("--node-id", required=True)
    worker.add_argument("--role", choices=("router", "forwarder"), required=True)
    worker.add_argument("--service", action="append", default=[])
    worker.add_argument("--bind", default="127.0.0.1")
    worker.add_argument("--local-port", type=int, default=17447)
    worker.add_argument("--target-address")
    worker.add_argument("--target-port", type=int, default=7447)
    worker.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    worker.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    worker.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    worker.add_argument("--issue-number", type=int, default=526)
    worker.add_argument("--timeout", type=int, default=960)

    args = parser.parse_args()
    if args.mode == "controller":
        raise SystemExit(controller_main(args))
    raise SystemExit(worker_main(args))


if __name__ == "__main__":
    main()
