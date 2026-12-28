#!/usr/bin/env python3
"""MatrixFlow stable virtual worker addresses with a bounded Slurm TCP port map.

This is an application-level TCP overlay over the authenticated reverse-link
MuxTunnel, not a general IP router. Each machine binds the same 127/8 virtual
addresses locally; a per-worker listener maps selected virtual destinations to
an authenticated peer's explicit loopback service port.
"""
import argparse
import hashlib
import json
import os
import socket
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from tcp_mux import MuxTunnel
from reverse_tcp_bridge import (
    BridgeController, connect_websocket_retry, find_rendezvous,
    recv_frame, send_frame, token_proof, publish_rendezvous,
)

SLURMCTLD_PORT = 6817
SLURMD_PORT = 6818
SRUN_PORTS = tuple(range(6820, 6826))
CONTROLLER_SERVICE_PORTS = frozenset((SLURMCTLD_PORT, *SRUN_PORTS))
WORKER_SERVICE_PORTS = frozenset((SLURMD_PORT,))
ALLOWED_SLURM_PORTS = CONTROLLER_SERVICE_PORTS | WORKER_SERVICE_PORTS

# Stable per-cluster virtual addresses. They are local loopback aliases on
# every worker, not public or routable addresses.
VIRTUAL_ADDRESSES = {
    "worker-01": "127.64.0.11",
    "worker-02": "127.64.0.12",
}

# First two-node topology: worker-01 hosts slurmctld/srun; worker-02 is compute.
PORT_ROUTE_POLICY = {
    ("worker-01", "worker-02"): WORKER_SERVICE_PORTS,
    ("worker-02", "worker-01"): CONTROLLER_SERVICE_PORTS,
}


@dataclass(frozen=True)
class PortSpec:
    bind_ip: str
    bind_port: int
    target_worker: str
    target_port: int

    def validate(self):
        socket.inet_aton(self.bind_ip)
        if not (1 <= self.bind_port <= 65535):
            raise ValueError("virtual bind port outside 1..65535")
        if self.target_port not in ALLOWED_SLURM_PORTS:
            raise PermissionError("target port is outside the Slurm pilot allowlist")
        if self.bind_port != self.target_port:
            raise ValueError("virtual mapping must preserve the destination port")
        if self.target_worker not in VIRTUAL_ADDRESSES:
            raise ValueError("unknown target worker")
        return self


def relay_bidirectional(left, right):
    """Copy both TCP directions and preserve half-close."""
    def pump(source, destination):
        try:
            while True:
                data = source.recv(64 * 1024)
                if not data:
                    break
                destination.sendall(data)
        except OSError:
            pass
        finally:
            try:
                destination.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    t1 = threading.Thread(target=pump, args=(left, right), daemon=True)
    t2 = threading.Thread(target=pump, args=(right, left), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for endpoint in (left, right):
        try:
            endpoint.close()
        except OSError:
            pass


class VirtualTCPPortProxy:
    """Listen on a stable local virtual address and route to a named peer port."""

    def __init__(self, mux, spec, connect_timeout=15):
        self.mux = mux
        self.spec = spec.validate()
        self.connect_timeout = connect_timeout
        self.listener = None
        self.thread = None
        self.closed = threading.Event()
        self.active = set()
        self.active_lock = threading.Lock()

    def start(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((self.spec.bind_ip, self.spec.bind_port))
            listener.listen(32)
            listener.settimeout(0.25)
        except Exception:
            listener.close()
            raise
        self.listener = listener
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()
        print("VIRTUAL_PORT_LISTEN", self.spec.bind_ip, self.spec.bind_port,
              "->", self.spec.target_worker, self.spec.target_port, flush=True)
        return self

    def _accept_loop(self):
        while not self.closed.is_set() and not self.mux._closed.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            handler = threading.Thread(target=self._handle, args=(client,), daemon=True)
            with self.active_lock:
                self.active.add(handler)
            handler.start()

    def _handle(self, client):
        try:
            stream = self.mux.open_stream(
                {"kind": "slurm_port_route",
                 "target_worker": self.spec.target_worker,
                 "port": self.spec.target_port},
                timeout=self.connect_timeout,
            )
            relay_bidirectional(client, stream)
        except (OSError, ValueError, PermissionError, TimeoutError,
                ConnectionError) as exc:
            print("VIRTUAL_PORT_ROUTE_ERROR",
                  self.spec.bind_ip, self.spec.bind_port,
                  type(exc).__name__, str(exc)[:180], flush=True)
            try:
                client.close()
            except OSError:
                pass
        finally:
            current = threading.current_thread()
            with self.active_lock:
                self.active.discard(current)

    def close(self):
        self.closed.set()
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass
        if self.thread is not None:
            self.thread.join(timeout=2)


class SlurmVirtualPortController(BridgeController):
    """Controller which enforces the exact directed worker/port policy."""

    def route_open(self, source, metadata):
        if not isinstance(metadata, dict):
            raise TypeError("port route metadata must be an object")
        if metadata.get("kind") != "slurm_port_route":
            return super().route_open(source, metadata)

        target = metadata.get("target_worker")
        port = metadata.get("port")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid target TCP port")
        allowed = PORT_ROUTE_POLICY.get((source, target), frozenset())
        if port not in allowed:
            raise PermissionError("worker/target/port tuple is not allowlisted")

        with self.lock:
            if self.route_count >= 64:
                raise PermissionError("virtual TCP route quota exceeded")
            self.route_count += 1
            peer = self.muxes.get(target)
        if peer is None:
            raise ConnectionError("target worker is not connected")
        print("SLURM_PORT_ROUTE", source, "->", target, port, flush=True)
        return peer.open_stream(
            {"kind": "slurm_service_port", "port": port}, timeout=15
        )


def connect_slurm_service(metadata, service_host, allowed_ports):
    if (not isinstance(metadata, dict)
            or metadata.get("kind") != "slurm_service_port"):
        raise PermissionError("only Slurm pilot service ports are accepted")
    port = metadata.get("port")
    if type(port) is not int or port not in allowed_ports:
        raise PermissionError("target worker port is not in its local allowlist")
    return socket.create_connection((service_host, port), timeout=10)


def port_specs_for_worker(node_id):
    if node_id == "worker-01":
        return [
            PortSpec(VIRTUAL_ADDRESSES["worker-02"], SLURMD_PORT,
                     "worker-02", SLURMD_PORT)
        ]
    if node_id == "worker-02":
        return [
            PortSpec(VIRTUAL_ADDRESSES["worker-01"], port,
                     "worker-01", port)
            for port in sorted(CONTROLLER_SERVICE_PORTS)
        ]
    raise ValueError("unsupported worker ID for the two-node Slurm pilot")


def service_ports_for_worker(node_id):
    if node_id == "worker-01":
        return CONTROLLER_SERVICE_PORTS
    if node_id == "worker-02":
        return WORKER_SERVICE_PORTS
    raise ValueError("unsupported worker ID for the two-node Slurm pilot")


class PrefixEchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        parts = []
        while True:
            data = self.request.recv(32768)
            if not data:
                break
            parts.append(data)
        banner = self.server.banner
        self.request.sendall(banner + b"".join(parts).upper())


class EchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_test_services(node_id, host, ports):
    servers = []
    for port in sorted(ports):
        server = EchoServer((host, port), PrefixEchoHandler)
        server.banner = (f"{node_id}:{port}:".encode("ascii"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    return servers


def exercise_virtual_port(spec, source_node, timeout=20):
    payload = (f"MatrixFlow virtual TCP {source_node} -> "
               f"{spec.target_worker}:{spec.target_port}|".encode("ascii")
               + bytes(range(256)) * 32)
    expected = (f"{spec.target_worker}:{spec.target_port}:".encode("ascii")
                + payload.upper())
    with socket.create_connection((spec.bind_ip, spec.bind_port),
                                  timeout=timeout) as connection:
        connection.settimeout(timeout)
        connection.sendall(payload)
        connection.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = connection.recv(32768)
            if not chunk:
                break
            chunks.append(chunk)
    actual = b"".join(chunks)
    if actual != expected:
        raise AssertionError(
            f"virtual route mismatch for {spec.bind_ip}:{spec.bind_port}"
        )
    digest = hashlib.sha256(actual).hexdigest()
    return {
        "worker": source_node,
        "virtual_address": spec.bind_ip,
        "virtual_port": spec.bind_port,
        "target_worker": spec.target_worker,
        "target_port": spec.target_port,
        "bytes": len(actual),
        "sha256": digest,
    }


def send_report(mux, worker_id, result):
    report_id = f"{worker_id}-port-{result['target_port']}"
    report = mux.open_stream(
        {"kind": "report", "report_id": report_id, "result": "PASS",
         "bytes": result["bytes"], "sha256": result["sha256"]},
        timeout=10,
    )
    report.close()
    print("SLURM_VIRTUAL_PORT_PASS", json.dumps(result, sort_keys=True), flush=True)


def run_virtual_worker_session(url, github_token, repo, run_id, node_id,
                               service_host="127.0.0.1", timeout=180):
    allowed_ports = service_ports_for_worker(node_id)
    specs = port_specs_for_worker(node_id)
    ws = None
    mux = None
    proxies = []
    try:
        ws = connect_websocket_retry(url, timeout=min(45, timeout))
        challenge = recv_frame(ws)
        nonce = challenge.get("nonce")
        if challenge.get("type") != "challenge" or not isinstance(nonce, str) or len(nonce) != 48:
            raise PermissionError("controller challenge is invalid")
        send_frame(ws, {
            "type": "hello", "node_id": node_id, "repo": repo,
            "run_id": str(run_id), "github_token": github_token,
            "proof": token_proof(github_token, nonce, node_id, str(run_id)),
        })
        welcome = recv_frame(ws)
        if welcome.get("type") != "welcome" or welcome.get("worker") != node_id:
            raise PermissionError("controller did not authorize worker session")
        mux = MuxTunnel(
            ws,
            on_open=lambda metadata: connect_slurm_service(
                metadata, service_host, allowed_ports
            ),
            stream_id_start=2,
        )
        for spec in specs:
            proxies.append(VirtualTCPPortProxy(mux, spec).start())

        # All permitted port mappings for this worker are exercised in parallel.
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            results = list(pool.map(
                lambda spec: exercise_virtual_port(spec, node_id), specs
            ))
        for result in results:
            send_report(mux, node_id, result)
        print("SLURM_VIRTUAL_PORT_WORKER_PASS", node_id,
              json.dumps(results, sort_keys=True), flush=True)

        if not mux._closed.wait(timeout):
            raise TimeoutError("controller did not close the virtual-port session")
        return results
    finally:
        for proxy in proxies:
            proxy.close()
        if mux is not None:
            mux.close()
        elif ws is not None:
            ws.close()


def controller_main(args):
    workers = ["worker-01", "worker-02"]
    routes = {"worker-01": "worker-02", "worker-02": "worker-01"}
    expected_reports = len(CONTROLLER_SERVICE_PORTS) + len(WORKER_SERVICE_PORTS)
    controller = SlurmVirtualPortController(
        workers, args.repo, args.run_id, args.branch, args.head_sha,
        source_workers=workers, routes=routes,
        expected_reports=expected_reports, bind=args.bind, port=args.port,
    )
    controller.start()
    publish_rendezvous(
        args.public_url, args.github_token, args.repo, args.run_id,
        args.issue_number, workers, args.timeout + 60, args.branch, args.head_sha,
    )
    print("SLURM_VIRTUAL_CONTROLLER_READY", controller.port,
          "expected_reports", expected_reports, flush=True)
    try:
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("both virtual-port workers did not authenticate")
        if not controller.result.wait(args.timeout):
            raise TimeoutError(
                f"received {len(controller.result_record)} of "
                f"{controller.expected_reports} virtual-port reports"
            )
        print("SLURM_VIRTUAL_PORTS_ALL_PASS",
              json.dumps(controller.result_record, sort_keys=True), flush=True)
        return 0
    finally:
        controller.close()


def worker_main(args):
    url = find_rendezvous(
        args.github_token, args.repo, args.run_id, args.issue_number, args.timeout
    )
    # These synthetic local services occupy only the exact pilot port allowlist.
    servers = start_test_services(
        args.node_id, args.service_host, service_ports_for_worker(args.node_id)
    )
    try:
        run_virtual_worker_session(
            url, args.github_token, args.repo, args.run_id,
            args.node_id, args.service_host, args.timeout,
        )
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def local_test():
    repo, run_id = "local/matrixflow-slurm-port-test", "local-port-run"
    token_prefix = "local-matrixflow-port-token-"
    service_hosts = {
        "worker-01": VIRTUAL_ADDRESSES["worker-01"],
        "worker-02": VIRTUAL_ADDRESSES["worker-02"],
    }
    services = []
    for worker in ("worker-01", "worker-02"):
        services.extend(start_test_services(
            worker, service_hosts[worker], service_ports_for_worker(worker)
        ))

    controller = SlurmVirtualPortController(
        ["worker-01", "worker-02"], repo, run_id, "local", "local-sha",
        source_workers=["worker-01", "worker-02"],
        routes={"worker-01": "worker-02", "worker-02": "worker-01"},
        expected_reports=len(CONTROLLER_SERVICE_PORTS) + len(WORKER_SERVICE_PORTS),
        auth_validator=lambda *args: None, port=0,
    )
    port = controller.start()
    url = f"ws://127.0.0.1:{port}/mfrpc"
    errors, results = [], {}

    def run_worker(node_id):
        try:
            results[node_id] = run_virtual_worker_session(
                url, token_prefix + node_id + "-x" * 40,
                repo, run_id, node_id, service_hosts[node_id], timeout=45,
            )
        except Exception as exc:
            errors.append((node_id, repr(exc)))

    threads = [
        threading.Thread(target=run_worker, args=("worker-01",), daemon=True),
        threading.Thread(target=run_worker, args=("worker-02",), daemon=True),
    ]
    try:
        for thread in threads:
            thread.start()
        if not controller.ready.wait(15):
            raise AssertionError("virtual-port workers did not authenticate")
        if not controller.result.wait(40):
            raise AssertionError(
                f"controller received {len(controller.result_record)} of "
                f"{controller.expected_reports} reports"
            )
        reports = controller.result_record
        assert len(reports) == 7, reports
        assert {row["source"] for row in reports.values()} == {
            "worker-01", "worker-02"
        }
        assert all(row["bytes"] > 8000 for row in reports.values())
        assert all(len(row["sha256"]) == 64 for row in reports.values())
        print("SLURM_VIRTUAL_PORT_LOCAL_INTEGRATION_PASS",
              json.dumps(reports, sort_keys=True), flush=True)
    finally:
        controller.close()
        for thread in threads:
            thread.join(10)
        for server in services:
            server.shutdown()
            server.server_close()

    assert all(not thread.is_alive() for thread in threads), "worker thread did not stop"
    assert not errors, "virtual-port worker errors: " + repr(errors)
    assert len(results["worker-01"]) == 1
    assert len(results["worker-02"]) == 6
    print("SLURM_VIRTUAL_PORT_TWO_WORKER_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    local = sub.add_parser("local-test")
    controller = sub.add_parser("controller")
    controller.add_argument("--bind", default="127.0.0.1")
    controller.add_argument("--port", type=int, default=8765)
    controller.add_argument("--timeout", type=int, default=180)
    controller.add_argument("--public-url", required=True)
    controller.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    controller.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    controller.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    controller.add_argument("--branch", default=os.getenv("GITHUB_REF_NAME"))
    controller.add_argument("--head-sha", default=os.getenv("GITHUB_SHA"))
    controller.add_argument("--issue-number", type=int, default=526)

    worker = sub.add_parser("worker")
    worker.add_argument("--node-id", choices=("worker-01", "worker-02"), required=True)
    worker.add_argument("--service-host", default="127.0.0.1")
    worker.add_argument("--timeout", type=int, default=180)
    worker.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    worker.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    worker.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    worker.add_argument("--issue-number", type=int, default=526)

    args = parser.parse_args()
    if args.mode == "local-test":
        local_test()
    elif args.mode == "controller":
        if not all((args.github_token, args.repo, args.run_id,
                    args.branch, args.head_sha)):
            parser.error("controller requires GitHub token, repo, run, branch, and SHA")
        raise SystemExit(controller_main(args))
    else:
        if not all((args.github_token, args.repo, args.run_id)):
            parser.error("worker requires GitHub token, repo, and run ID")
        worker_main(args)


if __name__ == "__main__":
    main()
