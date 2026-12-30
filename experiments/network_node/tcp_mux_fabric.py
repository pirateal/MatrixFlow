#!/usr/bin/env python3
"""MatrixFlow reverse-link TCP fabric: controller-routed streams between workers.

Workers establish outbound, certificate-verified TLS sessions. The existing
MuxTunnel carries multiple TCP byte streams over each authenticated session.
The controller routes an OPEN only when its source/target/IP/port tuple is
explicitly configured. A worker can connect inbound streams only to its own
operator-allowlisted IP-literal destinations.

This is a transport experiment, not a VPN or general-purpose IP router.
"""
import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import platform
import secrets
import socket
import socketserver
import ssl
import struct
import threading
import time

from tcp_mux import MuxTunnel

MAX_CONTROL_FRAME = 1 << 20


def tune_tcp_socket(sock):
    """Apply low-latency TCP settings before TLS wraps the socket.

    TCP_NODELAY avoids Nagle delays for small OPEN/ACK/heartbeat frames.
    Keepalive is a secondary dead-peer detector; Mux PING remains authoritative.
    Unsupported platform-specific keepalive knobs are safely skipped.
    """
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option, value in (
        ("TCP_KEEPIDLE", 30),
        ("TCP_KEEPINTVL", 10),
        ("TCP_KEEPCNT", 3),
    ):
        number = getattr(socket, option, None)
        if number is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, number, value)
            except OSError:
                pass


def send_frame(sock, obj):
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if not raw or len(raw) > MAX_CONTROL_FRAME:
        raise ValueError("invalid control frame size")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_exact(sock, size):
    parts = []
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("TLS reverse link closed")
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def recv_frame(sock):
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if size < 2 or size > MAX_CONTROL_FRAME:
        raise ValueError("invalid control frame length")
    return json.loads(recv_exact(sock, size))


def proof(token, challenge):
    return hmac.new(token.encode("utf-8"), challenge.encode("utf-8"),
                    hashlib.sha256).hexdigest()


def inventory():
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "hostname": socket.gethostname(),
    }


def parse_endpoint(value):
    """Parse an IP-literal endpoint written as IPv4:port or [IPv6]:port."""
    if value.startswith("["):
        close = value.find("]")
        if close < 0 or value[close + 1:close + 2] != ":":
            raise ValueError("IPv6 endpoint must be [address]:port")
        host, port_text = value[1:close], value[close + 2:]
    else:
        host, port_text = value.rsplit(":", 1)
    address = str(ipaddress.ip_address(host))
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError("port outside 1..65535")
    return address, port


def connect_allowed(metadata, allowed):
    if not isinstance(metadata, dict):
        raise TypeError("stream metadata must be an object")
    host, port = metadata.get("host"), metadata.get("port")
    if not isinstance(host, str) or type(port) is not int:
        raise ValueError("stream destination must contain an IP and integer port")
    endpoint = (str(ipaddress.ip_address(host)), port)
    if not 1 <= port <= 65535 or endpoint not in allowed:
        raise PermissionError("worker destination is not allowlisted")
    return socket.create_connection(endpoint, timeout=5)


def relay_bidirectional(left, right):
    """Copy both directions and preserve TCP half-close semantics."""
    def pump(source, destination):
        try:
            while True:
                chunk = source.recv(64 * 1024)
                if not chunk:
                    break
                destination.sendall(chunk)
        except OSError:
            pass
        finally:
            try:
                destination.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    a = threading.Thread(target=pump, args=(left, right), daemon=True)
    b = threading.Thread(target=pump, args=(right, left), daemon=True)
    a.start()
    b.start()
    a.join()
    b.join()
    for sock in (left, right):
        try:
            sock.close()
        except OSError:
            pass


class FabricController:
    """TLS listener and authenticated worker registry."""

    def __init__(self, bind, port, token, cert, key, allow_routes):
        self.bind, self.port, self.token = bind, port, token
        self.allow_routes = dict(allow_routes)
        self.lock = threading.RLock()
        self.sessions = {}
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(cert, key)
        fabric = self

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                fabric.handle_worker(self.request)

        self.server = Server((bind, port), Handler)
        self.server.fabric = self
        self.thread = None

    @property
    def address(self):
        return self.server.server_address

    def start(self):
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        return self

    def wait_for_workers(self, worker_ids, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                ready = all(
                    node in self.sessions and self.sessions[node]["ready"].is_set()
                    and self.sessions[node].get("mux") is not None
                    for node in worker_ids
                )
            if ready:
                return True
            time.sleep(0.05)
        return False

    def handle_worker(self, raw):
        tls = None
        mux = None
        node_id = None
        entry = None
        try:
            tune_tcp_socket(raw)
            tls = self.context.wrap_socket(raw, server_side=True)
            tls.settimeout(15)
            hello = recv_frame(tls)
            node_id = hello.get("node_id")
            challenge = hello.get("challenge", "")
            expected = proof(self.token, challenge) if isinstance(challenge, str) else ""
            if (hello.get("type") != "hello" or not isinstance(node_id, str)
                    or not node_id or len(node_id) > 64
                    or not hmac.compare_digest(str(hello.get("proof", "")), expected)):
                raise PermissionError("worker authentication failed")

            entry = {"mux": None, "ready": threading.Event(),
                     "inventory": hello.get("inventory", {})}
            with self.lock:
                if node_id in self.sessions:
                    raise PermissionError("worker ID is already connected")
                self.sessions[node_id] = entry

            send_frame(tls, {"type": "welcome", "session": "mhrf-tcp-mux-v1"})
            tls.settimeout(None)
            mux = MuxTunnel(
                tls,
                on_open=lambda metadata: self.route(node_id, metadata),
                stream_id_start=1,
            )
            entry["mux"] = mux
            entry["ready"].set()
            print("WORKER_AUTHENTICATED", node_id,
                  json.dumps(entry["inventory"], sort_keys=True), flush=True)
            while not mux._closed.wait(0.25):
                pass
        except (OSError, ssl.SSLError, ValueError, KeyError,
                PermissionError, ConnectionError) as exc:
            print("WORKER_LINK_CLOSED", node_id, type(exc).__name__,
                  str(exc)[:160], flush=True)
        finally:
            if entry is not None:
                entry["ready"].set()
                with self.lock:
                    if self.sessions.get(node_id) is entry:
                        self.sessions.pop(node_id, None)
            if mux is not None:
                mux.close()
            elif tls is not None:
                try:
                    tls.close()
                except OSError:
                    pass

    def route(self, source_node, metadata):
        if not isinstance(metadata, dict):
            raise TypeError("route metadata must be an object")
        target_node = metadata.get("target_node")
        host = metadata.get("host")
        port = metadata.get("port")
        if (not isinstance(target_node, str) or target_node == source_node
                or not isinstance(host, str) or type(port) is not int):
            raise PermissionError("invalid worker route")
        endpoint = (str(ipaddress.ip_address(host)), port)
        if not 1 <= port <= 65535:
            raise ValueError("invalid destination port")
        if endpoint not in self.allow_routes.get((source_node, target_node), set()):
            raise PermissionError("source/target/destination route is not allowlisted")

        with self.lock:
            target = self.sessions.get(target_node)
        if target is None or not target["ready"].wait(5):
            raise ConnectionError("target worker is not connected")
        target_mux = target.get("mux")
        if target_mux is None or target_mux._closed.is_set():
            raise ConnectionError("target worker tunnel is unavailable")

        # This OPEN travels down the target worker's own outbound TLS session.
        remote_stream = target_mux.open_stream(
            {"host": endpoint[0], "port": endpoint[1]}, timeout=10
        )
        local_end, bridge_end = socket.socketpair()
        threading.Thread(target=relay_bidirectional,
                         args=(bridge_end, remote_stream), daemon=True).start()
        return local_end

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for entry in sessions:
            mux = entry.get("mux")
            if mux is not None:
                mux.close()


def local_forwarder(mux, bind, port, target_node, target_host, target_port,
                    ready, errors):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((bind, port))
        listener.listen(32)
        listener.settimeout(0.25)
        ready.set()
        print("LOCAL_FORWARD_LISTEN", listener.getsockname(), "->",
              target_node, f"{target_host}:{target_port}", flush=True)
        metadata = {"target_node": target_node,
                    "host": target_host, "port": target_port}
        while not mux._closed.is_set():
            try:
                client, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            def handle(connection):
                try:
                    stream = mux.open_stream(metadata, timeout=10)
                    relay_bidirectional(connection, stream)
                except (OSError, ValueError, PermissionError, TimeoutError,
                        ConnectionError) as exc:
                    print("LOCAL_FORWARD_ERROR", type(exc).__name__,
                          str(exc)[:160], flush=True)
                    try:
                        connection.close()
                    except OSError:
                        pass

            threading.Thread(target=handle, args=(client,), daemon=True).start()
    except Exception as exc:
        errors.append(exc)
        ready.set()
    finally:
        listener.close()


def run_worker(args):
    allowed = {parse_endpoint(item) for item in args.allow_destination}
    if not allowed:
        raise SystemExit("worker requires at least one --allow-destination")
    while True:
        mux = None
        try:
            raw = socket.create_connection((args.controller, args.port), timeout=15)
            tune_tcp_socket(raw)
            context = ssl.create_default_context(cafile=args.ca)
            tls = context.wrap_socket(
                raw, server_hostname=args.server_name or args.controller
            )
            challenge = secrets.token_hex(24)
            send_frame(tls, {
                "type": "hello", "node_id": args.node_id,
                "challenge": challenge, "proof": proof(args.token, challenge),
                "inventory": inventory(),
            })
            welcome = recv_frame(tls)
            if welcome.get("type") != "welcome":
                raise PermissionError("controller rejected worker")
            tls.settimeout(None)
            mux = MuxTunnel(
                tls,
                on_open=lambda metadata: connect_allowed(metadata, allowed),
                stream_id_start=2,
            )
            print("MUX_AUTHENTICATED", args.node_id, flush=True)

            ready, errors = threading.Event(), []
            forward_thread = threading.Thread(
                target=local_forwarder,
                args=(mux, args.listen_bind, args.listen_port, args.target_node,
                      args.target_host, args.target_port, ready, errors),
                daemon=True,
            )
            forward_thread.start()
            if not ready.wait(5):
                raise TimeoutError("local forwarder did not start")
            if errors:
                raise errors[0]
            while not mux._closed.wait(0.25):
                pass
            forward_thread.join(timeout=1)
        except (OSError, ssl.SSLError, ValueError, PermissionError,
                ConnectionError, TimeoutError) as exc:
            print("WORKER_RECONNECT", args.node_id, type(exc).__name__,
                  str(exc)[:160], flush=True)
        finally:
            if mux is not None:
                mux.close()
        time.sleep(args.reconnect_seconds)


def parse_route(value):
    # source:target=IP:PORT
    pair, endpoint = value.split("=", 1)
    source, target = pair.split(":", 1)
    if not source or not target or source == target:
        raise ValueError("route must be source:target=IP:PORT")
    return (source, target), parse_endpoint(endpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    controller = sub.add_parser("controller")
    controller.add_argument("--bind", default="0.0.0.0")
    controller.add_argument("--port", type=int, default=9444)
    controller.add_argument("--token", required=True)
    controller.add_argument("--cert", required=True)
    controller.add_argument("--key", required=True)
    controller.add_argument("--allow-route", action="append", default=[])

    worker = sub.add_parser("worker")
    worker.add_argument("--controller", required=True)
    worker.add_argument("--port", type=int, default=9444)
    worker.add_argument("--token", required=True)
    worker.add_argument("--node-id", required=True)
    worker.add_argument("--ca", required=True)
    worker.add_argument("--server-name")
    worker.add_argument("--allow-destination", action="append", default=[])
    worker.add_argument("--listen-bind", default="127.0.0.1")
    worker.add_argument("--listen-port", type=int, required=True)
    worker.add_argument("--target-node", required=True)
    worker.add_argument("--target-host", required=True)
    worker.add_argument("--target-port", type=int, required=True)
    worker.add_argument("--reconnect-seconds", type=float, default=2)

    args = parser.parse_args()
    if args.mode == "worker":
        run_worker(args)
        return

    routes = {}
    for value in args.allow_route:
        pair, endpoint = parse_route(value)
        routes.setdefault(pair, set()).add(endpoint)
    if not routes:
        parser.error("controller requires at least one --allow-route")
    fabric = FabricController(args.bind, args.port, args.token, args.cert,
                              args.key, routes).start()
    print("FABRIC_CONTROLLER_LISTEN", fabric.address, flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        fabric.close()


if __name__ == "__main__":
    main()
