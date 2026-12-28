#!/usr/bin/env python3
"""Two remote GitHub Actions workers over a controller-routed WSS multiplexer.

The controller runs behind a temporary Cloudflare Quick Tunnel. Workers only
make outbound WSS connections. GitHub Actions OIDC tokens authenticate worker
and rendezvous identities; no shared bearer secret is written to issue comments.

This is an experimental TCP relay, not direct peer-to-peer IP connectivity.
"""
import argparse
import hashlib
import json
import os
import queue
import re
import socket
import socketserver
import ssl
import subprocess
import threading
import time
import urllib.parse
import urllib.request

import jwt
from jwt import PyJWKClient
from websockets.sync.server import serve

from tcp_mux import MuxTunnel
from tcp_mux_fabric import connect_allowed, local_forwarder, relay_bidirectional

API = "https://api.github.com"
ISSUE = 526
AUDIENCE_WORKER = "matrixflow-mhrf-worker"
AUDIENCE_RENDEZVOUS = "matrixflow-mhrf-rendezvous"
ISSUER = "https://token.actions.githubusercontent.com"
EXPECTED_NODES = {"mf-worker-a", "mf-worker-b"}
SERVICE_HOST = "127.0.0.1"
SERVICE_PORT = 19391
PROXY_PORT = 19392
PORT_ENDPOINT = (SERVICE_HOST, SERVICE_PORT)


class WebSocketByteStream:
    """Expose a WebSocket's binary messages as a socket-like byte stream."""

    def __init__(self, websocket, client_side=False):
        self.websocket = websocket
        self.client_side = client_side
        self.buffer = bytearray()
        self.send_lock = threading.Lock()
        self.recv_lock = threading.Lock()
        self.closed = threading.Event()

    def sendall(self, data):
        if self.closed.is_set():
            raise ConnectionError("WebSocket stream is closed")
        try:
            with self.send_lock:
                if self.client_side:
                    import websocket as websocket_client
                    self.websocket.send(data, opcode=websocket_client.ABNF.OPCODE_BINARY)
                else:
                    self.websocket.send(data)
        except Exception as exc:
            raise ConnectionError("WebSocket send failed") from exc

    def recv(self, size):
        if size <= 0:
            return b""
        with self.recv_lock:
            while not self.buffer:
                if self.closed.is_set():
                    return b""
                try:
                    frame = self.websocket.recv()
                except Exception as exc:
                    self.closed.set()
                    raise ConnectionError("WebSocket receive failed") from exc
                if frame is None:
                    self.closed.set()
                    return b""
                if not isinstance(frame, (bytes, bytearray)):
                    self.closed.set()
                    raise ValueError("multiplexer accepts binary WebSocket frames only")
                self.buffer.extend(frame)
            result = bytes(self.buffer[:size])
            del self.buffer[:size]
            return result

    def shutdown(self, how=socket.SHUT_RDWR):
        self.close()

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        try:
            self.websocket.close()
        except Exception:
            pass


class OIDCVerifier:
    def __init__(self, repository, run_id, ref, audience):
        self.repository = repository
        self.run_id = str(run_id)
        self.run_attempt = str(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
        self.ref = ref
        self.audience = audience
        self.jwks = PyJWKClient(ISSUER + "/.well-known/jwks", cache_keys=True)

    def verify(self, token):
        signing_key = self.jwks.get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token, signing_key, algorithms=["RS256"],
            audience=self.audience, issuer=ISSUER, leeway=10,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        if claims.get("repository") != self.repository:
            raise PermissionError("OIDC repository claim mismatch")
        if str(claims.get("run_id")) != self.run_id:
            raise PermissionError("OIDC workflow run claim mismatch")
        if str(claims.get("run_attempt", "1")) != self.run_attempt:
            raise PermissionError("OIDC workflow attempt claim mismatch")
        if claims.get("ref") != self.ref:
            raise PermissionError("OIDC ref claim mismatch")
        return claims


def oidc_token(audience):
    endpoint = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_url = endpoint + ("&" if "?" in endpoint else "?") + urllib.parse.urlencode(
        {"audience": audience}
    )
    request = urllib.request.Request(
        request_url,
        headers={"Authorization": "bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read())["value"]


def github_api(method, url, data=None):
    token = os.environ["GITHUB_TOKEN"]
    raw = None if data is None else json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=raw, method=method, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Remote-TCP-Fabric",
    })
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read()
        return json.loads(body) if body else {}


def comments_url():
    return f"{API}/repos/{os.environ['GITHUB_REPOSITORY']}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"


def publish_comment(marker, payload):
    github_api("POST",
        f"{API}/repos/{os.environ['GITHUB_REPOSITORY']}/issues/{ISSUE}/comments",
        {"body": marker + "\n" + json.dumps(payload, sort_keys=True)})


def fetch_comments():
    return github_api("GET", comments_url())


def session_marker():
    return str(os.environ["GITHUB_RUN_ID"]) + "-" + str(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))


def validate_rendezvous(comment, verifier):
    if comment.get("user", {}).get("login") != "github-actions[bot]":
        return None
    comment_body = comment.get("body", "")
    marker = f"<!-- MF-MUX-CF:{session_marker()} -->"
    if marker not in comment_body:
        return None
    try:
        payload = json.loads(comment_body.split(marker, 1)[1].strip())
        verifier.verify(payload["controller_oidc"])
        url = payload["url"]
        if not isinstance(url, str) or not re.fullmatch(
                r"https://[a-z0-9-]+\.trycloudflare\.com", url):
            return None
        return url
    except Exception:
        return None


def wait_for_rendezvous(timeout=100):
    verifier = OIDCVerifier(
        os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"],
        os.environ["GITHUB_REF"], AUDIENCE_RENDEZVOUS,
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for comment in fetch_comments():
            url = validate_rendezvous(comment, verifier)
            if url:
                print("AUTHENTICATED_RENDEZVOUS", url, flush=True)
                return url
        time.sleep(3)
    raise TimeoutError("no authenticated controller rendezvous was published")


class RemoteFabric:
    def __init__(self, repository, run_id, ref):
        self.verifier = OIDCVerifier(repository, run_id, ref, AUDIENCE_WORKER)
        self.sessions = {}
        self.lock = threading.RLock()
        self.allowed_routes = {
            ("mf-worker-a", "mf-worker-b"): {PORT_ENDPOINT},
            ("mf-worker-b", "mf-worker-a"): {PORT_ENDPOINT},
        }

    def route(self, source_node, metadata):
        if not isinstance(metadata, dict):
            raise TypeError("route metadata must be an object")
        target_node = metadata.get("target_node")
        host, port = metadata.get("host"), metadata.get("port")
        if (not isinstance(target_node, str) or target_node == source_node
                or not isinstance(host, str) or type(port) is not int):
            raise PermissionError("invalid remote route")
        endpoint = (host, port)
        if endpoint not in self.allowed_routes.get((source_node, target_node), set()):
            raise PermissionError("remote route is not allowlisted")
        with self.lock:
            target = self.sessions.get(target_node)
        if target is None or not target["ready"].wait(5):
            raise ConnectionError("target worker is not connected")
        target_mux = target.get("mux")
        if target_mux is None or target_mux._closed.is_set():
            raise ConnectionError("target worker tunnel is unavailable")
        remote_stream = target_mux.open_stream(
            {"host": host, "port": port}, timeout=10
        )
        local_end, bridge_end = socket.socketpair()
        threading.Thread(target=relay_bidirectional,
                         args=(bridge_end, remote_stream), daemon=True).start()
        return local_end

    def handler(self, websocket):
        node_id = None
        entry = None
        mux = None
        try:
            hello_raw = websocket.recv(timeout=25)
            if not isinstance(hello_raw, str):
                raise PermissionError("expected JSON authentication message")
            hello = json.loads(hello_raw)
            node_id = hello.get("node_id")
            if node_id not in EXPECTED_NODES:
                raise PermissionError("worker ID is not part of this test")
            self.verifier.verify(hello.get("oidc", ""))
            entry = {"mux": None, "ready": threading.Event()}
            with self.lock:
                if node_id in self.sessions:
                    raise PermissionError("duplicate worker identity")
                self.sessions[node_id] = entry
            websocket.send(json.dumps({"type": "welcome", "node_id": node_id}))
            transport = WebSocketByteStream(websocket, client_side=False)
            mux = MuxTunnel(
                transport,
                on_open=lambda metadata: self.route(node_id, metadata),
                stream_id_start=1,
            )
            entry["mux"] = mux
            entry["ready"].set()
            print("REMOTE_WORKER_AUTHENTICATED", node_id, flush=True)
            while not mux._closed.wait(0.25):
                pass
        except Exception as exc:
            print("REMOTE_WORKER_REJECTED", node_id, type(exc).__name__,
                  str(exc)[:180], flush=True)
        finally:
            if entry is not None:
                entry["ready"].set()
                with self.lock:
                    if self.sessions.get(node_id) is entry:
                        self.sessions.pop(node_id, None)
            if mux is not None:
                mux.close()
            else:
                try:
                    websocket.close()
                except Exception:
                    pass

    def both_connected(self):
        with self.lock:
            return all(name in self.sessions and
                       self.sessions[name]["ready"].is_set()
                       and self.sessions[name].get("mux") is not None
                       for name in EXPECTED_NODES)


def start_cloudflared(origin):
    process = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", origin, "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    lines = queue.Queue()

    def reader():
        for line in process.stdout:
            lines.put(line)

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.monotonic() + 60
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("cloudflared exited before tunnel became ready")
        try:
            line = lines.get(timeout=1)
        except queue.Empty:
            continue
        print("CLOUDFLARED", line.rstrip()[:300], flush=True)
        match = pattern.search(line)
        if match:
            return process, match.group(0)
    process.terminate()
    raise TimeoutError("cloudflared did not publish a Quick Tunnel URL")


def run_controller(args):
    repository = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    ref = os.environ["GITHUB_REF"]
    fabric = RemoteFabric(repository, run_id, ref)
    server = serve(
        fabric.handler, "127.0.0.1", args.port,
        ping_interval=20, ping_timeout=20, max_size=1024 * 1024,
        compression=None,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cloudflared, public_url = start_cloudflared(
        f"http://127.0.0.1:{args.port}"
    )
    try:
        # This token proves the rendezvous URL was published by an Actions job
        # in this exact repository/ref/run. It has a distinct audience and
        # cannot authenticate a worker connection.
        controller_token = oidc_token(AUDIENCE_RENDEZVOUS)
        publish_comment(
            f"<!-- MF-MUX-CF:{session_marker()} -->",
            {"run_id": run_id, "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
             "url": public_url,
             "controller_oidc": controller_token,
             "transport": "Cloudflare Quick Tunnel / WebSocket"},
        )
        print("REMOTE_CONTROLLER_PUBLISHED", public_url, flush=True)
        deadline = time.monotonic() + args.duration
        both_logged = False
        while time.monotonic() < deadline:
            if fabric.both_connected() and not both_logged:
                print("BOTH_REMOTE_WORKERS_CONNECTED", flush=True)
                both_logged = True
            time.sleep(0.5)
        if not both_logged:
            raise TimeoutError("both remote workers never connected")
    finally:
        server.shutdown()
        server.server_close()
        cloudflared.terminate()
        try:
            cloudflared.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cloudflared.kill()
        with fabric.lock:
            sessions = list(fabric.sessions.values())
        for entry in sessions:
            mux = entry.get("mux")
            if mux is not None:
                mux.close()


class UpperHandler(socketserver.BaseRequestHandler):
    def handle(self):
        chunks = []
        while True:
            data = self.request.recv(32768)
            if not data:
                break
            chunks.append(data)
        self.request.sendall(b"".join(chunks).upper())


class EchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def exercise(proxy_port, node_id, index, timeout=85):
    peer = "mf-worker-b" if node_id == "mf-worker-a" else "mf-worker-a"
    payload = (f"MatrixFlow {node_id} to {peer} stream {index}:".encode()
               + bytes(range(256)) * 128)
    expected = payload.upper()
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as stream:
                stream.settimeout(12)
                stream.sendall(payload)
                stream.shutdown(socket.SHUT_WR)
                chunks = []
                while True:
                    chunk = stream.recv(32768)
                    if not chunk:
                        break
                    chunks.append(chunk)
            actual = b"".join(chunks)
            if actual != expected:
                raise AssertionError("remote TCP response mismatch")
            digest = hashlib.sha256(actual).hexdigest()
            return {"worker": node_id, "stream": index,
                    "bytes": len(actual), "sha256": digest}
        except (OSError, TimeoutError, AssertionError) as exc:
            last_error = exc
            time.sleep(0.5)
    raise TimeoutError(f"{node_id} could not reach {peer}: {last_error}")


def publish_worker_status(node_id, results):
    marker = f"<!-- MF-MUX-STATUS:{session_marker()}:{node_id} -->"
    publish_comment(marker, {"run_id": session_marker(), "node_id": node_id,
                             "status": "pass", "streams": results})


def wait_for_both_workers(timeout=60):
    markers = {
        f"<!-- MF-MUX-STATUS:{session_marker()}:mf-worker-a -->",
        f"<!-- MF-MUX-STATUS:{session_marker()}:mf-worker-b -->",
    }
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = set()
        for comment in fetch_comments():
            if comment.get("user", {}).get("login") != "github-actions[bot]":
                continue
            body = comment.get("body", "")
            for marker in markers:
                if marker in body and '"status": "pass"' in body:
                    found.add(marker)
        if found == markers:
            return
        time.sleep(2)
    raise TimeoutError("both workers did not publish successful summaries")


def run_worker(args):
    rendezvous = wait_for_rendezvous(timeout=args.rendezvous_timeout)
    ws_url = rendezvous.replace("https://", "wss://", 1) + "/mux"
    oidc = oidc_token(AUDIENCE_WORKER)

    echo = EchoServer((SERVICE_HOST, SERVICE_PORT), UpperHandler)
    threading.Thread(target=echo.serve_forever, daemon=True).start()
    websocket = None
    mux = None
    forward_thread = None
    try:
        import websocket as websocket_client
        websocket = websocket_client.create_connection(
            ws_url, timeout=20, enable_multithread=True,
            sslopt={"cert_reqs": ssl.CERT_REQUIRED},
        )
        websocket.send(json.dumps({"type": "hello", "node_id": args.node_id,
                                   "oidc": oidc}))
        welcome = json.loads(websocket.recv())
        if welcome.get("type") != "welcome" or welcome.get("node_id") != args.node_id:
            raise PermissionError("controller rejected WSS worker")
        websocket.settimeout(None)
        transport = WebSocketByteStream(websocket, client_side=True)
        mux = MuxTunnel(
            transport,
            on_open=lambda metadata: connect_allowed(
                metadata, {PORT_ENDPOINT}
            ),
            stream_id_start=2,
        )
        print("WSS_WORKER_CONNECTED", args.node_id, flush=True)
        ready, errors = threading.Event(), []
        forward_thread = threading.Thread(
            target=local_forwarder,
            args=(mux, "127.0.0.1", PROXY_PORT, args.target_node,
                  SERVICE_HOST, SERVICE_PORT, ready, errors),
            daemon=True,
        )
        forward_thread.start()
        if not ready.wait(5) or errors:
            raise RuntimeError("local proxy did not start")

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda index: exercise(PROXY_PORT, args.node_id, index),
                (1, 2),
            ))
        print("REMOTE_RUNNER_TCP_STREAMS_PASS", json.dumps(results), flush=True)
        publish_worker_status(args.node_id, results)
        wait_for_both_workers(timeout=args.peer_completion_timeout)
        print("TWO_REMOTE_WORKERS_BIDIRECTIONAL_PASS", args.node_id, flush=True)
    finally:
        if mux is not None:
            mux.close()
        elif websocket is not None:
            websocket.close()
        echo.shutdown()
        echo.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    controller = sub.add_parser("controller")
    controller.add_argument("--port", type=int, default=8765)
    controller.add_argument("--duration", type=int, default=170)
    worker = sub.add_parser("worker")
    worker.add_argument("--node-id", choices=sorted(EXPECTED_NODES), required=True)
    worker.add_argument("--target-node", choices=sorted(EXPECTED_NODES), required=True)
    worker.add_argument("--rendezvous-timeout", type=int, default=100)
    worker.add_argument("--peer-completion-timeout", type=int, default=60)
    args = parser.parse_args()
    if args.mode == "controller":
        run_controller(args)
    else:
        if args.node_id == args.target_node:
            parser.error("worker cannot route to itself")
        run_worker(args)


if __name__ == "__main__":
    main()
