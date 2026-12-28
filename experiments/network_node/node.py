#!/usr/bin/env python3
"""MatrixFlow Network Node v0.1: authenticated reverse-control link + FP4 task."""
import argparse, base64, hashlib, hmac, ipaddress, json, os, platform, socket, ssl, struct, time
MAX_FRAME = 1 << 20

def send_frame(sock, obj):
    raw = json.dumps(obj, separators=(",", ":")).encode()
    if len(raw) > MAX_FRAME: raise ValueError("frame too large")
    sock.sendall(struct.pack("!I", len(raw)) + raw)

def recv_exact(sock, n):
    chunks = []
    while n:
        b = sock.recv(n)
        if not b: raise ConnectionError("peer closed")
        chunks.append(b); n -= len(b)
    return b"".join(chunks)

def recv_frame(sock):
    n = struct.unpack("!I", recv_exact(sock, 4))[0]
    if n <= 0 or n > MAX_FRAME: raise ValueError("invalid frame length")
    return json.loads(recv_exact(sock, n))

def fp4_add(payload):
    """Add FP4 integer cells modulo 16, pack two nibbles per byte, report carries."""
    a, b = payload["a"], payload["b"]
    if len(a) != len(b) or len(a) > 65536: raise ValueError("invalid vector sizes")
    if any(not isinstance(x, int) or x < 0 or x > 15 for x in a + b):
        raise ValueError("FP4 cell outside 0..15")
    out = [(x + y) & 15 for x, y in zip(a, b)]
    packed = bytes((out[i] << 4) | (out[i + 1] if i + 1 < len(out) else 0)
                   for i in range(0, len(out), 2))
    return {"cells": len(out), "packed_hex": packed.hex(),
            "sha256": hashlib.sha256(packed).hexdigest(),
            "carry_count": sum(1 for x, y in zip(a, b) if x + y > 15)}

def tcp_exchange(payload, allowed_destinations):
    """One bounded TCP request/response to an exact, operator-approved IP:port."""
    destination = payload.get("destination")
    if not isinstance(destination, str) or destination not in allowed_destinations:
        raise PermissionError("destination is not in the node allowlist")
    host, port_text = destination.rsplit(":", 1)
    ipaddress.ip_address(host)
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError("invalid destination port")
    data = base64.b64decode(payload.get("data_b64", ""), validate=True)
    if len(data) > 65536:
        raise ValueError("TCP request exceeds 64 KiB")
    with socket.create_connection((host, port), timeout=3) as upstream:
        upstream.settimeout(3)
        upstream.sendall(data)
        upstream.shutdown(socket.SHUT_WR)
        chunks, total = [], 0
        while True:
            chunk = upstream.recv(min(8192, 65537 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > 65536:
                raise ValueError("TCP response exceeds 64 KiB")
    response = b"".join(chunks)
    return {"destination": destination, "bytes_sent": len(data),
            "bytes_received": len(response),
            "response_b64": base64.b64encode(response).decode(),
            "sha256": hashlib.sha256(response).hexdigest()}

def sign(secret, challenge):
    return hmac.new(secret.encode(), challenge.encode(), hashlib.sha256).hexdigest()

def inventory():
    return {"node": "matrixflow-network-node", "version": "0.1",
            "os": platform.platform(), "machine": platform.machine(),
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "hostname": socket.gethostname()}

def node_loop(args):
    while True:
        try:
            raw = socket.create_connection((args.controller, args.port), timeout=15)
            ctx = ssl.create_default_context(cafile=args.ca)
            with ctx.wrap_socket(raw, server_hostname=args.server_name or args.controller) as s:
                challenge = os.urandom(24).hex()
                send_frame(s, {"type": "hello", "node_id": args.node_id,
                    "challenge": challenge, "proof": sign(args.token, challenge),
                    "inventory": inventory()})
                if recv_frame(s).get("type") != "welcome":
                    raise RuntimeError("controller rejected handshake")
                while True:
                    msg = recv_frame(s); typ = msg.get("type")
                    if typ == "ping":
                        send_frame(s, {"type": "pong", "t": msg.get("t"), "node_id": args.node_id})
                    elif typ == "fp4_add":
                        send_frame(s, {"type": "fp4_result", "task_id": msg.get("task_id"),
                                       "result": fp4_add(msg["payload"])})
                    elif typ == "inventory":
                        send_frame(s, {"type": "inventory", "inventory": inventory()})
                    elif typ == "tcp_exchange":
                        try:
                            result = tcp_exchange(msg.get("payload", {}), set(args.allow_destination))
                            send_frame(s, {"type": "tcp_exchange_result",
                                           "task_id": msg.get("task_id"), "result": result})
                        except (ValueError, OSError, PermissionError) as exc:
                            send_frame(s, {"type": "error", "task_id": msg.get("task_id"),
                                           "error": str(exc)})
                    elif typ == "shutdown":
                        send_frame(s, {"type": "bye"}); return
                    else:
                        send_frame(s, {"type": "error", "error": "unknown operation"})
        except (OSError, ssl.SSLError, ConnectionError) as exc:
            print("RECONNECT", type(exc).__name__, flush=True)
            time.sleep(5)

def controller(args):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(args.cert, args.key)
    with socket.socket() as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.bind, args.port)); srv.listen(8)
        print(f"listening {args.bind}:{args.port}", flush=True)
        conn, _ = srv.accept()
        with ctx.wrap_socket(conn, server_side=True) as s:
            hello = recv_frame(s); challenge = hello.get("challenge", "")
            if hello.get("type") != "hello" or not hmac.compare_digest(
                hello.get("proof", ""), sign(args.token, challenge)):
                raise PermissionError("node authentication failed")
            send_frame(s, {"type": "welcome", "session": "mfn-1"})
            print("AUTHENTICATED", json.dumps(hello.get("inventory", {})), flush=True)
            send_frame(s, {"type": "ping", "t": time.time()})
            print("PING", recv_frame(s), flush=True)
            send_frame(s, {"type": "inventory"})
            print("INVENTORY", recv_frame(s), flush=True)
            a = [i % 16 for i in range(257)]
            b = [(i * 7) % 16 for i in range(257)]
            send_frame(s, {"type": "fp4_add", "task_id": "fp4-smoke-001",
                           "payload": {"a": a, "b": b}})
            got = recv_frame(s)
            expected = [(x + y) & 15 for x, y in zip(a, b)]
            packed = bytes((expected[i] << 4) | (expected[i + 1] if i + 1 < len(expected) else 0)
                           for i in range(0, len(expected), 2))
            assert got["type"] == "fp4_result"
            assert got["result"]["sha256"] == hashlib.sha256(packed).hexdigest()
            assert bytes.fromhex(got["result"]["packed_hex"]) == packed
            print("FP4_TASK_PASS", json.dumps({"cells": len(a), "bytes": len(packed),
                  "sha256": hashlib.sha256(packed).hexdigest()}), flush=True)
            tcp_data = b"MatrixFlow TCP forwarding smoke test"
            send_frame(s, {"type": "tcp_exchange", "task_id": "tcp-smoke-001",
                           "payload": {"destination": args.tcp_test_destination,
                                       "data_b64": base64.b64encode(tcp_data).decode()}})
            tcp_result = recv_frame(s)
            assert tcp_result["type"] == "tcp_exchange_result"
            reply = base64.b64decode(tcp_result["result"]["response_b64"], validate=True)
            assert reply == tcp_data.upper()
            assert tcp_result["result"]["sha256"] == hashlib.sha256(reply).hexdigest()
            print("TCP_FORWARD_PASS", json.dumps({"sent": len(tcp_data),
                  "received": len(reply), "sha256": hashlib.sha256(reply).hexdigest()}), flush=True)
            send_frame(s, {"type": "tcp_exchange", "task_id": "tcp-deny-001",
                           "payload": {"destination": "127.0.0.1:1",
                                       "data_b64": base64.b64encode(b"must be denied").decode()}})
            denied = recv_frame(s)
            assert denied["type"] == "error"
            assert "allowlist" in denied["error"]
            print("TCP_ALLOWLIST_BLOCK_PASS", flush=True)
            send_frame(s, {"type": "shutdown"})
            print("SHUTDOWN", recv_frame(s), flush=True)

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    n = sub.add_parser("node")
    n.add_argument("--controller", required=True); n.add_argument("--port", type=int, default=9443)
    n.add_argument("--token", required=True); n.add_argument("--node-id", default="arm64-node")
    n.add_argument("--ca", required=True); n.add_argument("--server-name")
    n.add_argument("--allow-destination", action="append", default=[])
    c = sub.add_parser("controller")
    c.add_argument("--bind", default="0.0.0.0"); c.add_argument("--port", type=int, default=9443)
    c.add_argument("--token", required=True); c.add_argument("--cert", required=True)
    c.add_argument("--key", required=True)
    c.add_argument("--tcp-test-destination", default="127.0.0.1:9000")
    args = p.parse_args()
    node_loop(args) if args.mode == "node" else controller(args)

if __name__ == "__main__":
    main()
