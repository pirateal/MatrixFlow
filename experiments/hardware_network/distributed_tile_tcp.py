#!/usr/bin/env python3
"""Five-node MatrixFlow tile multiplication over live MFC1/TCP.

Node a is the controller. Nodes b-e receive matrix operands and row ranges,
compute distinct Z16 output tiles, and return those tiles over the same socket.
Only synthetic deterministic matrices are used; never send secrets.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import socket
import struct
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "network_controller"))
from protocol import encode_frame, decode_frame

ROLES = ("a", "b", "c", "d", "e")
N = 20
MOD = 16
ROWS = 4
PORT = 43880
ENDPOINT_RE = re.compile(r"tcp://([A-Za-z0-9.-]+):(\d+)")

def matrices():
    a = [[(r * 7 + c * 3 + (r ^ c)) % MOD for c in range(N)] for r in range(N)]
    b = [[(r * 5 + c * 11 + r * c) % MOD for c in range(N)] for r in range(N)]
    return a, b

def multiply_rows(a, b, start, stop):
    return [[sum(a[r][k] * b[k][c] for k in range(N)) % MOD
             for c in range(N)] for r in range(start, stop)]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def recv_exact(sock, size):
    out = bytearray()
    while len(out) < size:
        part = sock.recv(min(8192, size - len(out)))
        if not part:
            raise ConnectionError("peer closed before complete MFC1 frame")
        out.extend(part)
    return bytes(out)

def recv_frame(sock):
    fixed = recv_exact(sock, 8)
    if fixed[:4] != b"MFC1":
        raise ValueError("invalid MFC1 magic")
    hlen = struct.unpack("!I", fixed[4:8])[0]
    if hlen < 2 or hlen > 4096:
        raise ValueError("invalid MFC1 header length")
    header = recv_exact(sock, hlen)
    meta = json.loads(header.decode("utf-8"))
    size = int(meta.get("payload_bytes", -1))
    if size < 0 or size > 262144:
        raise ValueError("payload outside test bounds")
    payload = recv_exact(sock, size)
    return decode_frame(fixed + header + payload)

def endpoint_start(out_dir, role):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "pinggy.log", "w")
    ssh = subprocess.Popen([
        "ssh", "-p", "443", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ServerAliveInterval=20", "-o", "ExitOnForwardFailure=yes",
        "-R", f"0:127.0.0.1:{PORT}", "tcp@free.pinggy.io"
    ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
       start_new_session=True)
    deadline = time.monotonic() + 35
    endpoint = None
    while time.monotonic() < deadline and ssh.poll() is None:
        try:
            matches = ENDPOINT_RE.findall((out / "pinggy.log").read_text(errors="replace"))
            if matches:
                host, port = matches[-1]
                endpoint = {"host": host, "port": int(port), "role": role}
                break
        except OSError:
            pass
        time.sleep(0.5)
    if not endpoint:
        ssh.terminate()
        raise RuntimeError("could not obtain Pinggy TCP endpoint")
    (out / "endpoint.json").write_text(json.dumps(endpoint, indent=2))
    print(f"TCP_ENDPOINT_READY role={role} host={endpoint['host']} port={endpoint['port']}", flush=True)
    return ssh

def controller_server(run_id, duration, report_path):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(8)
    srv.settimeout(1)
    a, b = matrices()
    tiles = {"a": {"start": 0, "stop": ROWS, "tile": multiply_rows(a, b, 0, ROWS)}}
    deadline = time.monotonic() + duration
    print("CONTROLLER_LISTENING role=a", flush=True)
    while time.monotonic() < deadline and len(tiles) < 5:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
        with conn:
            conn.settimeout(20)
            meta, raw = recv_frame(conn)
            if meta.get("kind") != "TILE_TASK" or meta.get("run_id") != run_id:
                raise ValueError("invalid task frame identity")
            role = meta.get("source")
            if role not in ROLES[1:] or meta.get("target") != "a" or role in tiles:
                raise ValueError("unexpected or duplicate worker")
            task = json.loads(raw.decode("utf-8"))
            start, stop = int(task["row_start"]), int(task["row_stop"])
            if (start, stop) != ((ROLES.index(role)) * ROWS, (ROLES.index(role) + 1) * ROWS):
                raise ValueError("worker row assignment mismatch")
            if task.get("matrix_size") != N or task.get("modulus") != MOD:
                raise ValueError("unsupported task dimensions")
            if len(task.get("a", [])) != N or len(task.get("b", [])) != N:
                raise ValueError("input matrix shape invalid")
            tile = multiply_rows(task["a"], task["b"], start, stop)
            result = {
                "schema": "matrixflow.mfc1.tile-result.v1",
                "role": role, "row_start": start, "row_stop": stop,
                "tile": tile, "tile_sha256": sha(json.dumps(tile, separators=(",", ":")).encode())
            }
            payload = json.dumps(result, separators=(",", ":")).encode()
            response = encode_frame({
                "kind": "TILE_RESULT", "run_id": run_id, "source": "a",
                "target": role, "message_id": meta.get("message_id")
            }, payload)
            conn.sendall(response)
            tiles[role] = result
            print(f"WORKER_TILE_ACCEPTED role={role} rows={start}:{stop} bytes={len(raw)} result_sha256={result['tile_sha256']}", flush=True)
    srv.close()
    if set(tiles) != set(ROLES):
        raise TimeoutError(f"missing worker tiles: {sorted(set(ROLES)-set(tiles))}")
    result = [[None] * N for _ in range(N)]
    for role in ROLES:
        rec = tiles[role]
        start = rec["row_start"]
        for i, row in enumerate(rec["tile"]):
            result[start + i] = row
    reference = multiply_rows(a, b, 0, N)
    mismatches = [(r, c) for r in range(N) for c in range(N) if result[r][c] != reference[r][c]]
    if mismatches:
        raise AssertionError(f"reference mismatches: {len(mismatches)}")
    report = {
        "schema": "matrixflow.distributed-tile-tcp-result.v1",
        "transport": "MFC1 over live Pinggy TCP tunnels",
        "nodes": list(ROLES), "matrix_size": N, "modulus": MOD,
        "operation": "C=A*B over Z16", "output_elements": N*N,
        "verified_elements": N*N, "reference_mismatches": 0,
        "worker_tiles": {r: tiles[r]["tile_sha256"] for r in ROLES},
        "result_sha256": sha(json.dumps(result, separators=(",", ":")).encode()),
        "result": result
    }
    path = pathlib.Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"DISTRIBUTED_TCP_MATRIX_PASS nodes=5 elements=400 mismatches=0 sha256={report['result_sha256']}", flush=True)

def client(role, endpoint_path, run_id):
    endpoint = json.loads(pathlib.Path(endpoint_path).read_text())
    a, b = matrices()
    idx = ROLES.index(role)
    start, stop = idx * ROWS, (idx + 1) * ROWS
    task = {"matrix_size": N, "modulus": MOD, "row_start": start,
            "row_stop": stop, "a": a, "b": b}
    payload = json.dumps(task, separators=(",", ":")).encode()
    message_id = hashlib.sha256(f"{run_id}:{role}:tile".encode()).hexdigest()[:24]
    last_error = None
    for attempt in range(12):
        try:
            with socket.create_connection((endpoint["host"], endpoint["port"]), timeout=12) as sock:
                sock.settimeout(25)
                frame = encode_frame({
                    "kind": "TILE_TASK", "run_id": run_id, "source": role,
                    "target": "a", "message_id": message_id
                }, payload)
                sock.sendall(frame)
                meta, raw = recv_frame(sock)
                if (meta.get("kind") != "TILE_RESULT" or meta.get("run_id") != run_id
                    or meta.get("source") != "a" or meta.get("target") != role
                    or meta.get("message_id") != message_id):
                    raise ValueError("invalid tile result response")
                result = json.loads(raw.decode("utf-8"))
                expected = sha(json.dumps(result["tile"], separators=(",", ":")).encode())
                if result.get("tile_sha256") != expected or result.get("role") != role:
                    raise ValueError("returned tile digest or role mismatch")
                if result.get("row_start") != start or result.get("row_stop") != stop:
                    raise ValueError("returned row range mismatch")
                print(f"LIVE_TCP_TILE_PASS role={role} rows={start}:{stop} request_bytes={len(payload)} response_bytes={len(raw)} sha256={expected}")
                return
        except Exception as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            time.sleep(2)
    raise RuntimeError(f"could not complete live MFC1 tile exchange: {last_error}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("endpoint", "controller", "worker"))
    p.add_argument("--role", choices=ROLES, required=True)
    p.add_argument("--out", default="tcp-endpoint")
    p.add_argument("--endpoint", default="tcp-peers/mf-tcp-a/endpoint.json")
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local-test"))
    p.add_argument("--duration", type=int, default=150)
    p.add_argument("--report", default="tcp-result/report.json")
    args = p.parse_args()
    if args.mode == "endpoint":
        ssh = endpoint_start(args.out, args.role)
        pathlib.Path(args.out, "ssh.pid").write_text(str(ssh.pid))
    elif args.mode == "controller":
        controller_server(args.run_id, args.duration, args.report)
    else:
        if args.role == "a":
            raise SystemExit("controller node cannot be a worker")
        client(args.role, args.endpoint, args.run_id)

if __name__ == "__main__":
    main()
