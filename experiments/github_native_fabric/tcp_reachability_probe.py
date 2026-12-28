#!/usr/bin/env python3
"""Bounded live TCP reachability probe for five ephemeral GitHub Actions runners.

This is a diagnostic only: it does not create a secure overlay or claim RDMA.
"""
import argparse, hashlib, json, os, pathlib, socket, subprocess, sys, time, urllib.request

ROLES = "abcde"
BASE_PORT = 43100
PROTO = "matrixflow.tcp-probe.v1"

def public_ip():
    req = urllib.request.Request("https://api.ipify.org", headers={"User-Agent": "MatrixFlow-TCP-Probe/1"})
    with urllib.request.urlopen(req, timeout=8) as r:
        return r.read().decode().strip()

def artifact_names():
    repo, run, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_TOKEN"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    req = urllib.request.Request(url, headers={"Authorization":"Bearer "+token,
        "Accept":"application/vnd.github+json", "X-GitHub-Api-Version":"2022-11-28"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return {x["name"] for x in json.load(r).get("artifacts", []) if not x.get("expired")}

def listener(role, run_id, duration):
    port = BASE_PORT + ROLES.index(role)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(16)
    srv.settimeout(1)
    deadline = time.monotonic() + duration
    print(f"TCP_LISTENER_READY role={role} port={port}", flush=True)
    while time.monotonic() < deadline:
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            continue
        with conn:
            conn.settimeout(3)
            try:
                msg = json.loads(conn.recv(4096).decode())
                valid = msg.get("protocol") == PROTO and msg.get("run_id") == run_id and msg.get("target") == role
                reply = {"ok": bool(valid), "role": role, "nonce": msg.get("nonce")}
                conn.sendall(json.dumps(reply).encode())
                print(f"TCP_INBOUND {'PASS' if valid else 'REJECT'} role={role} from={addr[0]}", flush=True)
            except Exception as exc:
                print(f"TCP_INBOUND_ERROR role={role} error={type(exc).__name__}", flush=True)
    srv.close()

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("serve"); q.add_argument("--role", choices=list(ROLES), required=True); q.add_argument("--out", default="tcp-endpoint")
    q = sub.add_parser("listen"); q.add_argument("--role", choices=list(ROLES), required=True); q.add_argument("--run-id", required=True); q.add_argument("--duration", type=int, default=150)
    q = sub.add_parser("wait"); q.add_argument("--timeout", type=int, default=90)
    q = sub.add_parser("probe"); q.add_argument("--inbound", default="tcp-peers")
    a = p.parse_args()
    run_id = os.environ["GITHUB_RUN_ID"]
    if a.cmd == "listen":
        listener(a.role, a.run_id, a.duration); return
    if a.cmd == "serve":
        root = pathlib.Path(a.out); root.mkdir(parents=True, exist_ok=True)
        ip = public_ip()
        role = a.role; port = BASE_PORT + ROLES.index(role)
        log = open(root / "listener.log", "w")
        proc = subprocess.Popen([sys.executable, str(pathlib.Path(__file__).resolve()), "listen",
            "--role", role, "--run-id", run_id, "--duration", "150"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # Verify the child has bound the socket before publishing its endpoint.
        ready = False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SystemExit("TCP listener exited before readiness")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5) as sock:
                    sock.settimeout(1)
                    sock.sendall(json.dumps({"protocol": PROTO, "run_id": run_id,
                        "source": role, "target": role, "nonce": "local-ready"}).encode())
                    reply = json.loads(sock.recv(4096).decode())
                    ready = bool(reply.get("ok") and reply.get("nonce") == "local-ready")
                if ready: break
            except Exception:
                time.sleep(0.2)
        if not ready:
            proc.terminate()
            raise SystemExit("TCP listener did not pass local loopback readiness check")
        data = {"protocol": PROTO, "role": role, "public_ip": ip, "port": port, "pid": proc.pid}
        (root / "endpoint.json").write_text(json.dumps(data, indent=2))
        print(f"TCP_ENDPOINT_PUBLISHED role={role} ip={ip} port={port} pid={proc.pid}")
        return
    if a.cmd == "wait":
        expected = {"mf-tcp-" + r for r in ROLES}
        deadline = time.monotonic() + a.timeout
        while time.monotonic() < deadline:
            if expected <= artifact_names():
                print("TCP_ENDPOINTS_READY count=5"); return
            time.sleep(3)
        raise SystemExit("TCP_ENDPOINT_TIMEOUT missing=" + repr(sorted(expected - artifact_names())))
    root = pathlib.Path(a.inbound)
    local_role = os.environ["MATRIXFLOW_ROLE"]
    results = []
    for peer in ROLES:
        if peer == local_role: continue
        ep = json.loads((root / ("mf-tcp-" + peer) / "endpoint.json").read_text())
        if ep.get("protocol") != PROTO or ep.get("role") != peer: raise SystemExit("Invalid endpoint " + peer)
        nonce = hashlib.sha256(f"{run_id}:{local_role}:{peer}".encode()).hexdigest()[:24]
        msg = json.dumps({"protocol": PROTO, "run_id": run_id, "source": local_role,
                          "target": peer, "nonce": nonce}).encode()
        status = "FAIL"; elapsed = None; detail = ""
        try:
            start = time.perf_counter()
            with socket.create_connection((ep["public_ip"], int(ep["port"])), timeout=3) as sock:
                sock.settimeout(3); sock.sendall(msg)
                reply = json.loads(sock.recv(4096).decode())
            elapsed = (time.perf_counter() - start) * 1000
            if reply.get("ok") and reply.get("nonce") == nonce and reply.get("role") == peer: status = "PASS"
            else: detail = "bad_handshake"
        except Exception as exc:
            detail = type(exc).__name__
        print(f"TCP_EDGE_{status} {local_role}->{peer} endpoint={ep['public_ip']}:{ep['port']} latency_ms={elapsed if elapsed is not None else 'NA'} detail={detail}")
        results.append(status)
    passed = results.count("PASS")
    print(f"TCP_DIRECT_SUMMARY role={local_role} outbound_pass={passed}/4")
    if passed == 0: print("TCP_DIRECT_UNAVAILABLE_FROM_THIS_NODE=TRUE")
    # A failed inbound path is diagnostic, not a workflow failure.
if __name__ == "__main__":
    main()
