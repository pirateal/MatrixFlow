#!/usr/bin/env python3
"""Probe a four-primary MatrixFlow WireGuard hub on the Petals Xeon cohort.

GitHub issue comments carry only ephemeral public-key/endpoint metadata.
Model payloads never traverse GitHub. This is a direct UDP WireGuard test;
it intentionally does not create public ingress or a relay fallback.
"""
from __future__ import annotations
import argparse, json, os, secrets, socket, struct, subprocess, sys, time, urllib.parse, urllib.request
from datetime import datetime
from pathlib import Path

API = "https://api.github.com"
ISSUE = int(os.environ.get("MF_WG_ISSUE_NUMBER", "526"))
MARKER = "<!-- MATRIXFLOW_PETALS_WG_V1 "
NETWORK = "10.240.0.0/24"
PORT = int(os.environ.get("MF_WG_PORT", "51820"))
IPERF_PORT = int(os.environ.get("MF_WG_IPERF_PORT", "5201"))
STUN = ("stun.l.google.com", 19302)
MAGIC = 0x2112A442
COOKIE = struct.pack("!I", MAGIC)

def api(method, url, token, body=None):
    raw = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=raw, method=method, headers={
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "MatrixFlow-Petals-WireGuard-Probe",
        **({"Content-Type": "application/json"} if raw else {}),
    })
    with urllib.request.urlopen(req, timeout=20) as response:
        data = response.read()
        return json.loads(data) if data else {}

def stun_bound_port(port):
    tx = secrets.token_bytes(12)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(5)
    sock.sendto(struct.pack("!HH", 1, 0) + COOKIE + tx, STUN)
    deadline = time.monotonic() + 5
    try:
        while time.monotonic() < deadline:
            data, _ = sock.recvfrom(2048)
            if len(data) < 20:
                continue
            kind, length = struct.unpack("!HH", data[:4])
            if kind != 0x0101 or data[4:8] != COOKIE or data[8:20] != tx:
                continue
            pos = 20
            while pos + 4 <= min(len(data), 20 + length):
                attr, size = struct.unpack("!HH", data[pos:pos+4])
                value = data[pos+4:pos+4+size]
                if attr == 0x0020 and size >= 8 and value[1] == 1:
                    mapped_port = struct.unpack("!H", value[2:4])[0] ^ (MAGIC >> 16)
                    mapped_ip = bytes(a ^ b for a, b in zip(value[4:8], COOKIE))
                    return socket.inet_ntop(socket.AF_INET, mapped_ip), mapped_port
                pos += 4 + ((size + 3) & ~3)
        raise TimeoutError("STUN did not return XOR-MAPPED-ADDRESS")
    finally:
        sock.close()

def comments(root, token, since):
    query = urllib.parse.urlencode({"per_page": 100, "since": since})
    return api("GET", f"{root}/issues/{ISSUE}/comments?{query}", token)

def parse_comment(comment, session):
    body = comment.get("body", "")
    if comment.get("user", {}).get("login") != "github-actions[bot]" or MARKER not in body:
        return None
    try:
        head, raw = body.split("-->", 1)
        run, worker = head.split(MARKER, 1)[1].strip().split()
        value = json.loads(raw.strip())
        if run != session or value.get("session") != session or value.get("worker") != worker:
            return None
        return worker, value, comment["id"]
    except Exception:
        return None

def publish(root, token, session, worker, state, comment_id=None):
    body = MARKER + session + " " + worker + " -->\n" + json.dumps(state, sort_keys=True, separators=(",", ":"))
    if comment_id is None:
        return api("POST", root + f"/issues/{ISSUE}/comments", token, {"body": body})["id"]
    api("PATCH", f"{root}/issues/comments/{comment_id}", token, {"body": body})
    return comment_id

def run(args, check=True, capture=False):
    result = subprocess.run(args, check=check, text=True,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE)
    if capture:
        return result.stdout.strip()
    return result

def configure_interface(private_path, address, listen_port=None):
    run(["sudo", "ip", "link", "del", "wg0"], check=False)
    run(["sudo", "ip", "link", "add", "wg0", "type", "wireguard"])
    run(["sudo", "ip", "addr", "add", address, "dev", "wg0"])
    run(["sudo", "wg", "set", "wg0", "private-key", str(private_path),
         "listen-port", str(listen_port or 0)])
    run(["sudo", "ip", "link", "set", "mtu", "1380", "up", "dev", "wg0"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--reports-dir", default="selected-workers")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    reports = [json.loads(p.read_text()) for p in sorted(Path(args.reports_dir).glob("*.json"))]
    selected = sorted({str(x["worker_id"]) for x in reports
        if x.get("acquisition_target", {}).get("qualified")})[:8]
    requested_primary = [x.strip() for x in os.environ.get("MF_PRIMARY_WORKERS", "").split(",") if x.strip()]
    primary = requested_primary or selected[:4]
    if len(selected) != 8 or len(primary) != 4 or len(set(primary)) != 4 or any(x not in selected for x in primary) or args.worker_id not in primary:
        raise RuntimeError(f"expected eight selected reports and a valid four-worker primary list; selected={selected} primary={primary}")
    index = primary.index(args.worker_id)
    overlay_ip = f"10.240.0.{index + 1}"
    is_hub = index == 0

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required for rendezvous metadata")
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    session = f"{run_id}-{attempt}"
    root = f"{API}/repos/{repo}"
    run_meta = api("GET", root + f"/actions/runs/{run_id}", token)
    if str(run_meta.get("id")) != run_id or run_meta.get("head_sha") != os.environ.get("GITHUB_SHA"):
        raise PermissionError("GitHub Actions run identity validation failed")
    since = datetime.fromisoformat(run_meta["created_at"].replace("Z", "+00:00")).isoformat(timespec="seconds").replace("+00:00", "Z")

    Path("/tmp/mf-wg-private").write_text(run(["wg", "genkey"], capture=True) + "\n")
    Path("/tmp/mf-wg-private").chmod(0o600)
    run(["sudo", "chown", str(os.getuid()), "/tmp/mf-wg-private"])
    # wg pubkey reads private material from stdin.
    proc = subprocess.run(["wg", "pubkey"], input=Path("/tmp/mf-wg-private").read_text(),
                          text=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pub = proc.stdout.strip()
    state = {"session": session, "worker": args.worker_id, "public_key": pub,
             "overlay_ip": overlay_ip, "role": "primary", "ready": False}
    own_id = None
    for comment in comments(root, token, since):
        parsed = parse_comment(comment, session)
        if parsed and parsed[0] == args.worker_id:
            own_id = parsed[2]
    own_id = publish(root, token, session, args.worker_id, state, own_id)

    deadline = time.monotonic() + args.timeout
    if is_hub:
        try:
            endpoint = stun_bound_port(PORT)
        except Exception as exc:
            state.update({"error": f"router_stun_failed:{type(exc).__name__}:{exc}"})
            publish(root, token, session, args.worker_id, state, own_id)
            Path(f"wireguard-{args.worker_id}.json").write_text(json.dumps(state, indent=2) + "\n")
            print("MFC_WG_RESULT=" + json.dumps(state, sort_keys=True), flush=True)
            return 0
        state["endpoint"] = {"ip": endpoint[0], "port": endpoint[1]}
        # Wait until all four public keys are registered.
        records = {}
        while time.monotonic() < deadline and len(records) < 4:
            for comment in comments(root, token, since):
                parsed = parse_comment(comment, session)
                if parsed and parsed[0] in primary:
                    records[parsed[0]] = parsed[1]
            time.sleep(3)
        if len(records) != 4:
            state["error"] = f"peer_registration_timeout:{len(records)}/4"
            publish(root, token, session, args.worker_id, state, own_id)
            Path(f"wireguard-{args.worker_id}.json").write_text(json.dumps(state, indent=2) + "\n")
            print("MFC_WG_RESULT=" + json.dumps(state, sort_keys=True), flush=True)
            return 0
        configure_interface("/tmp/mf-wg-private", "10.240.0.1/24", PORT)
        snapshot = {"generation": 1, "nodes": [
            {"node_id": worker, "role": "primary", "public_key": records[worker]["public_key"],
             "overlay_ip": records[worker]["overlay_ip"], "active": True}
            for worker in primary[1:]
        ]}
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "network_node"))
        from wireguard_runtime import WireGuardReconciler
        reconciliation = WireGuardReconciler("wg0", runner=lambda cmd, **kw: subprocess.run(["sudo"] + list(cmd), **kw)).reconcile(snapshot)
        for worker in primary[1:]:
            run(["sudo", "wg", "set", "wg0", "peer", records[worker]["public_key"],
                 "persistent-keepalive", "15"])
        run(["sudo", "iperf3", "-s", "-D", "-p", str(IPERF_PORT)])
        state.update({"ready": True, "peer_count": 3, "reconciliation": reconciliation})
        own_id = publish(root, token, session, args.worker_id, state, own_id)
        print(f"MFC_WG_HUB_READY endpoint={endpoint[0]}:{endpoint[1]} overlay=10.240.0.1/24", flush=True)
        # Wait for all workers to publish completion so the hub stays alive for reverse iperf.
        results = {}
        while time.monotonic() < deadline and len(results) < 3:
            for comment in comments(root, token, since):
                parsed = parse_comment(comment, session)
                if parsed and parsed[0] in primary[1:] and parsed[1].get("result") is not None:
                    results[parsed[0]] = parsed[1]["result"]
            time.sleep(3)
        state["worker_results"] = results
        state["completed_workers"] = len(results)
        state["success"] = len(results) == 3 and all(x.get("handshake") for x in results.values())
    else:
        while time.monotonic() < deadline:
            for comment in comments(root, token, since):
                parsed = parse_comment(comment, session)
                if parsed and parsed[0] == primary[0] and parsed[1].get("ready"):
                    state["hub"] = parsed[1]
                    break
                if parsed and parsed[0] == primary[0] and parsed[1].get("error"):
                    state["error"] = parsed[1]["error"]
                    break
            if state.get("hub") or state.get("error"):
                break
            time.sleep(3)
        if state.get("hub"):
            hub = state["hub"]
            configure_interface("/tmp/mf-wg-private", overlay_ip + "/32")
            run(["sudo", "wg", "set", "wg0", "peer", hub["public_key"],
                 "endpoint", f'{hub["endpoint"]["ip"]}:{hub["endpoint"]["port"]}',
                 "allowed-ips", NETWORK, "persistent-keepalive", "5"])
            run(["sudo", "ip", "route", "replace", NETWORK, "dev", "wg0"])
            # Wait for a cryptographic handshake, then test the routed overlay.
            handshake = False
            end = time.monotonic() + 25
            while time.monotonic() < end:
                run(["sudo", "ping", "-c", "1", "-W", "1", "10.240.0.1"], check=False)
                raw = run(["sudo", "wg", "show", "wg0", "latest-handshakes"], capture=True)
                fields = raw.split()
                if len(fields) >= 2 and fields[-1].isdigit() and int(fields[-1]) > 0:
                    handshake = True
                    break
                time.sleep(1)
            result = {"worker": args.worker_id, "overlay_ip": overlay_ip, "handshake": handshake}
            if handshake:
                ping = subprocess.run(["ping", "-c", "4", "-W", "2", "10.240.0.1"],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                result["ping_exit"] = ping.returncode
                result["ping_summary"] = next((x.strip() for x in ping.stdout.splitlines() if "packets transmitted" in x), "")
                measurements = []
                for reverse in (False, True):
                    cmd = ["iperf3", "-c", "10.240.0.1", "-p", str(IPERF_PORT), "-t", "4", "-P", "4", "-J"]
                    if reverse:
                        cmd.append("-R")
                    started = time.monotonic()
                    try:
                        data = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=15, check=True)
                        parsed_json = json.loads(data.stdout)
                        summary = parsed_json.get("end", {}).get("sum_received", {})
                        measurements.append({"direction": "hub_to_worker" if reverse else "worker_to_hub",
                            "mibits_per_second": round(summary.get("bits_per_second", 0)/1e6, 3),
                            "elapsed_seconds": round(time.monotonic()-started, 3)})
                    except Exception as exc:
                        measurements.append({"direction": "hub_to_worker" if reverse else "worker_to_hub",
                            "error": f"{type(exc).__name__}:{exc}"})
                result["iperf3"] = measurements
            state["result"] = result
            own_id = publish(root, token, session, args.worker_id, state, own_id)
            print("MFC_WG_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
        else:
            result = {"worker": args.worker_id, "overlay_ip": overlay_ip,
                      "handshake": False, "error": state.get("error", "hub_not_ready")}
            state["result"] = result
            own_id = publish(root, token, session, args.worker_id, state, own_id)
            print("MFC_WG_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
    if is_hub:
        print("MFC_WG_RESULT=" + json.dumps(state, sort_keys=True), flush=True)
        Path(f"wireguard-{args.worker_id}.json").write_text(json.dumps(state, indent=2) + "\n")
        run(["sudo", "pkill", "-f", f"iperf3 -s -D -p {IPERF_PORT}"], check=False)
    else:
        Path(f"wireguard-{args.worker_id}.json").write_text(json.dumps(state, indent=2) + "\n")
    run(["sudo", "ip", "link", "del", "wg0"], check=False)
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        result = {"success": False, "error": f"{type(exc).__name__}:{str(exc)[:300]}"}
        print("MFC_WG_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
        subprocess.run(["sudo", "ip", "link", "del", "wg0"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise SystemExit(0)
