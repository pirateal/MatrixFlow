#!/usr/bin/env python3
"""Run one endpoint of a direct two-worker RDMA WRITE test."""
from __future__ import annotations

import argparse
import ipaddress
import platform
import json
import re
import subprocess
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rdma_probe import collect


def request_json(url: str, secret: str, payload: dict[str, Any] | None = None,
                 timeout: float = 8.0, attempts: int = 5) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode() if payload is not None else None
    last_code, last_response = 0, {"error": "request_not_attempted"}
    for attempt in range(attempts):
        req = urllib.request.Request(
            url, data=data, method="POST" if payload is not None else "GET",
            headers={"Authorization": f"Bearer {secret}",
                     "Content-Type": "application/json",
                     "Cache-Control": "no-store"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.status, json.loads(response.read(65536) or b"{}")
        except urllib.error.HTTPError as exc:
            last_code = exc.code
            try:
                last_response = json.loads(exc.read(65536) or b"{}")
            except Exception:
                last_response = {"error": str(exc)}
            if exc.code not in (500, 502, 503, 504, 530):
                return last_code, last_response
        except Exception as exc:
            last_code, last_response = 0, {"error": str(exc)}
        if attempt + 1 < attempts:
            time.sleep(min(2.0, 0.25 * (2 ** attempt)))
    return last_code, last_response


def interface_private_ipv4(interface: str | None) -> str | None:
    if not interface:
        return None
    try:
        result = subprocess.run(["ip", "-j", "-4", "addr", "show", "dev", interface],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=5, check=False)
        if result.returncode != 0:
            return None
        rows = json.loads(result.stdout or "[]")
        for row in rows:
            for item in row.get("addr_info", []):
                if item.get("family") != "inet":
                    continue
                value = item.get("local")
                try:
                    address = ipaddress.ip_address(value)
                except ValueError:
                    continue
                if address.version == 4 and address.is_private and not address.is_loopback:
                    return str(address)
    except Exception:
        return None
    return None


def route_source() -> str | None:
    try:
        result = subprocess.run(["ip", "route", "get", "1.1.1.1"], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=5, check=False)
        match = re.search(r"\bsrc\s+(\d{1,3}(?:\.\d{1,3}){3})\b", result.stdout)
        return match.group(1) if match else None
    except Exception:
        return None


def choose_local_device(profile: dict[str, Any], group: str) -> dict[str, Any] | None:
    candidates = (profile.get("classification") or {}).get("candidate_devices") or []
    # A RoCE-CM endpoint must use the GID entry mapped to an interface with
    # an address. Do not accept link-local-only or unmapped GID entries.
    usable = [
        item for item in candidates
        if "roce v2" in str(item.get("gid_type", "")).lower()
        and item.get("private_ipv4_assigned")
        and item.get("netdev")
    ]
    if not usable:
        return None
    return usable[0]


def perftest_command(device: str, gid_index: int, port: int,
                     peer_ip: str | None, validation: bool) -> list[str]:
    command = [
        "ib_write_bw", "-R", "-F", "-d", device, "-i", "1",
        "-x", str(gid_index), "-p", str(port), "-s", "65536", "-n", "4096",
        "--report_gbits",
    ]
    if validation:
        command.append("--data_validation")
    if peer_ip:
        command.append(peer_ip)
    return command


def parse_bandwidth_gbps(output: str) -> float | None:
    match = re.search(r"BW average[^:\n]*:\s*([0-9]+(?:\.[0-9]+)?)", output, re.I)
    if match:
        return float(match.group(1))
    rows = [line.split() for line in output.splitlines()
            if re.match(r"^\s*65536\s+\d+", line)]
    if rows:
        try:
            return float(rows[-1][3]) / 119.2
        except (IndexError, ValueError):
            return None
    return None


def scrub(output: str, private_ip: str | None) -> str:
    text = output or ""
    if private_ip:
        text = text.replace(private_ip, "[private-ip-redacted]")
    text = re.sub(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}\b",
                  "[private-ip-redacted]", text)
    return text[:12000]


def post_result(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    code, response = request_json(
        f"{args.broker_url}/result/{args.group}", args.secret, payload, timeout=8.0
    )
    if code != 200 or not response.get("accepted"):
        raise RuntimeError(f"RDMA result registration failed: {response}")


def start_tcp_probe_listener(bind_ip: str, port: int) -> None:
    """Expose a small independent TCP echo probe beside the RDMA endpoint."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((bind_ip, port))
    listener.listen(8)
    listener.settimeout(1.0)

    def serve() -> None:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(3.0)
                try:
                    if conn.recv(64) == b"MHRF_TCP_PROBE":
                        conn.sendall(b"MHRF_TCP_ACK")
                except OSError:
                    pass
        listener.close()

    threading.Thread(target=serve, name="mhrf-tcp-probe", daemon=True).start()


def test_tcp_private_path(peer_ip: str, port: int) -> tuple[str, str]:
    """Verify ordinary TCP reachability independently of RDMA-CM."""
    try:
        with socket.create_connection((peer_ip, port), timeout=5.0) as conn:
            conn.settimeout(5.0)
            conn.sendall(b"MHRF_TCP_PROBE")
            response = conn.recv(64)
            if response == b"MHRF_TCP_ACK":
                return "pass", ""
            return "failed", "TCP peer returned an unexpected probe response"
    except socket.timeout:
        return "timeout", "TCP connection or probe response timed out"
    except OSError as exc:
        return "failed", f"TCP connect failed: {exc.__class__.__name__}: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("server", "client"), required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--broker-url", required=True)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--output-dir", default="out")
    parser.add_argument("--port", type=int, default=18515)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile = collect()
    (output_dir / "rdma-profile.json").write_text(
        json.dumps(profile, indent=2, sort_keys=True) + "\n"
    )
    selected = choose_local_device(profile, args.group)
    rdma_netdev = selected.get("netdev") if selected else None
    # The peer IP must be assigned to the netdev associated with this GID.
    private_ip = interface_private_ipv4(rdma_netdev)
    version_cmd = subprocess.run(
        ["dpkg-query", "-W", "-f=" + "$" + "{Version}", "perftest"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False
    )
    version = version_cmd.stdout.strip()
    device_details = next(
        (d for d in profile.get("devices", [])
         if selected and d.get("name") == selected.get("device")), {}
    )
    base_profile = {
        "worker_id": args.worker_id,
        "architecture": platform.machine(),
        "device_family": ("mana" if (selected and selected["device"].startswith("mana"))
                          else "mlx5" if (selected and selected["device"].startswith("mlx5"))
                          else "other"),
        "device": selected.get("device") if selected else "",
        "kernel_driver": device_details.get("kernel_driver") or "",
        "local_state": profile.get("classification", {}).get("state"),
        "provider_ready": bool(selected and private_ip),
        "gid_type": selected.get("gid_type") if selected else "",
        "gid_index": selected.get("gid_index") if selected else "",
        "gid_address_family": selected.get("address_family") if selected else "",
        "netdev": selected.get("netdev") if selected else "",
        "perftest_version": version,
    }
    print(
        f"MHRF_RDMA_LOCAL worker={args.worker_id} role={args.role} group={args.group} "
        f"classification={profile.get('classification', {}).get('state')} "
        f"device={base_profile['device'] or 'none'} provider_ready={base_profile['provider_ready']}"
    )

    if args.role == "server":
        if not selected or not private_ip:
            post_result(args, {
                "status": "SERVER_PROVIDER_UNAVAILABLE", "role": "server",
                "worker_id": args.worker_id, "device": base_profile["device"],
                "error": "no matching verbs provider, RoCE v2 GID or private IPv4 endpoint",
            })
            return 0

        tcp_probe_port = args.port + 1
        try:
            start_tcp_probe_listener("0.0.0.0", tcp_probe_port)
        except OSError as exc:
            print(f"MHRF_TCP_PROBE_LISTENER_FAILED error={exc.__class__.__name__}")
        command = perftest_command(
            selected["device"], int(selected["gid_index"]), args.port, None,
            bool(profile.get("perftest", {}).get("data_validation")),
        )
        log_path = output_dir / "ib_write_bw-server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True)
            time.sleep(4.0)
            server_ready = process.poll() is None
        if not server_ready:
            text = scrub(log_path.read_text(errors="replace"), private_ip)
            log_path.write_text(text)
            post_result(args, {
                "status": "SERVER_PROVIDER_UNAVAILABLE", "role": "server",
                "worker_id": args.worker_id, "device": selected["device"],
                "error": "ib_write_bw server exited before a peer connected: " + text[-300:],
            })
            return 0

        payload = {
            **base_profile, "private_ip": private_ip, "port": args.port,
            "gid_index": int(selected["gid_index"]),
        }
        code, response = request_json(
            f"{args.broker_url}/register/server/{args.group}", args.secret, payload
        )
        if code != 200 or not response.get("accepted"):
            process.terminate()
            process.wait(timeout=5)
            raise RuntimeError(f"server registration failed: {response}")

        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            _, state = request_json(f"{args.broker_url}/status", args.secret)
            group_state = (state.get("groups") or {}).get(args.group, {})
            if args.group == "roce_fabric":
                results = group_state.get("results") or []
                if any(x.get("server_worker_id") == args.worker_id for x in results):
                    break
            elif group_state.get("result"):
                break
            if process.poll() is not None:
                break
            time.sleep(3)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        log_path.write_text(scrub(log_path.read_text(errors="replace"), private_ip))
        print(f"MHRF_RDMA_SERVER_FINISHED group={args.group} ready=true")
        return 0

    request_json(
        f"{args.broker_url}/register/client/{args.group}", args.secret, base_profile
    )
    if not selected or not private_ip:
        post_result(args, {
            "status": "CLIENT_PROVIDER_UNAVAILABLE", "role": "client",
            "worker_id": args.worker_id,
            "device": base_profile["device"],
            "error": "client has no userspace verbs device with a RoCE v2 GID mapped to a private IPv4 interface",
        })
        return 0

    peer = None
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        peer_path = f"{args.broker_url}/peer/{args.group}?worker_id={args.worker_id}"
        code, response = request_json(peer_path, args.secret)
        if code == 200 and response.get("ready"):
            peer = response.get("peer")
            break
        time.sleep(3)
    if not peer:
        post_result(args, {
            "status": "SERVER_NOT_FOUND", "role": "client", "worker_id": args.worker_id,
            "device": selected["device"],
            "error": "RDMA server did not register within 180 seconds",
        })
        return 0
    if not peer.get("provider_ready"):
        post_result(args, {
            "status": "SERVER_PROVIDER_UNAVAILABLE", "role": "client", "worker_id": args.worker_id,
            "server_worker_id": peer.get("worker_id"), "device": selected["device"],
            "error": "server did not qualify a local verbs provider",
        })
        return 0

    peer_ip = str(peer.get("private_ip", ""))
    try:
        ip = ipaddress.ip_address(peer_ip)
        valid_peer = ip.version == 4 and ip.is_private and not ip.is_loopback and not ip.is_link_local
    except ValueError:
        valid_peer = False
    if not valid_peer:
        post_result(args, {
            "status": "LOCAL_PREFLIGHT_FAILED", "role": "client", "worker_id": args.worker_id,
            "server_worker_id": peer.get("worker_id"), "device": selected["device"],
            "error": "broker supplied an invalid private endpoint",
        })
        return 0

    tcp_probe_status, tcp_probe_error = test_tcp_private_path(peer_ip, int(peer.get("port", args.port)) + 1)
    print(f"MHRF_TCP_PRIVATE_PATH status={tcp_probe_status}")
    route = subprocess.run(["ip", "route", "get", peer_ip], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=6, check=False)
    (output_dir / "peer-route.txt").write_text(scrub(route.stdout + "\n" + route.stderr, peer_ip))
    if route.returncode != 0:
        post_result(args, {
            "status": "PRIVATE_PATH_UNREACHABLE", "role": "client", "worker_id": args.worker_id,
            "server_worker_id": peer.get("worker_id"),
            "device": selected["device"], "tcp_private_path": tcp_probe_status,
            "error": scrub(route.stderr or "no route to peer private address", peer_ip),
        })
        return 0

    command = perftest_command(
        selected["device"], int(selected["gid_index"]), int(peer.get("port", args.port)),
        peer_ip, bool(profile.get("perftest", {}).get("data_validation")),
    )
    log_path = output_dir / "ib_write_bw-client.log"
    start = time.monotonic()
    try:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=65, check=False)
        output = result.stdout or ""
        log_path.write_text(scrub(output, peer_ip))
        bandwidth = parse_bandwidth_gbps(output)
        if result.returncode == 0 and bandwidth is not None:
            status, error = "RDMA_WRITE_PASS", ""
        else:
            low = output.lower()
            if any(term in low for term in (
                "connection timed out", "no route to host", "network is unreachable",
                "connection refused", "address not available", "couldn't connect",
                "could not connect", "rdma_cm event",
            )):
                status = "PRIVATE_PATH_UNREACHABLE" if any(
                    term in low for term in ("route", "connect", "timed out", "unreachable")
                ) else "RDMA_CM_FAILED"
            else:
                status = "PERFTEST_FAILED"
            error = scrub(output[-450:], peer_ip)
        payload = {
            "status": status, "role": "client", "worker_id": args.worker_id,
            "server_worker_id": peer.get("worker_id"),
            "device": selected["device"], "gid_type": selected.get("gid_type"),
            "tcp_private_path": tcp_probe_status,
            "perftest_returncode": result.returncode,
            "bandwidth_gbps": bandwidth,
            "duration_seconds": round(time.monotonic() - start, 3),
            "error": (f"TCP probe: {tcp_probe_error}; " if tcp_probe_error else "") + error,
        }
    except subprocess.TimeoutExpired as exc:
        output = str(exc.stdout or "") + "\n" + str(exc.stderr or "")
        log_path.write_text(scrub(output, peer_ip))
        payload = {
            "status": "PRIVATE_PATH_UNREACHABLE", "role": "client", "worker_id": args.worker_id,
            "server_worker_id": peer.get("worker_id"),
            "device": selected["device"], "gid_type": selected.get("gid_type"),
            "tcp_private_path": tcp_probe_status,
            "duration_seconds": round(time.monotonic() - start, 3),
            "error": (f"TCP probe: {tcp_probe_error}; " if tcp_probe_error else "") + "perftest/RDMA-CM timed out while connecting to peer private endpoint",
        }

    post_result(args, payload)
    print(
        f"MHRF_RDMA_PAIR_RESULT group={args.group} status={payload['status']} "
        f"device={selected['device']} bandwidth_gbps={payload.get('bandwidth_gbps')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
