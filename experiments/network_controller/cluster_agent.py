#!/usr/bin/env python3
"""Register one GitHub-hosted Linux worker with the MatrixFlow control node."""
from __future__ import annotations
import argparse, importlib.metadata, json, os, platform, shutil, socket, time, urllib.request
from pathlib import Path
from agent import NetworkAgent

def external_ip():
    try:
        with urllib.request.urlopen("https://api.ipify.org", timeout=8) as response:
            value = response.read(128).decode("ascii").strip()
        parts = value.split(".")
        if len(parts) != 4 or any(not p.isdigit() or not 0 <= int(p) <= 255 for p in parts):
            raise ValueError("invalid IPv4 response")
        return value
    except Exception as exc:
        return None

def probe():
    mem_total = mem_available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                amount = int(value.strip().split()[0]) * 1024
                if key == "MemTotal": mem_total = amount
                else: mem_available = amount
    except Exception:
        pass
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    try: petals_version = importlib.metadata.version("petals")
    except importlib.metadata.PackageNotFoundError: petals_version = None
    disk = shutil.disk_usage("/")
    return {
        "worker_id": os.environ["MFC_USER_ID"],
        "hostname": socket.gethostname(),
        "external_ipv4": external_ip(),
        "private_ipv4": socket.gethostbyname(socket.gethostname()),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "ram_total_bytes": mem_total,
        "ram_available_bytes": mem_available,
        "root_disk_total_bytes": disk.total,
        "root_disk_free_bytes": disk.free,
        "os": platform.platform(),
        "python": platform.python_version(),
        "petals_version": petals_version,
        "model_service_status": "not_started_by_probe",
        "reported_unix_time": int(time.time()),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-env", default="MFC_TOKEN")
    args = parser.parse_args()
    user_id = os.environ["MFC_USER_ID"]
    token = os.environ.get(args.token_env, "")
    if len(token) < 100: raise SystemExit("missing or invalid short-lived GitHub OIDC token")
    client = NetworkAgent(args.url, user_id, token, timeout=30)
    try:
        client.connect("matrixflow-" + user_id)
        report = probe()
        result = client.send("control", json.dumps(report, sort_keys=True).encode(), "application/json",
                             message_id="worker-report-" + user_id)
        if result.get("queued") is not True: raise RuntimeError("control server did not queue report: " + repr(result))
        print("MFC_WORKER_REGISTERED=PASS")
        print("MFC_WORKER_ID=" + user_id)
        print("MFC_EXTERNAL_IPV4_DISCOVERED=" + ("PASS" if report["external_ipv4"] else "UNAVAILABLE"))
        print("MFC_REPORT_BYTES=" + str(len(json.dumps(report))))
    finally:
        client.close()
if __name__ == "__main__": main()
