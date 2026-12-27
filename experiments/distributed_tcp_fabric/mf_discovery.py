"""MatrixFlow hardware discovery hub and lightweight runner agent.

The hub exposes a local dashboard and a token-protected HTTP registration API.
Agents initiate outbound connections to the hub; no inbound port is needed on
runner machines. Use only on loopback or a trusted VPN until TLS is configured.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import hmac
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 64 * 1024
NODE_TTL_SECONDS = 60
NODES: dict[str, dict] = {}
NODES_LOCK = threading.Lock()


def _ram_bytes() -> int | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None



def _cpu_capacity() -> tuple[float, str]:
    """Return CPU capacity available to this process, respecting affinity and cgroups."""
    logical = max(1, os.cpu_count() or 1)
    capacity = float(logical)
    sources = ["os.cpu_count"]
    try:
        affinity = len(os.sched_getaffinity(0))
        if affinity > 0:
            capacity = min(capacity, float(affinity))
            sources.append("process-affinity")
    except (AttributeError, OSError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as handle:
            quota_text = handle.read().strip().split()
        if len(quota_text) == 2 and quota_text[0] != "max":
            quota, period = int(quota_text[0]), int(quota_text[1])
            if quota > 0 and period > 0:
                capacity = min(capacity, quota / period)
                sources.append("cgroup-v2-quota")
    except (OSError, ValueError, IndexError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as qf:
                quota = int(qf.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as pf:
                period = int(pf.read().strip())
            if quota > 0 and period > 0:
                capacity = min(capacity, quota / period)
                sources.append("cgroup-v1-quota")
        except (OSError, ValueError):
            pass
    return max(0.1, capacity), "+".join(sources)


def _physical_cpu_count() -> int | None:
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except Exception:
        return None

def _gpu_info() -> list[dict]:
    gpus: list[dict] = []
    try:
        import torch
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                gpus.append({
                    "index": index,
                    "name": props.name,
                    "memory_bytes": int(props.total_memory),
                    "backend": "CUDA/PyTorch",
                })
    except Exception:
        pass
    if gpus:
        return gpus
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",", 2)]
            if len(parts) == 3:
                try:
                    gpus.append({
                        "index": int(parts[0]), "name": parts[1],
                        "memory_bytes": int(float(parts[2]) * 1024 * 1024),
                        "backend": "nvidia-smi (CUDA runtime not verified)",
                    })
                except ValueError:
                    continue
    except (OSError, subprocess.SubprocessError):
        pass
    return gpus


def collect_hardware(role: str = "runner") -> dict:
    logical = os.cpu_count() or 1
    capacity, capacity_source = _cpu_capacity()
    available_threads = max(1, min(logical, int(capacity)))
    physical = _physical_cpu_count()
    host = socket.gethostname()
    identity = str(host) + "|" + str(platform.system()) + "|" + str(platform.machine())
    node_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, identity))
    gpus = _gpu_info()
    cuda_visible = any(gpu.get("backend") == "CUDA/PyTorch" for gpu in gpus)
    capabilities = ["matrixflow-discovery-v1", "cpu-visible"]
    if gpus:
        capabilities.append("gpu-visible")
    if cuda_visible:
        capabilities.append("cuda-visible")
    return {
        "node_id": node_id,
        "hostname": host,
        "role": role,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": logical,
        "physical_cores": physical,
        "available_cpu_capacity": round(capacity, 3),
        "available_cpu_threads": available_threads,
        "cpu_capacity_source": capacity_source,
        "recommended_compute_threads": available_threads,
        "ram_bytes": _ram_bytes(),
        "gpus": gpus,
        "gpu_count": len(gpus),
        "cuda_available": cuda_visible,
        "compute_backends": ["cpu"] + (["cuda"] if cuda_visible else []),
        "capabilities": capabilities,
        "reported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

def register_node(node: dict) -> None:
    required = ("node_id", "hostname", "os", "architecture", "logical_cores")
    if not isinstance(node, dict) or any(key not in node for key in required):
        raise ValueError("hardware report is missing required fields")
    if not isinstance(node["node_id"], str) or len(node["node_id"]) > 128:
        raise ValueError("invalid node_id")
    safe = dict(node)
    safe["last_seen"] = time.time()
    with NODES_LOCK:
        NODES[safe["node_id"]] = safe


def current_nodes() -> list[dict]:
    now = time.time()
    with NODES_LOCK:
        stale = [key for key, node in NODES.items()
                 if now - node.get("last_seen", 0) > NODE_TTL_SECONDS]
        for key in stale:
            del NODES[key]
        return sorted((dict(node) for node in NODES.values()),
                      key=lambda item: (item.get("role") != "controller", item.get("hostname", "")))


def _dashboard() -> bytes:
    nodes = current_nodes()
    cards = []
    for node in nodes:
        gpu_text = ", ".join(
            f"{gpu.get('name', 'GPU')} ({gpu.get('memory_bytes', 0) / (1024**3):.1f} GiB)"
            for gpu in node.get("gpus", [])
        ) or "No GPU detected"
        ram = node.get("ram_bytes")
        ram_text = f"{ram / (1024**3):.1f} GiB RAM" if ram else "RAM unknown"
        cards.append(
            "<article><h2>" + html.escape(str(node.get("hostname", "unknown"))) + "</h2>"
            "<p><b>" + html.escape(str(node.get("role", "runner"))) + "</b> · "
            + html.escape(str(node.get("cpu", "CPU unknown"))) + "</p><p>"
            + html.escape(str(node.get("logical_cores", "?"))) + " logical cores · "
            + html.escape(ram_text) + "</p><p>" + html.escape(gpu_text) + "</p><small>"
            + html.escape(str(node.get("os", ""))) + "</small></article>"
        )
    body = "".join(cards) if cards else "<p>No runners registered yet. Start an agent on another machine.</p>"
    page = """<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>MatrixFlow Discovery</title><style>
body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:0 18px;background:#101820;color:#edf2f7}
article{background:#1d2b36;border:1px solid #405260;border-radius:12px;padding:16px;margin:12px 0}
small{color:#aab8c2}h1{margin-bottom:4px}.muted{color:#aab8c2}
</style></head><body><h1>MatrixFlow Discovery</h1>
<p class="muted">Live hardware inventory · refreshes every five seconds · """ + str(len(nodes)) + """ node(s)</p>
""" + body + """</body></html>"""
    return page.encode("utf-8")


def make_handler(token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowDiscovery/1.0"

        def log_message(self, fmt, *args):
            sys.stdout.write("MF_DISCOVERY_HTTP " + (fmt % args) + "\n")

        def do_GET(self):
            if self.path == "/" or self.path == "/dashboard":
                payload = _dashboard()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/health":
                self._json(200, {"status": "ok", "nodes": len(current_nodes())})
                return
            if self.path == "/api/nodes":
                if not self._authorized():
                    self._json(401, {"error": "unauthorized"})
                    return
                self._json(200, {"nodes": current_nodes()})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/register":
                self._json(404, {"error": "not found"})
                return
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 2 or length > MAX_BODY:
                    raise ValueError("invalid request size")
                node = json.loads(self.rfile.read(length))
                register_node(node)
                self._json(200, {"status": "registered", "node_id": node["node_id"]})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)[:200]})

        def _authorized(self) -> bool:
            supplied = self.headers.get("X-MF-Token", "")
            return bool(token) and hmac.compare_digest(supplied, token)

        def _json(self, status: int, value: dict):
            payload = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def run_hub(host: str, port: int, token: str) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(token))
    register_node(collect_hardware("controller"))
    print(f"MF_DISCOVERY_LISTENING http://{host}:{port}/", flush=True)
    print("MF_DISCOVERY_LOCAL_NODE " + json.dumps(current_nodes()[0], sort_keys=True), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run_agent(server: str, port: int, token: str, interval: int) -> None:
    if not token:
        raise SystemExit("agent requires --token or MF_DISCOVERY_TOKEN")
    node = collect_hardware("runner")
    url = f"http://{server}:{port}/api/register"
    print(f"MF_DISCOVERY_AGENT {node['hostname']} -> {url}", flush=True)
    while True:
        request = urllib.request.Request(
            url, data=json.dumps(node).encode(),
            headers={"Content-Type": "application/json", "X-MF-Token": token},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                print("MF_DISCOVERY_REGISTERED", response.status, flush=True)
        except (OSError, urllib.error.URLError) as exc:
            print("MF_DISCOVERY_RETRY", str(exc)[:200], flush=True)
        time.sleep(max(5, interval))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    hub = sub.add_parser("hub", help="run the discovery dashboard and registration server")
    hub.add_argument("--host", default="127.0.0.1")
    hub.add_argument("--port", type=int, default=8780)
    hub.add_argument("--token", default=os.environ.get("MF_DISCOVERY_TOKEN"))
    agent = sub.add_parser("agent", help="report this machine to a discovery hub")
    agent.add_argument("--server", required=True)
    agent.add_argument("--port", type=int, default=8780)
    agent.add_argument("--token", default=os.environ.get("MF_DISCOVERY_TOKEN"))
    agent.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    if not args.token:
        parser.error("set MF_DISCOVERY_TOKEN or pass --token")
    if args.mode == "hub":
        run_hub(args.host, args.port, args.token)
    else:
        run_agent(args.server, args.port, args.token, args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
