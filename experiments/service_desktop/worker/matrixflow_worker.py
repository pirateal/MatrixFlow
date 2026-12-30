#!/usr/bin/env python3
"""MatrixFlow Service Desktop worker heartbeat daemon (no remote command execution)."""
import argparse
import ctypes
import hashlib
import json
from functools import lru_cache
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "0.3.0"


def read_cache_inventory():
    result = {}
    root = Path("/sys/devices/system/cpu/cpu0/cache")
    for index in root.glob("index*") if root.exists() else []:
        try:
            level = (index / "level").read_text().strip()
            kind = (index / "type").read_text().strip()
            size = (index / "size").read_text().strip()
            result[f"L{level}_{kind.lower()}"] = size
        except OSError:
            continue
    return result



def probe_ollama():
    """Inspect only the worker-local Ollama API; never expose or proxy its port."""
    request = urllib.request.Request("http://127.0.0.1:11434/api/tags", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.loads(response.read(1024 * 1024).decode("utf-8"))
        models = data.get("models", [])
        return {
            "state": "RUNNING",
            "model_count": len(models),
            "models": [
                {"name": str(model.get("name", ""))[:160], "size_bytes": int(model.get("size", 0) or 0)}
                for model in models[:100]
            ],
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return {"state": "STOPPED", "model_count": 0, "models": []}


def inventory():
    architecture = platform.machine().lower()
    architecture = "aarch64" if architecture in ("aarch64", "arm64") else "x86_64" if architecture in ("x86_64", "amd64") else architecture
    cpu_count = os.cpu_count() or 1
    ram_total_mb = 0
    ram_available_mb = 0
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            mem[key] = int(value.strip().split()[0])
        ram_total_mb = mem.get("MemTotal", 0) // 1024
        ram_available_mb = mem.get("MemAvailable", 0) // 1024
    except (OSError, ValueError):
        pass
    disk = shutil.disk_usage("/")
    try:
        load = [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
    except (OSError, ValueError):
        load = []
    telemetry = {
        "cpu_count": cpu_count,
        "load_average": load,
        "ram_total_mb": ram_total_mb,
        "ram_available_mb": ram_available_mb,
        "root_disk_total_mb": disk.total // (1024 * 1024),
        "root_disk_free_mb": disk.free // (1024 * 1024),
        "hostname": socket.gethostname()[:128],
        "services": {"ollama": probe_ollama()},
    }
    capabilities = {
        "architecture": architecture,
        "platform": platform.platform()[:256],
        "processor": platform.processor()[:160],
        "cpu_count": cpu_count,
        "cache": read_cache_inventory(),
        "python_version": platform.python_version(),
        "native_fp4_fabric": Path(os.getenv("MATRIXFLOW_FP4_LIBRARY", str(Path(__file__).with_name("libmatrixflow_fp4.so")))).is_file(),
    }
    return architecture, capabilities, telemetry


def request_json(url, payload, credential=None, timeout=15, extra_headers=None):
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if credential:
        headers["Authorization"] = "Bearer " + credential
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ensure_secure_url(url, allow_http_localhost=False):
    from urllib.parse import urlparse
    parsed = urlparse(url)
    local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (allow_http_localhost and local and parsed.scheme == "http"):
        raise ValueError("controller URL must use HTTPS (HTTP is allowed only for localhost testing)")




@lru_cache(maxsize=1)
def load_fp4_library():
    path = Path(os.getenv("MATRIXFLOW_FP4_LIBRARY", str(Path(__file__).with_name("libmatrixflow_fp4.so"))))
    if not path.is_file():
        raise RuntimeError("native MatrixFlow FP4 fabric is not installed on this worker")
    library = ctypes.CDLL(str(path))
    function = library.matrixflow_fp4_compute_shard
    function.argtypes = [
        ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_uint, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = ctypes.c_int
    return function


def execute_fp4_shard(payload):
    start = payload.get("start", 0)
    count = payload.get("count")
    seed = payload.get("seed", 1)
    repetitions = payload.get("repetitions", 1)
    mode_name = payload.get("mode", "alu4")
    if type(start) is not int or not 0 <= start <= (1 << 64) - 1:
        raise ValueError("FP4 shard start must be an unsigned 64-bit integer")
    if type(count) is not int or not 1 <= count <= 1_048_576 or start + count > (1 << 64) - 1:
        raise ValueError("FP4 shard count must be from 1 to 1048576 without index overflow")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("FP4 shard seed must be an unsigned 32-bit integer")
    if type(repetitions) is not int or not 1 <= repetitions <= 64:
        raise ValueError("FP4 shard repetitions must be from 1 to 64")
    modes = {"lut2": 0, "alu4": 1}
    if mode_name not in modes:
        raise ValueError("FP4 shard mode must be lut2 or alu4")
    work_units = count * repetitions
    if work_units > (1_048_576 if mode_name == "lut2" else 4_194_304):
        raise ValueError("FP4 shard exceeds the mode-specific work budget")
    output_bytes = count * (2 if mode_name == "lut2" else 1)
    output = (ctypes.c_uint8 * output_bytes)()
    elapsed = ctypes.c_double()
    compute = load_fp4_library()
    status = compute(
        start, count, seed, repetitions, modes[mode_name],
        output, ctypes.byref(elapsed),
    )
    if status != 0:
        raise RuntimeError("native FP4 fabric returned status " + str(status))
    digest = hashlib.sha256(bytes(output)).hexdigest()
    return {
        "mode": mode_name,
        "start": start,
        "count": count,
        "seed": seed,
        "repetitions": repetitions,
        "output_bytes": output_bytes,
        "output_sha256": digest,
        "elapsed_seconds": round(elapsed.value, 9),
    }


def execute_network_probe(payload, mux_client, worker_id):
    """Verify a bounded worker-to-worker echo transfer over authenticated Mux."""
    source_worker_id = payload.get("source_worker_id")
    target_worker_id = payload.get("target_worker_id")
    byte_count = payload.get("byte_count")
    seed = payload.get("seed", 1)
    if source_worker_id != worker_id:
        raise PermissionError("network probe was not assigned to its designated source worker")
    if (not isinstance(target_worker_id, str) or not target_worker_id
            or target_worker_id == worker_id or len(target_worker_id) > 96):
        raise ValueError("network probe requires a different target worker")
    if type(byte_count) is not int or not 1 <= byte_count <= 1_048_576:
        raise ValueError("network probe byte_count must be between 1 and 1048576")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("network probe seed must be an unsigned 32-bit integer")
    if mux_client is None:
        raise RuntimeError("network probe requires the authenticated MatrixFlow Mux client")

    payload_bytes = hashlib.shake_256(
        ("matrixflow-network-probe-v1:" + str(seed)).encode("ascii")
    ).digest(byte_count)
    expected_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    started = time.monotonic()
    received = bytearray()
    with mux_client.open_peer_stream(target_worker_id, service="matrixflow_echo", timeout=20) as stream:
        stream.settimeout(30)
        stream.sendall(payload_bytes)
        while len(received) < byte_count:
            chunk = stream.recv(min(65536, byte_count - len(received)))
            if not chunk:
                raise ConnectionError("target worker closed the peer route before all bytes returned")
            received.extend(chunk)
    elapsed = max(0.0, time.monotonic() - started)
    returned_sha256 = hashlib.sha256(received).hexdigest()
    if len(received) != byte_count or returned_sha256 != expected_sha256:
        raise ValueError("worker-to-worker network probe integrity check failed")
    return {
        "source_worker_id": worker_id,
        "target_worker_id": target_worker_id,
        "service": "matrixflow_echo",
        "bytes_verified": len(received),
        "sha256": returned_sha256,
        "elapsed_seconds": round(elapsed, 6),
        "mib_per_second": round((len(received) / (1024 * 1024)) / elapsed, 3) if elapsed else 0.0,
        "transport": "MatrixFlow TLS 1.3 Mux controller relay",
    }


def execute_job(job, mux_client=None, worker_id=None):
    """Execute only explicitly supported, bounded built-in job types."""
    kind = job.get("job_type")
    payload = job.get("payload") or {}
    started = time.monotonic()
    if kind == "matrixflow.sha256":
        value = payload.get("data")
        if not isinstance(value, str) or len(value.encode("utf-8")) > 1024 * 1024:
            raise ValueError("sha256 job requires a string no larger than 1 MiB")
        raw = value.encode("utf-8")
        return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    if kind == "matrixflow.cpu_primes":
        limit = payload.get("limit")
        if type(limit) is not int or not 2 <= limit <= 2_000_000:
            raise ValueError("cpu_primes limit must be an integer from 2 to 2000000")
        sieve = bytearray(b"\x01") * (limit + 1)
        sieve[0:2] = b"\x00\x00"
        for number in range(2, int(limit ** 0.5) + 1):
            if sieve[number]:
                start = number * number
                count = ((limit - start) // number) + 1
                sieve[start:limit + 1:number] = b"\x00" * count
        return {"limit": limit, "prime_count": sum(sieve), "elapsed_ms": round((time.monotonic() - started) * 1000, 3)}
    if kind == "matrixflow.network_probe":
        return execute_network_probe(payload, mux_client, worker_id)
    if kind == "matrixflow.fp4_shard":
        return execute_fp4_shard(payload)
    if kind == "matrixflow.resource_verify":
        staged = job.get("staged_resources") or []
        if not staged:
            raise ValueError("resource_verify requires at least one staged shared file")
        return {
            "verified_count": len(staged),
            "files": [
                {"file_id": item["file_id"], "name": item["name"],
                 "size_bytes": item["size_bytes"], "sha256": item["sha256"]}
                for item in staged
            ],
        }
    if kind == "matrixflow.fp4_truth_table":
        tables = []
        for descriptor in range(16):
            outputs = [((descriptor >> ((x << 1) | y)) & 1) for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))]
            tables.append({"descriptor": descriptor, "outputs": outputs})
        return {"function_count": len(tables), "truth_tables": tables}
    if kind == "system.inventory":
        architecture, capabilities, telemetry = inventory()
        return {"architecture": architecture, "capabilities": capabilities, "telemetry": telemetry}
    raise ValueError("unsupported job type")


def stage_job_resource(base, credential, job_id, lease, resource, destination):
    """Download one file through its active job lease and verify controller metadata."""
    file_id = resource.get("file_id")
    expected_size = resource.get("size_bytes")
    expected_sha = resource.get("sha256")
    if not isinstance(file_id, str) or not file_id or type(expected_size) is not int or not 1 <= expected_size <= 67_108_864:
        raise ValueError("invalid shared resource metadata")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("invalid shared resource SHA-256 metadata")
    url = base + "/api/v1/jobs/" + job_id + "/files/" + file_id
    request = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + credential,
        "X-Job-Lease": lease,
        "Accept": "application/octet-stream",
    }, method="GET")
    temp_path = destination.with_suffix(".partial")
    digest = hashlib.sha256()
    received = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            header_sha = response.headers.get("X-Content-SHA256", "")
            header_size = response.headers.get("X-Resource-Size", "")
            if header_sha != expected_sha or header_size != str(expected_size):
                raise ValueError("controller resource metadata changed during staging")
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > expected_size or received > 67_108_864:
                        raise ValueError("shared resource exceeded its declared size")
                    digest.update(chunk)
                    output.write(chunk)
        actual_sha = digest.hexdigest()
        if received != expected_size:
            raise ValueError("shared resource size mismatch")
        if actual_sha != expected_sha:
            raise ValueError("shared resource SHA-256 mismatch")
        os.replace(temp_path, destination)
        return {
            "file_id": file_id,
            "name": str(resource.get("name", file_id))[:255],
            "size_bytes": received,
            "sha256": actual_sha,
            "local_path": str(destination),
        }
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def process_one_job(base, credential, mux_client=None, worker_id=None):
    claim = request_json(base + "/api/v1/jobs/claim", {}, credential)
    job = claim.get("job")
    if not job:
        return False
    lease = job.get("lease_token")
    job_id = job.get("job_id")
    try:
        with tempfile.TemporaryDirectory(prefix="matrixflow-job-") as temporary:
            staged = []
            for resource in job.get("resources", []):
                target = Path(temporary) / resource["file_id"]
                staged.append(stage_job_resource(base, credential, job_id, lease, resource, target))
            job["staged_resources"] = staged
            result = execute_job(job, mux_client=mux_client, worker_id=worker_id)
        completion = {"success": True, "result": result}
    except Exception as exc:
        completion = {"success": False, "result": {}, "error": (type(exc).__name__ + ": " + str(exc))[:900]}
    request_json(
        base + "/api/v1/jobs/" + job_id + "/complete",
        completion,
        credential,
        extra_headers={"X-Job-Lease": lease},
    )
    print("JOB_FINISHED", job_id, job.get("job_type"), completion["success"], flush=True)
    return True

def main():
    bootstrap_enrollment_token = os.environ.pop("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", required=True, help="Controller origin, e.g. https://desktop.example.com")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--display-name", default=socket.gethostname())
    parser.add_argument(
        "--enrollment-token",
        default=bootstrap_enrollment_token,
        help="Bootstrap token (prefer MATRIXFLOW_WORKER_ENROLLMENT_TOKEN environment variable; avoid command-line secrets)",
    )
    parser.add_argument("--credential-file", default=str(Path.home() / ".config/matrixflow/worker.token"))
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--job-poll-interval", type=float, default=2.0)
    parser.add_argument("--allow-http-localhost", action="store_true")
    parser.add_argument("--mux-controller", default=os.getenv("MATRIXFLOW_MUX_CONTROLLER"))
    parser.add_argument("--mux-port", type=int, default=int(os.getenv("MATRIXFLOW_MUX_PORT", "9445")))
    parser.add_argument("--mux-ca", default=os.getenv("MATRIXFLOW_MUX_CA", "/etc/matrixflow/mux-ca.crt"))
    parser.add_argument("--mux-server-name", default=os.getenv("MATRIXFLOW_MUX_SERVER_NAME"))
    args = parser.parse_args()
    ensure_secure_url(args.controller, args.allow_http_localhost)
    if args.interval < 10 or args.interval > 300:
        parser.error("--interval must be between 10 and 300 seconds")
    if args.job_poll_interval < 0.5 or args.job_poll_interval > 30:
        parser.error("--job-poll-interval must be between 0.5 and 30 seconds")

    enrollment_base = args.controller.rstrip("/")
    base = enrollment_base
    credential_path = Path(args.credential_file).expanduser()
    credential = credential_path.read_text().strip() if credential_path.exists() else None

    mux_client = None
    mux_proxy = None
    if credential:
        args.enrollment_token = None

    if args.mux_controller:
        from mux_client import WorkerMuxClient, WorkerMuxHTTPProxy
        initial_mux_credential = credential or args.enrollment_token
        if not initial_mux_credential:
            parser.error("provide an enrollment token for first Mux enrollment or an existing worker credential")
        mux_client = WorkerMuxClient(
            args.mux_controller, args.mux_port, args.worker_id, initial_mux_credential,
            args.mux_ca, args.mux_server_name,
        ).start()
        mux_proxy = WorkerMuxHTTPProxy(mux_client, bind="127.0.0.1", port=18777).start()
        base = "http://127.0.0.1:18777"

    if not credential:
        if not args.enrollment_token:
            parser.error("provide --enrollment-token for first enrollment or an existing credential file")
        architecture, capabilities, _ = inventory()
        enrolled = request_json(base + "/api/v1/workers/enroll", {
            "worker_id": args.worker_id,
            "display_name": args.display_name,
            "architecture": architecture,
            "capabilities": capabilities,
        }, args.enrollment_token)
        credential = enrolled["worker_credential"]
        credential_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(credential_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(credential + "\n")
        try:
            os.chmod(credential_path, 0o600)
        except OSError:
            pass
        if mux_client is not None:
            mux_client.set_credential(credential)
        args.enrollment_token = None
        print("WORKER_ENROLLED", args.worker_id, flush=True)

    import threading

    stop = threading.Event()
    fatal = threading.Event()

    def heartbeat_loop():
        delay = args.interval
        while not stop.is_set():
            try:
                _, capabilities, telemetry = inventory()
                peer_services = ["matrixflow_echo"] if mux_client is not None else []
                ollama_state = ((telemetry.get("services") or {}).get("ollama") or {}).get("state")
                if mux_client is not None and ollama_state == "RUNNING":
                    peer_services.append("ollama_api")
                capabilities["peer_services"] = peer_services
                result = request_json(base + "/api/v1/workers/heartbeat", {
                    "capabilities": capabilities,
                    "telemetry": telemetry,
                    "daemon_version": VERSION,
                }, credential)
                print("HEARTBEAT_OK", result["worker_id"], telemetry["cpu_count"], telemetry["ram_available_mb"], flush=True)
                delay = args.interval
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    print("HEARTBEAT_AUTH_REJECTED; re-enrollment required", file=sys.stderr, flush=True)
                    fatal.set()
                    stop.set()
                    return
                print("HEARTBEAT_HTTP_ERROR", exc.code, flush=True)
                delay = min(max(args.interval, delay * 2), 300)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                print("HEARTBEAT_RETRY", type(exc).__name__, str(exc)[:180], flush=True)
                delay = min(max(args.interval, delay * 2), 300)
            stop.wait(delay)

    def job_loop():
        while not stop.is_set():
            processed = False
            try:
                processed = process_one_job(base, credential, mux_client=mux_client, worker_id=args.worker_id)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    print("JOB_AUTH_REJECTED; worker credential may have been revoked", file=sys.stderr, flush=True)
                    fatal.set()
                    stop.set()
                    return
                print("JOB_HTTP_ERROR", exc.code, flush=True)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                print("JOB_RETRY", type(exc).__name__, str(exc)[:180], flush=True)
            stop.wait(0.25 if processed else args.job_poll_interval)

    threads = [
        threading.Thread(target=heartbeat_loop, name="matrixflow-heartbeat", daemon=True),
        threading.Thread(target=job_loop, name="matrixflow-job-poller", daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        while not stop.wait(1):
            pass
    except KeyboardInterrupt:
        stop.set()
    if mux_proxy is not None:
        mux_proxy.close()
    if mux_client is not None:
        mux_client.close()
    return 2 if fatal.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
