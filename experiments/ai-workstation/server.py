#!/usr/bin/env python3
"""MatrixFlow AI Workstation demo: telemetry plus bounded, allowlisted tools."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import ast, json, math, os, platform, shutil, socket, subprocess, time, urllib.request, urllib.error, threading

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", ".."))
START = time.time()
PUBLIC_IP = {"value": "not checked", "at": 0}
LLM_MODELS = {
    "qwen2.5:1.5b": {"label": "Qwen2.5 1.5B · Q4_K_M", "download_gb": 0.986},
    "qwen3:8b-q4_K_M": {"label": "Qwen3 8B · Q4_K_M", "download_gb": 5.2},
}
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
OLLAMA_API = "http://127.0.0.1:11434"
CHAT_LOCK = threading.Lock()
CHAT_LAST_BY_IP = {}

def ollama_status():
    try:
        req = urllib.request.Request(OLLAMA_API + "/api/tags")
        with urllib.request.urlopen(req, timeout=2) as response:
            payload = json.loads(response.read(262144))
        names = [item.get("name", "") for item in payload.get("models", [])]
        available = {}
        for model, meta in LLM_MODELS.items():
            present = any(name == model or name.startswith(model + ":") for name in names)
            available[model] = {"available": present, **meta}
        all_ready = all(item["available"] for item in available.values())
        return {"engine": "Ollama", "model": DEFAULT_LLM_MODEL,
                "available": available.get(DEFAULT_LLM_MODEL, {}).get("available", False),
                "models": available, "state": "ready" if all_ready else "some models missing"}
    except Exception as exc:
        return {"engine": "Ollama", "model": DEFAULT_LLM_MODEL, "available": False,
                "models": {}, "state": "offline", "error": str(exc)[:160]}

def read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return default

def memory_info():
    vals = {}
    for line in read_text("/proc/meminfo").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
            except ValueError:
                pass
    total = vals.get("MemTotal", 0)
    available = vals.get("MemAvailable", 0)
    return {"total_bytes": total, "available_bytes": available,
            "used_bytes": max(0, total - available)}

def public_egress_ip():
    now = time.time()
    if now - PUBLIC_IP["at"] < 60:
        return PUBLIC_IP["value"]
    value = "lookup unavailable"
    try:
        req = urllib.request.Request(
            "https://api.ipify.org",
            headers={"User-Agent": "MatrixFlow-AI-Workstation/1.0"})
        with urllib.request.urlopen(req, timeout=3) as response:
            value = response.read(80).decode("ascii", "replace").strip()
    except Exception:
        pass
    PUBLIC_IP.update(value=value, at=now)
    return value

def cpu_info():
    model = "Unknown"
    for line in read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":", 1)[-1].strip()
            break
    try:
        load = list(os.getloadavg())
    except (AttributeError, OSError):
        load = []
    return {"model": model, "logical_cores": os.cpu_count() or 1,
            "load_average": load}

def network_bytes():
    rx = tx = 0
    for line in read_text("/proc/net/dev").splitlines()[2:]:
        if ":" not in line:
            continue
        name, data = line.split(":", 1)
        if name.strip() == "lo":
            continue
        parts = data.split()
        try:
            rx += int(parts[0])
            tx += int(parts[8])
        except (ValueError, IndexError):
            pass
    return {"rx_bytes": rx, "tx_bytes": tx}

def status():
    disk = shutil.disk_usage(REPO_ROOT)
    try:
        process_count = len([x for x in os.listdir("/proc") if x.isdigit()])
    except OSError:
        process_count = None
    return {
        "timestamp": time.time(),
        "uptime_seconds": round(time.time() - START, 1),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "disk": {"total_bytes": disk.total, "used_bytes": disk.used,
                 "free_bytes": disk.free},
        "network": network_bytes(),
        "public_egress_ip": public_egress_ip(),
        "process_count": process_count
    }

def matrix_probe():
    # Small deterministic INT4-range matrix multiply reference workload.
    n = 32
    a = [[((r * 7 + c * 3) % 16) - 8 for c in range(n)] for r in range(n)]
    b = [[((r * 5 - c * 2) % 16) - 8 for c in range(n)] for r in range(n)]
    t0 = time.perf_counter()
    out = [[sum(a[i][k] * b[k][j] for k in range(n))
            for j in range(n)] for i in range(n)]
    elapsed = time.perf_counter() - t0
    checksum = sum(sum(row) for row in out)
    return {"task": "32x32 INT4-range matrix multiply",
            "shape": [n, n, n], "multiply_accumulates": n**3,
            "duration_seconds": round(elapsed, 6),
            "checksum": checksum,
            "note": "Python reference test only; not an NPU/GPU benchmark."}

def run_task(task):
    if task == "cpu":
        t0 = time.perf_counter()
        deadline = t0 + 1.25
        count = 0
        value = 0.0
        while time.perf_counter() < deadline:
            for i in range(800):
                value += math.sqrt((i + 1) * (count % 991 + 1))
            count += 800
        return {"task": "CPU arithmetic sample",
                "duration_seconds": round(time.perf_counter() - t0, 3),
                "iterations": count, "checksum": round(value, 3),
                "note": "Short single-process diagnostic, not a benchmark ranking."}
    if task == "matrix":
        return matrix_probe()
    if task == "disk":
        path = os.path.join(ROOT, ".workstation-disk-probe")
        payload = b"MatrixFlow temporary disk probe\n" * 32768
        t0 = time.perf_counter()
        try:
            with open(path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            written = os.path.getsize(path)
        finally:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        return {"task": "Temporary disk write probe",
                "bytes_written": written,
                "duration_seconds": round(time.perf_counter() - t0, 3),
                "temporary_file_removed": True}
    if task == "network":
        results = {}
        for host in ("github.com", "api.ipify.org", "cloudflare.com"):
            t0 = time.perf_counter()
            try:
                socket.getaddrinfo(host, 443)
                with socket.create_connection((host, 443), timeout=2):
                    pass
                results[host] = {"tcp_443": "PASS",
                                 "seconds": round(time.perf_counter() - t0, 3)}
            except Exception as exc:
                results[host] = {"tcp_443": "FAIL",
                                 "error": str(exc)[:160]}
        return {"task": "Outbound DNS/TCP connectivity", "targets": results}
    if task == "refresh":
        return {"task": "Telemetry refreshed", "status": status()}
    raise ValueError("Unknown task. Use one of: cpu, matrix, disk, network, refresh.")

def safe_calculate(expression):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Enter an arithmetic expression.")
    if len(expression) > 180:
        raise ValueError("Expression is too long (180 characters maximum).")
    tree = ast.parse(expression, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 48:
        raise ValueError("Expression is too complex.")
    allowed_bin = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                   ast.Mod, ast.Pow)
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = visit(node.operand)
            value = x if isinstance(node.op, ast.UAdd) else -x
        elif isinstance(node, ast.BinOp) and isinstance(node.op, allowed_bin):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 12:
                    raise ValueError("Exponent magnitude is limited to 12.")
                if abs(left) > 1e6:
                    raise ValueError("Power base is too large.")
            value = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.FloorDiv: lambda: left // right,
                ast.Mod: lambda: left % right,
                ast.Pow: lambda: left ** right
            }[type(node.op)]()
        else:
            raise ValueError("Only numeric constants and + - * / // % ** with parentheses are allowed.")
        if isinstance(value, int) and value.bit_length() > 256:
            raise ValueError("Integer result is too large.")
        if isinstance(value, float) and (not math.isfinite(value) or abs(value) > 1e100):
            raise ValueError("Result is outside the allowed numeric range.")
        return value
    return visit(tree)

WORKSPACE_FILES = {
    "workstation-ui": ("experiments/ai-workstation/index.html",
                       os.path.join(ROOT, "index.html")),
    "workstation-server": ("experiments/ai-workstation/server.py",
                           os.path.join(ROOT, "server.py")),
    "workstation-notes": ("experiments/ai-workstation/README.md",
                          os.path.join(ROOT, "README.md")),
    "repository-readme": ("README.md", os.path.join(REPO_ROOT, "README.md"))
}

def workspace_catalog():
    items = []
    for key, (label, path) in WORKSPACE_FILES.items():
        try:
            size = os.path.getsize(path)
            items.append({"id": key, "path": label, "bytes": size})
        except OSError:
            continue
    return items

COMMANDS = {
    "help": "help",
    "status": "status",
    "lscpu": "lscpu",
    "free -h": "free -h",
    "df -h": "df -h",
    "uname -a": "uname -a",
    "python3 --version": "python3 --version",
    "nproc": "nproc",
    "matrixflow matrix": "matrix",
    "matrixflow cpu": "cpu",
    "matrixflow disk": "disk",
    "matrixflow network": "network"
}

def terminal_command(command):
    if not isinstance(command, str) or len(command) > 80:
        raise ValueError("Command is invalid or too long.")
    command = command.strip().lower()
    if command not in COMMANDS:
        raise ValueError("Command not allowed. Type 'help' to see supported commands.")
    if command == "help":
        return {"output":
            "MATRIXFLOW REMOTE CONSOLE\n"
            "Read-only system commands:\n"
            "  status              live runner telemetry\n"
            "  lscpu               CPU model and logical cores\n"
            "  free -h              memory summary\n"
            "  df -h                workspace filesystem summary\n"
            "  uname -a             OS and kernel\n"
            "  python3 --version    Python runtime version\n"
            "  nproc                logical CPU count\n"
            "Bounded diagnostics:\n"
            "  matrixflow matrix    32x32 INT4-range reference multiply\n"
            "  matrixflow cpu       1.25-second CPU arithmetic sample\n"
            "  matrixflow disk      temporary disk write probe\n"
            "  matrixflow network   outbound DNS/TCP connectivity\n"
            "No arbitrary shell execution is exposed."}
    if command == "status":
        return {"output": json.dumps(status(), indent=2)}
    if command == "lscpu":
        c = cpu_info()
        return {"output": "Architecture: " + platform.machine() +
                "\nCPU: " + c["model"] + "\nLogical CPUs: " +
                str(c["logical_cores"]) + "\nLoad average: " +
                (", ".join(str(round(x, 2)) for x in c["load_average"]) or "n/a")}
    if command == "free -h":
        m = memory_info()
        return {"output": "               total       used       available\nMem:       " +
                "  ".join(_human(m[k]) for k in ("total_bytes", "used_bytes", "available_bytes"))}
    if command == "df -h":
        d = shutil.disk_usage(REPO_ROOT)
        used_pct = 100 * d.used / d.total if d.total else 0
        return {"output": "Filesystem: workspace volume\nSize: " + _human(d.total) +
                "\nUsed: " + _human(d.used) + "\nAvailable: " + _human(d.free) +
                "\nUse%: " + str(round(used_pct, 1)) + "%"}
    if command == "uname -a":
        return {"output": platform.platform() + " " + platform.release()}
    if command == "python3 --version":
        return {"output": "Python " + platform.python_version()}
    if command == "nproc":
        return {"output": str(os.cpu_count() or 1)}
    result = run_task(COMMANDS[command])
    return {"output": json.dumps(result, indent=2), "result": result}

def _human(number):
    value = float(number)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"

class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowWorkstation/1.0"
    def log_message(self, fmt, *args):
        print("HTTP", self.address_string(), fmt % args, flush=True)
    def send(self, code, body, content_type="application/json; charset=utf-8"):
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)
    def json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 16384:
            raise ValueError("Request body must be between 1 and 16384 bytes.")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("JSON object required.")
        return data
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            try:
                with open(os.path.join(ROOT, "index.html"), "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            except OSError as exc:
                self.send(500, str(exc), "text/plain; charset=utf-8")
        elif path == "/health":
            self.send(200, '{"ok":true,"service":"matrixflow-ai-workstation"}')
        elif path == "/api/status":
            self.send(200, json.dumps(status()))
        elif path == "/api/llm/status":
            self.send(200, json.dumps(ollama_status()))
        elif path == "/api/files":
            self.send(200, json.dumps({"files": workspace_catalog()}))
        elif path == "/api/file":
            key = parse_qs(parsed.query).get("id", [""])[0]
            item = WORKSPACE_FILES.get(key)
            if not item:
                self.send(404, '{"error":"file not in read-only allowlist"}')
                return
            content = read_text(item[1], None)
            if content is None:
                self.send(404, '{"error":"file unavailable"}')
                return
            self.send(200, json.dumps({"id": key, "path": item[0],
                                      "content": content[:40000]}))
        else:
            self.send(404, '{"error":"not found"}')
    def handle_chat(self):
        client_ip = self.client_address[0]
        now = time.time()
        if now - CHAT_LAST_BY_IP.get(client_ip, 0) < 2.0:
            self.send(429, json.dumps({"ok": False, "error": "Please wait two seconds between chat requests."}))
            return
        if not CHAT_LOCK.acquire(blocking=False):
            self.send(429, json.dumps({"ok": False, "error": "The single-model CPU queue is busy. Try again shortly."}))
            return
        headers_sent = False
        try:
            data = self.json_body()
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages or len(messages) > 8:
                raise ValueError("Send between 1 and 8 chat messages.")
            clean = [{"role": "system", "content":
                      "You are MatrixFlow Workstation Assistant. Help with computing, AI hardware, Linux and MatrixFlow engineering. Be clear and concise."}]
            user_seen = False
            for item in messages:
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    raise ValueError("Chat messages must use user or assistant roles.")
                content = item.get("content", "")
                if not isinstance(content, str) or not content.strip() or len(content) > 1800:
                    raise ValueError("Each message must contain 1–1800 characters.")
                if item["role"] == "user":
                    user_seen = True
                clean.append({"role": item["role"], "content": content})
            if not user_seen:
                raise ValueError("At least one user message is required.")
            selected_model = data.get("model", DEFAULT_LLM_MODEL)
            if selected_model not in LLM_MODELS:
                raise ValueError("Model selection is not in the workstation allowlist.")
            model_state = ollama_status()
            model_entry = model_state.get("models", {}).get(selected_model, {})
            if not model_entry.get("available"):
                raise RuntimeError("The selected Ollama model is not installed: " + selected_model)
            payload = {
                "model": selected_model, "messages": clean, "stream": True,
                "keep_alive": "5m",
                "options": {"temperature": 0.2, "top_p": 0.9,
                            "num_ctx": 2048, "num_predict": 160}
            }
            # Qwen3 can spend the generation budget in a separate thinking field.
            # This UI intentionally displays final answer content only, so request
            # non-thinking mode for Qwen3 to ensure the user sees a direct reply.
            if selected_model.lower().startswith("qwen3"):
                payload["think"] = False
            request = urllib.request.Request(
                OLLAMA_API + "/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST")
            CHAT_LAST_BY_IP[client_ip] = now
            with urllib.request.urlopen(request, timeout=240) as upstream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                headers_sent = True
                while True:
                    line = upstream.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
        except urllib.error.HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", "replace")
            if not headers_sent:
                self.send(502, json.dumps({"ok": False, "error": "Ollama request failed: " + detail[:220]}))
            else:
                self.wfile.write((json.dumps({"error": detail[:220]}) + "\n").encode())
                self.wfile.flush()
        except Exception as exc:
            if not headers_sent:
                self.send(400, json.dumps({"ok": False, "error": str(exc)[:260]}))
            else:
                try:
                    self.wfile.write((json.dumps({"error": str(exc)[:220]}) + "\n").encode())
                    self.wfile.flush()
                except OSError:
                    pass
        finally:
            CHAT_LOCK.release()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/chat":
            self.handle_chat()
            return
        try:
            data = self.json_body()
            if path == "/api/command":
                result = terminal_command(data.get("command", ""))
            elif path == "/api/task":
                result = {"result": run_task(data.get("task", ""))}
            elif path == "/api/calc":
                result = {"expression": data.get("expression", ""),
                          "result": safe_calculate(data.get("expression", ""))}
            else:
                self.send(404, '{"error":"not found"}')
                return
            self.send(200, json.dumps({"ok": True, **result}))
        except Exception as exc:
            self.send(400, json.dumps({"ok": False, "error": str(exc)[:260]}))
    def do_HEAD(self):
        if urlparse(self.path).path == "/health":
            self.send(200, "")
        else:
            self.send(404, "")
    def do_OPTIONS(self):
        self.send(204, "")

if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.daemon_threads = True
    print("MatrixFlow AI Workstation listening on 0.0.0.0:8000", flush=True)
    server.serve_forever()
