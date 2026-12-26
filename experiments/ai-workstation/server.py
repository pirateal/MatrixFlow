#!/usr/bin/env python3
"""MatrixFlow AI Workstation demo: telemetry plus bounded, allowlisted tools."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, urlsplit
import ast, ipaddress, json, math, os, platform, shutil, socket, ssl, subprocess, time, urllib.request, urllib.error, threading, secrets

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", ".."))
START = time.time()
PUBLIC_IP = {"value": "not checked", "at": 0}
MODEL_CATALOG = {
    "qwen2.5:1.5b": {"label":"Qwen2.5 1.5B","size":"0.99 GB","gb":0.99,"kind":"Dense","capabilities":["baseline","chat"],"fit":"easy"},
    "qwen3:4b": {"label":"Qwen3 4B","size":"2.5 GB","gb":2.5,"kind":"Dense","capabilities":["tools","thinking"],"fit":"easy"},
    "qwen3:8b-q4_K_M": {"label":"Qwen3 8B Q4_K_M","size":"5.2 GB","gb":5.2,"kind":"Dense","capabilities":["tools","thinking"],"fit":"good"},
    "qwen3.5:2b": {"label":"Qwen3.5 2B","size":"2.7–3.1 GB","gb":3.1,"kind":"Dense · Vision","capabilities":["tools","thinking","vision"],"fit":"easy"},
    "qwen3.5:4b": {"label":"Qwen3.5 4B","size":"3.3–4.0 GB","gb":4.0,"kind":"Dense · Vision","capabilities":["tools","thinking","vision"],"fit":"good"},
    "qwen3.5:9b-q4_K_M": {"label":"Qwen3.5 9B Q4_K_M","size":"6.6 GB","gb":6.6,"kind":"Dense · Vision","capabilities":["tools","thinking","vision"],"fit":"tight"},
    "deepseek-r1:7b": {"label":"DeepSeek-R1 7B","size":"4.7 GB","gb":4.7,"kind":"Dense · Reasoning","capabilities":["reasoning"],"fit":"good"},
    "llama3.1:8b": {"label":"Llama 3.1 8B","size":"4.9 GB","gb":4.9,"kind":"Dense","capabilities":["tools"],"fit":"good"},
    "granite4:tiny-h": {"label":"IBM Granite 4 Tiny-H","size":"4.2 GB","gb":4.2,"kind":"Hybrid Mamba-2","capabilities":["tools","enterprise"],"fit":"good"},
    "aga/OLMoE:7b": {"label":"OLMoE 7B · 1B active","size":"4.2 GB","gb":4.2,"kind":"Mixture of Experts","capabilities":["moe","research"],"fit":"good"},
    "qwen3:30b-a3b": {"label":"Qwen3 30B-A3B","size":"19 GB","gb":19.0,"kind":"Mixture of Experts","capabilities":["moe","tools","thinking"],"fit":"too-large"},
}
DEFAULT_LLM_MODEL = "qwen3:8b-q4_K_M"
OLLAMA_API = "http://127.0.0.1:11434"
SESSION_TOKEN = os.environ.get("MF_SESSION_TOKEN", "")
CHAT_LOCK = threading.Lock()
CHAT_LAST_BY_IP = {}
PULL_STATE = {"active":False,"model":None,"status":"idle","last_line":"","error":None,"started_at":None,"finished_at":None}
PULL_THREAD = None
PULL_LOCK = threading.Lock()
EXTERNAL_PROVIDER = {"protocol":None,"base_url":None,"model":None,"api_key":None,"configured":False}
EXTERNAL_LOCK = threading.Lock()

def ollama_status():
    try:
        req = urllib.request.Request(OLLAMA_API + "/api/tags")
        with urllib.request.urlopen(req, timeout=3) as response:
            payload = json.loads(response.read(262144))
        names = [item.get("name", "").lower() for item in payload.get("models", [])]
        models = {}
        for model, meta in MODEL_CATALOG.items():
            present = any(name == model.lower() or name.startswith(model.lower() + ":") for name in names)
            models[model] = {"available":present, **meta}
        return {"engine":"Ollama","model":DEFAULT_LLM_MODEL,
                "available":models.get(DEFAULT_LLM_MODEL,{}).get("available",False),
                "models":models,"installed":[x for x,v in models.items() if v["available"]],
                "pull":dict(PULL_STATE),"state":"ready"}
    except Exception as exc:
        return {"engine":"Ollama","model":DEFAULT_LLM_MODEL,"available":False,
                "models":{k:{"available":False,**v} for k,v in MODEL_CATALOG.items()},
                "installed":[],"pull":dict(PULL_STATE),"state":"offline","error":str(exc)[:160]}

def _pull_model_worker(model):
    global PULL_STATE
    with PULL_LOCK:
        PULL_STATE.update(active=True,model=model,status="starting",last_line="",error=None,started_at=time.time(),finished_at=None)
    try:
        proc = subprocess.Popen(["ollama","pull",model],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                text=True,bufsize=1,env=os.environ.copy())
        for line in proc.stdout:
            clean = line.strip()
            if clean:
                PULL_STATE["last_line"] = clean[-220:]
                PULL_STATE["status"] = "downloading"
        code = proc.wait()
        if code == 0:
            PULL_STATE.update(active=False,status="complete",last_line="Model downloaded and registered.",finished_at=time.time())
        else:
            PULL_STATE.update(active=False,status="failed",error="ollama pull exited with code "+str(code),finished_at=time.time())
    except Exception as exc:
        PULL_STATE.update(active=False,status="failed",error=str(exc)[:220],finished_at=time.time())

def start_model_pull(model):
    global PULL_THREAD
    if model not in MODEL_CATALOG:
        raise ValueError("Model is not in the curated catalogue.")
    if MODEL_CATALOG[model]["fit"] == "too-large":
        raise ValueError("This model exceeds this runner's practical RAM budget. Use an external API or a larger machine.")
    with PULL_LOCK:
        if PULL_STATE.get("active"):
            raise ValueError("Another model download is already running.")
        PULL_STATE.update(active=True,model=model,status="queued",last_line="",error=None,started_at=time.time(),finished_at=None)
        PULL_THREAD = threading.Thread(target=_pull_model_worker,args=(model,),daemon=True)
        PULL_THREAD.start()
    return {"started":True,"model":model}

def _validate_external_base(protocol, base_url):
    if protocol not in ("openai","ollama"):
        raise ValueError("Select OpenAI-compatible or Ollama-compatible protocol.")
    if not isinstance(base_url,str) or len(base_url)>300:
        raise ValueError("Base URL must be a valid HTTPS URL under 300 characters.")
    parts = urlsplit(base_url.strip())
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("External API must use HTTPS and must not include credentials, query strings or fragments.")
    if parts.port not in (None,443):
        raise ValueError("Only standard HTTPS port 443 is supported.")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith((".local",".localhost",".internal")):
        raise ValueError("Local and private network hostnames are not accepted.")
    try:
        resolved = socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
        addresses = {x[4][0] for x in resolved}
        if not addresses:
            raise ValueError("The API hostname did not resolve.")
        for address in addresses:
            ip = ipaddress.ip_address(address.split("%")[0])
            if not ip.is_global:
                raise ValueError("The API hostname resolves to a private or reserved address.")
    except socket.gaierror:
        raise ValueError("The API hostname could not be resolved from the runner.")
    path = parts.path.rstrip("/")
    if protocol == "openai" and not path.endswith("/v1"):
        raise ValueError("For OpenAI-compatible APIs, Base URL should normally end in /v1.")
    if protocol == "ollama" and not path.endswith("/api"):
        raise ValueError("For Ollama-compatible APIs, Base URL should normally end in /api.")
    return parts.scheme + "://" + parts.netloc + path

def external_provider_status():
    with EXTERNAL_LOCK:
        cfg=dict(EXTERNAL_PROVIDER)
    if not cfg["configured"]:
        return {"configured":False}
    return {"configured":True,"protocol":cfg["protocol"],
            "base_url":cfg["base_url"],"model":cfg["model"],
            "api_key_set":bool(cfg.get("api_key"))}

def _provider_headers(protocol, key):
    headers={"Content-Type":"application/json","User-Agent":"MatrixFlow-Model-Hub/1.0"}
    if key:
        headers["Authorization"]="Bearer "+key
    return headers

def _external_tool_definitions():
    """The only tools an external model may request from this workstation."""
    return [
        {"type":"function","function":{
            "name":"get_runner_status",
            "description":"Read CPU, memory, disk and uptime telemetry from this MatrixFlow runner.",
            "parameters":{"type":"object","properties":{},"additionalProperties":False}}},
        {"type":"function","function":{
            "name":"run_matrixflow_matrix_probe",
            "description":"Run the deterministic 32x32 INT4-range matrix multiply reference probe.",
            "parameters":{"type":"object","properties":{},"additionalProperties":False}}}
    ]

class _RejectExternalRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward bearer credentials to an unexpected redirect target.
        return None

_EXTERNAL_OPENER = urllib.request.build_opener(_RejectExternalRedirect)

def _external_urlopen(request, timeout):
    """Open only the configured endpoint; external redirects are deliberately blocked."""
    return _EXTERNAL_OPENER.open(request, timeout=timeout)

def _external_request(protocol, base_url, model, key, messages, tools_enabled=False):
    if protocol == "openai":
        url=base_url+"/chat/completions"
        payload={"model":model,"messages":messages,"stream":True,"max_tokens":160,
                 "temperature":0.2,"stream_options":{"include_usage":True}}
        if tools_enabled:
            payload["tools"]=_external_tool_definitions()
            payload["tool_choice"]="auto"
    else:
        url=base_url+"/chat"
        payload={"model":model,"messages":messages,"stream":True,"keep_alive":"5m",
                 "options":{"num_ctx":2048,"num_predict":160,"temperature":0.2}}
        if tools_enabled:
            payload["tools"]=_external_tool_definitions()
    # OpenAI-compatible services differ on optional fields. Retry only when a 400/422
    # explicitly identifies one of these fields as unsupported; never retry auth or
    # model errors, and never print request headers or credentials.
    while True:
        request=urllib.request.Request(url,data=json.dumps(payload).encode("utf-8"),
                                      headers=_provider_headers(protocol,key),method="POST")
        try:
            return _external_urlopen(request,timeout=240)
        except urllib.error.HTTPError as exc:
            detail=exc.read(2000).decode("utf-8","replace")
            exc.mf_detail=detail
            lowered=detail.lower()
            unsupported=("unsupported parameter" in lowered or "unknown parameter" in lowered
                         or "unrecognized parameter" in lowered or "not supported" in lowered)
            if protocol!="openai" or exc.code not in (400,422) or not unsupported:
                raise
            if "stream_options" in lowered and "stream_options" in payload:
                payload.pop("stream_options",None)
                continue
            if "max_tokens" in lowered and "max_tokens" in payload:
                payload["max_completion_tokens"]=payload.pop("max_tokens")
                continue
            if "temperature" in lowered and "temperature" in payload:
                payload.pop("temperature",None)
                continue
            raise
def _matrixflow_tool_result(name, arguments=None):
    """Execute one bounded, read-only diagnostic; never dispatch arbitrary commands."""
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict) or arguments:
        raise ValueError("MatrixFlow tools do not accept arguments.")
    if name == "get_runner_status":
        d=status()
        return {"cpu":d["cpu"],"memory":d["memory"],"disk":d["disk"],"uptime_seconds":d["uptime_seconds"]}
    if name == "run_matrixflow_matrix_probe":
        return matrix_probe()
    raise ValueError("Tool is not in the MatrixFlow safe-tool allowlist.")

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
        targets = ("github.com", "api.ipify.org", "cloudflare.com",
                   "api.openai.com", "ollama.com")
        tls_context = ssl.create_default_context()
        for host in targets:
            t0 = time.perf_counter()
            try:
                addresses = sorted({item[4][0] for item in socket.getaddrinfo(
                    host, 443, type=socket.SOCK_STREAM)})
                with socket.create_connection((host, 443), timeout=4) as raw:
                    with tls_context.wrap_socket(raw, server_hostname=host) as secured:
                        results[host] = {
                            "dns": "PASS", "addresses": addresses[:6],
                            "tcp_443": "PASS", "tls": secured.version(),
                            "seconds": round(time.perf_counter() - t0, 3)}
            except Exception as exc:
                results[host] = {"dns_tcp_tls": "FAIL", "error": str(exc)[:160]}
        http_checks = {}
        probes = {
            "openai": ("https://api.openai.com/v1/models", 401),
            "ollama": ("https://ollama.com/api/tags", 200)
        }
        for name, (url, expected) in probes.items():
            t0 = time.perf_counter()
            request = urllib.request.Request(url, headers={
                "User-Agent": "MatrixFlow-External-API-Diagnostics/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    code = response.status
                    raw = response.read(2 * 1024 * 1024)
            except urllib.error.HTTPError as exc:
                code = exc.code
                raw = exc.read(2 * 1024 * 1024)
            except Exception as exc:
                http_checks[name] = {"reachable": False, "error": str(exc)[:180]}
                continue
            detail = {"http_status": code, "expected_without_key": expected,
                      "seconds": round(time.perf_counter() - t0, 3)}
            if name == "ollama" and code == 200:
                try:
                    detail["public_model_count"] = len(json.loads(raw).get("models", []))
                except Exception:
                    detail["public_model_count"] = None
            detail["result"] = ("PASS" if code == expected else "UNEXPECTED STATUS")
            if name == "openai" and code == 401:
                detail["note"] = "Endpoint reached; authentication is required for model access."
            http_checks[name] = detail
        return {"task": "Outbound DNS, TCP, TLS and external API checks",
                "targets": results, "http_api_checks": http_checks}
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
            self.send(200, '{"ok":true,"service":"matrixflow-model-hub"}')
        elif path.startswith("/api/") and not self.require_session():
            return
        elif path == "/api/status":
            self.send(200, json.dumps(status()))
        elif path == "/api/llm/status" or path == "/api/models":
            state=ollama_status()
            self.send(200, json.dumps({"catalog":MODEL_CATALOG,**state}))
        elif path == "/api/provider/status":
            self.send(200, json.dumps(external_provider_status()))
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
    def require_session(self):
        if not SESSION_TOKEN:
            return True
        supplied=self.headers.get("Authorization","")
        expected="Bearer "+SESSION_TOKEN
        if not secrets.compare_digest(supplied,expected):
            self.send(401,'{"ok":false,"error":"Session token required. Open the workstation link supplied for this session."}')
            return False
        return True

    def _validated_messages(self, messages):
        if not isinstance(messages,list) or not messages or len(messages)>8:
            raise ValueError("Send between 1 and 8 chat messages.")
        clean=[{"role":"system","content":"You are MatrixFlow Workstation Assistant. Help with computing, AI hardware, Linux and MatrixFlow engineering. Be clear and concise."}]
        user_seen=False
        for item in messages:
            if not isinstance(item,dict) or item.get("role") not in ("user","assistant"):
                raise ValueError("Chat messages must use user or assistant roles.")
            content=item.get("content","")
            if not isinstance(content,str) or not content.strip() or len(content)>1800:
                raise ValueError("Each message must contain 1–1800 characters.")
            if item["role"]=="user":
                user_seen=True
            clean.append({"role":item["role"],"content":content})
        if not user_seen:
            raise ValueError("At least one user message is required.")
        return clean

    def handle_chat(self):
        client_ip=self.client_address[0]
        now=time.time()
        if now-CHAT_LAST_BY_IP.get(client_ip,0)<2.0:
            self.send(429,json.dumps({"ok":False,"error":"Please wait two seconds between chat requests."}))
            return
        if not CHAT_LOCK.acquire(blocking=False):
            self.send(429,json.dumps({"ok":False,"error":"The local model queue is busy. Try again shortly."}))
            return
        headers_sent=False
        try:
            data=self.json_body()
            clean=self._validated_messages(data.get("messages"))
            selected_model=data.get("model",DEFAULT_LLM_MODEL)
            if selected_model not in MODEL_CATALOG:
                raise ValueError("Model selection is not in the curated catalogue.")
            model_state=ollama_status()
            model_entry=model_state.get("models",{}).get(selected_model,{})
            if not model_entry.get("available"):
                raise RuntimeError("This model has not been downloaded yet.")
            use_tools=bool(data.get("tools",False))
            if use_tools:
                tools=[
                    {"type":"function","function":{"name":"get_runner_status",
                     "description":"Return CPU, memory, disk and uptime telemetry for this MatrixFlow runner.",
                     "parameters":{"type":"object","properties":{},"required":[]}}},
                    {"type":"function","function":{"name":"run_matrixflow_matrix_probe",
                     "description":"Run the safe deterministic 32x32 INT4-range MatrixFlow reference matrix multiply.",
                     "parameters":{"type":"object","properties":{},"required":[]}}}
                ]
                tool_payload={"model":selected_model,"messages":clean,"tools":tools,"stream":False,
                              "options":{"temperature":0,"num_ctx":2048,"num_predict":120}}
                req=urllib.request.Request(OLLAMA_API+"/api/chat",data=json.dumps(tool_payload).encode(),
                                          headers={"Content-Type":"application/json"},method="POST")
                with urllib.request.urlopen(req,timeout=180) as resp:
                    first=json.loads(resp.read(2*1024*1024))
                assistant_msg=first.get("message",{})
                tool_calls=assistant_msg.get("tool_calls") or []
                if tool_calls:
                    clean.append(assistant_msg)
                    executed=[]
                    for call in tool_calls[:2]:
                        function=call.get("function",{})
                        name=function.get("name","")
                        result=_matrixflow_tool_result(name)
                        clean.append({"role":"tool","tool_name":name,"content":json.dumps(result)[:3000]})
                        executed.append({"tool":name,"result":result})
                    self.send_response(200)
                    self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("X-Accel-Buffering","no")
                    self.end_headers()
                    headers_sent=True
                    self.wfile.write((json.dumps({"tool_results":executed})+"\\n").encode())
                    self.wfile.flush()
                else:
                    content=assistant_msg.get("content","The model did not request a MatrixFlow tool.")
                    result={"message":{"content":content},"done":True,
                            "eval_count":first.get("eval_count"),"eval_duration":first.get("eval_duration")}
                    raw=(json.dumps(result)+"\\n").encode()
                    self.send(200,raw,"application/x-ndjson; charset=utf-8")
                    headers_sent=True
                    return
            payload={"model":selected_model,"messages":clean,"stream":True,"keep_alive":"5m",
                     "options":{"temperature":0.2,"top_p":0.9,"num_ctx":2048,"num_predict":160}}
            request=urllib.request.Request(OLLAMA_API+"/api/chat",data=json.dumps(payload).encode(),
                                          headers={"Content-Type":"application/json"},method="POST")
            CHAT_LAST_BY_IP[client_ip]=now
            with urllib.request.urlopen(request,timeout=240) as upstream:
                if not headers_sent:
                    self.send_response(200)
                    self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("X-Accel-Buffering","no")
                    self.end_headers()
                    headers_sent=True
                for line in upstream:
                    self.wfile.write(line)
                    self.wfile.flush()
        except urllib.error.HTTPError as exc:
            detail=exc.read(1000).decode("utf-8","replace")
            if not headers_sent:
                self.send(502,json.dumps({"ok":False,"error":"Ollama request failed: "+detail[:220]}))
            else:
                try:
                    self.wfile.write((json.dumps({"error":detail[:220]})+"\\n").encode()); self.wfile.flush()
                except OSError:
                    pass
        except Exception as exc:
            if not headers_sent:
                self.send(400,json.dumps({"ok":False,"error":str(exc)[:260]}))
            else:
                try:
                    self.wfile.write((json.dumps({"error":str(exc)[:220]})+"\\n").encode()); self.wfile.flush()
                except OSError:
                    pass
        finally:
            CHAT_LOCK.release()

    def handle_provider_chat(self):
        client_ip=self.client_address[0]
        now=time.time()
        if now-CHAT_LAST_BY_IP.get(client_ip,0)<2.0:
            self.send(429,json.dumps({"ok":False,"error":"Please wait two seconds between chat requests."}))
            return
        if not CHAT_LOCK.acquire(blocking=False):
            self.send(429,json.dumps({"ok":False,"error":"The inference queue is busy. Try again shortly."}))
            return
        headers_sent=False
        started=time.perf_counter()
        try:
            data=self.json_body()
            messages=self._validated_messages(data.get("messages"))
            with EXTERNAL_LOCK:
                cfg=dict(EXTERNAL_PROVIDER)
            if not cfg.get("configured"):
                raise ValueError("Configure and test an external API endpoint first.")
            use_tools=bool(data.get("tools",False))
            CHAT_LAST_BY_IP[client_ip]=now

            def begin_stream():
                nonlocal headers_sent
                if not headers_sent:
                    self.send_response(200)
                    self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("X-Accel-Buffering","no")
                    self.end_headers()
                    headers_sent=True

            def emit(payload):
                begin_stream()
                self.wfile.write((json.dumps(payload,separators=(",",":"))+"\n").encode("utf-8"))
                self.wfile.flush()

            def consume_once(history, allow_tools):
                tool_calls={}
                output_tokens=None
                prompt_tokens=None
                provider_stats={}
                with _external_request(cfg["protocol"],cfg["base_url"],cfg["model"],
                                       cfg.get("api_key"),history,tools_enabled=allow_tools) as upstream:
                    if cfg["protocol"]=="ollama":
                        for raw in upstream:
                            line=raw.decode("utf-8","replace").strip()
                            if not line:
                                continue
                            try:
                                item=json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            message=item.get("message") or {}
                            content=message.get("content")
                            if content:
                                emit({"message":{"content":content}})
                            for index,call in enumerate(message.get("tool_calls") or []):
                                function=call.get("function") or {}
                                tool_calls[index]={
                                    "id":call.get("id") or ("mf-tool-"+str(index+1)),
                                    "type":"function",
                                    "function":{"name":function.get("name",""),
                                                "arguments":function.get("arguments",{})}
                                }
                            for field in ("eval_count","prompt_eval_count","eval_duration","total_duration"):
                                if item.get(field) is not None:
                                    provider_stats[field]=item[field]
                        output_tokens=provider_stats.get("eval_count")
                        prompt_tokens=provider_stats.get("prompt_eval_count")
                    else:
                        for raw in upstream:
                            line=raw.decode("utf-8","replace").strip()
                            if not line.startswith("data:"):
                                continue
                            payload=line[5:].strip()
                            if payload=="[DONE]":
                                break
                            try:
                                item=json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            choices=item.get("choices") or []
                            if choices:
                                delta=choices[0].get("delta") or {}
                                content=delta.get("content")
                                if content:
                                    emit({"message":{"content":content}})
                                for call in delta.get("tool_calls") or []:
                                    index=call.get("index",0)
                                    entry=tool_calls.setdefault(index,{
                                        "id":"mf-tool-"+str(index+1),"type":"function",
                                        "function":{"name":"","arguments":""}})
                                    if call.get("id"):
                                        entry["id"]=call["id"]
                                    fn=call.get("function") or {}
                                    if fn.get("name"):
                                        entry["function"]["name"]+=fn["name"]
                                    if fn.get("arguments"):
                                        entry["function"]["arguments"]+=fn["arguments"]
                            usage=item.get("usage") or {}
                            if usage.get("completion_tokens") is not None:
                                output_tokens=usage["completion_tokens"]
                            if usage.get("prompt_tokens") is not None:
                                prompt_tokens=usage["prompt_tokens"]
                return list(tool_calls.values()),output_tokens,prompt_tokens,provider_stats

            tool_calls,output_tokens,prompt_tokens,provider_stats=consume_once(messages,use_tools)
            if tool_calls and use_tools:
                executed=[]
                assistant_calls=[]
                tool_messages=[]
                for index,call in enumerate(tool_calls):
                    call_id=call.get("id") or ("mf-tool-"+str(index+1))
                    function=call.get("function") or {}
                    name=function.get("name","")
                    raw_args=function.get("arguments",{})
                    try:
                        arguments=json.loads(raw_args) if isinstance(raw_args,str) else raw_args
                        if index>=2:
                            raise ValueError("At most two MatrixFlow tool calls are allowed per request.")
                        result=_matrixflow_tool_result(name,arguments)
                        tool_result={"ok":True,"result":result}
                    except Exception as exc:
                        tool_result={"ok":False,"error":str(exc)[:180]}
                    executed.append({"tool":name or "unknown","result":tool_result})
                    formatted_arguments = (arguments if cfg["protocol"]=="ollama"
                                          else raw_args if isinstance(raw_args,str) else json.dumps(raw_args))
                    assistant_calls.append({
                        "id":call_id,"type":"function",
                        "function":{"name":name,"arguments":formatted_arguments}
                    })
                    tool_messages.append({"role":"tool","tool_call_id":call_id,"content":json.dumps(tool_result)[:3000]})
                if cfg["protocol"]=="ollama":
                    # Ollama's native chat format accepts the assistant tool-call message,
                    # followed by one tool-role result message for each call.
                    assistant_message={"role":"assistant","content":"","tool_calls":assistant_calls}
                    history=messages+[assistant_message]+[
                        {"role":"tool","content":m["content"]} for m in tool_messages
                    ]
                else:
                    history=messages+[
                        {"role":"assistant","content":None,"tool_calls":assistant_calls}
                    ]+tool_messages
                emit({"tool_results":executed})
                # One tool round only: the follow-up is a normal streamed assistant response.
                tool_calls,output_tokens,prompt_tokens,provider_stats=consume_once(history,False)

            elapsed=max(0.001,time.perf_counter()-started)
            done={"done":True,"eval_count":output_tokens,"prompt_eval_count":prompt_tokens,
                  "eval_duration":provider_stats.get("eval_duration",int(elapsed*1e9)),
                  "total_duration":provider_stats.get("total_duration",int(elapsed*1e9)),
                  "provider_timing":"provider usage when available; otherwise server wall time"}
            emit(done)
        except urllib.error.HTTPError as exc:
            detail=getattr(exc,"mf_detail","") or exc.read(1200).decode("utf-8","replace")
            if not headers_sent:
                self.send(502,json.dumps({"ok":False,"error":"External API returned HTTP "+str(exc.code)+": "+detail[:220]}))
            else:
                try:
                    self.wfile.write((json.dumps({"error":"External API HTTP "+str(exc.code)+": "+detail[:180]})+"\n").encode())
                    self.wfile.flush()
                except OSError:
                    pass
        except Exception as exc:
            if not headers_sent:
                self.send(400,json.dumps({"ok":False,"error":str(exc)[:260]}))
            else:
                try:
                    self.wfile.write((json.dumps({"error":str(exc)[:220]})+"\n").encode())
                    self.wfile.flush()
                except OSError:
                    pass
        finally:
            CHAT_LOCK.release()
    def do_POST(self):
        path = urlparse(self.path).path
        if not self.require_session():
            return
        if path == "/api/chat":
            self.handle_chat()
            return
        if path == "/api/provider/chat":
            self.handle_provider_chat()
            return
        try:
            data = self.json_body()
            if path == "/api/models/pull":
                result=start_model_pull(data.get("model",""))
            elif path == "/api/provider/config":
                action=data.get("action","save")
                if action=="clear":
                    with EXTERNAL_LOCK:
                        EXTERNAL_PROVIDER.update(protocol=None,base_url=None,model=None,api_key=None,configured=False)
                    result={"configured":False}
                else:
                    protocol=data.get("protocol","")
                    base_url=_validate_external_base(protocol,data.get("base_url",""))
                    model=data.get("model","")
                    api_key=data.get("api_key","")
                    if not isinstance(model,str) or not model.strip() or len(model)>160:
                        raise ValueError("Enter a model ID (maximum 160 characters).")
                    if not isinstance(api_key,str) or len(api_key)>3000:
                        raise ValueError("API key is too long.")
                    with EXTERNAL_LOCK:
                        EXTERNAL_PROVIDER.update(protocol=protocol,base_url=base_url,model=model.strip(),
                                                 api_key=api_key.strip(),configured=True)
                    result={"configured":True,"protocol":protocol,"base_url":base_url,"model":model.strip(),
                            "api_key_set":bool(api_key.strip()),"storage":"runner memory only"}
            elif path == "/api/provider/test":
                if not EXTERNAL_PROVIDER.get("configured"):
                    raise ValueError("Save an external provider configuration first.")
                cfg=dict(EXTERNAL_PROVIDER)
                suffix="/models" if cfg["protocol"]=="openai" else "/tags"
                request=urllib.request.Request(cfg["base_url"]+suffix,headers=_provider_headers(cfg["protocol"],cfg.get("api_key")))
                with _external_urlopen(request,timeout=20) as response:
                    payload=json.loads(response.read(2*1024*1024))
                if cfg["protocol"]=="openai":
                    models=[x.get("id","") for x in payload.get("data",[]) if x.get("id")]
                else:
                    models=[x.get("name","") for x in payload.get("models",[]) if x.get("name")]
                result={"ok":True,"provider":cfg["protocol"],"models":models[:50],"model_count":len(models)}
            elif path == "/api/command":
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
