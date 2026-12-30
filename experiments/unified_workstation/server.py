#!/usr/bin/env python3
"""Local MatrixFlow workstation control plane.

The web server binds to loopback only. It exposes a fixed Docker Compose
service allowlist, bounded Ollama tool-calling agents, and isolated agent
workspaces. It never offers arbitrary shell execution.
"""
from __future__ import annotations

import ipaddress
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path\nfrom swarm import SwarmOrchestrator

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
COMPOSE_FILE = ROOT / "docker-compose.yml"
STATE_DIR = ROOT / "state"
WORKSPACE_ROOT = STATE_DIR / "workspaces"
INDEX_FILE = ROOT / "index.html"
MAX_BODY = 64 * 1024
MAX_FILE = 96 * 1024
MAX_MODEL_RESPONSE = 2 * 1024 * 1024
ALLOWED_ROLES = {
    "coordinator", "architect", "planner", "coder", "reviewer", "operations"
}
SWARM_ROLES = ("coordinator", "architect", "planner", "coder", "reviewer", "operations")
SWARM = SwarmOrchestrator(STATE_DIR / "swarm-state.json", SWARM_ROLES)

ROLE_PROMPTS = {
    "coordinator": "You are the MatrixFlow coordinator. Break the request into precise stages, identify dependencies and risks, and delegate by writing clear artifacts into your own workspace. Do not claim work was executed unless a tool result proves it.",
    "architect": "You are the MatrixFlow systems architect. Focus on interfaces, CPU/cache-aware design, Linux/x86-64/ARM64 portability, distributed routing, persistence and failure modes. Read project files when useful and write architecture notes into your own workspace.",
    "planner": "You are the MatrixFlow engineering planner. Produce concrete, testable work plans with acceptance criteria, exact file paths and rollback considerations. Save plans in your own workspace.",
    "coder": "You are the MatrixFlow implementation agent. Inspect relevant project files, then create or revise proposed source files only in your own isolated workspace. Do not write into the repository and do not claim tests have run.",
    "reviewer": "You are the independent MatrixFlow reviewer. Inspect repository files and other agents' workspace outputs. Look for security, correctness, portability and test gaps. Write review findings only in your own workspace.",
    "operations": "You are the MatrixFlow Linux and distributed-operations specialist. Diagnose service, worker, network and resource issues using read-only inspection tools. Write operational runbooks in your own workspace."
}
COUNCIL_MODEL_PREFERENCES = {
    "planner": "qwen3:4b",
    "architect": "qwen3:8b",
    "coder": "qwen2.5-coder:3b",
    "reviewer": "qwen3:4b",
}
MODEL_CATALOG = {
    "qwen3:4b": "Qwen 3 4B — general tool-calling default",
    "qwen2.5-coder:3b": "Qwen 2.5 Coder 3B — code specialist",
    "qwen3:8b": "Qwen 3 8B — larger general model",
    "qwen2.5:1.5b": "Qwen 2.5 1.5B — lightweight fallback"
}
TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "workspace_list", "description": "List files in all named agent workspaces. Read-only.", "parameters": {"type": "object", "properties": {"role": {"type": "string", "enum": sorted(ALLOWED_ROLES)}}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "workspace_read", "description": "Read a text file from any agent workspace, using a path such as coder/proposal.py. Read-only.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "workspace_write", "description": "Write a proposed text file into your own isolated agent workspace only. It cannot modify the repository.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "workspace_test_python", "description": "Run one Python file from your own agent workspace in an offline, read-only, CPU/memory/process-limited Docker sandbox. No repository or host files are mounted.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "project_read", "description": "Read a text file from the MatrixFlow repository without modifying it. Use a repository-relative path.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "system_inspect", "description": "Read safe host and local service status.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "matrixflow_benchmark", "description": "Run a bounded deterministic integer matrix multiplication reference test (not a hardware accelerator benchmark).", "parameters": {"type": "object", "properties": {"size": {"type": "integer", "enum": [16, 32, 48, 64]}}, "required": ["size"], "additionalProperties": False}}}
]
AGENT_LOCK = threading.Lock()


def load_env_file() -> None:
    """Load non-overriding KEY=VALUE settings from the local .env file."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()
OLLAMA_BASE_URL = os.environ.get(
    "MATRIXFLOW_OLLAMA_BASE_URL",
    os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
).rstrip("/")
BUNDLED_OLLAMA = os.environ.get("MATRIXFLOW_BUNDLED_OLLAMA", "0") == "1"


def _loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _safe_relative(value: object) -> Path:
    if not isinstance(value, str) or not value.strip() or len(value) > 240:
        raise ValueError("A short relative file path is required.")
    candidate = Path(value.replace("\\", "/"))
    if candidate.is_absolute() or any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError("Absolute paths and path traversal are not allowed.")
    if any(part.startswith(".") for part in candidate.parts):
        raise ValueError("Hidden paths are not allowed.")
    return candidate


def _text_extension(path: Path) -> bool:
    return path.suffix.lower() in {
        ".md", ".txt", ".py", ".json", ".yaml", ".yml", ".toml",
        ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".js", ".ts",
        ".html", ".css", ".sh", ".bat", ".ini", ".cfg"
    }


def workspace_path(role: str, relative: str, *, write: bool = False) -> Path:
    if role not in ALLOWED_ROLES:
        raise ValueError("Unknown agent workspace.")
    rel = _safe_relative(relative)
    # Read and write both remain inside the named role's own directory.
    # Cross-agent reads are performed by workspace_read after validating the
    # role prefix; writes never accept another role's prefix.
    role_root = WORKSPACE_ROOT / role
    if not _within(role_root, WORKSPACE_ROOT):
        raise ValueError("Agent workspace root must not be a symlink outside storage.")
    base = role_root.resolve()
    target = (base / rel).resolve()
    if not _within(target, base):
        raise ValueError("Workspace path escaped its allowed root.")
    if not _text_extension(target):
        raise ValueError("Only approved text and source-code file types are allowed.")
    return target


def project_path(relative: str) -> Path:
    rel = _safe_relative(relative)
    target = (REPO_ROOT / rel).resolve()
    if not _within(target, REPO_ROOT) or not _text_extension(target):
        raise ValueError("Repository read is outside the allowed text-file scope.")
    return target


def workspace_listing(role: str | None = None) -> list[dict]:
    roles = [role] if role else sorted(ALLOWED_ROLES)
    rows = []
    for item_role in roles:
        if item_role not in ALLOWED_ROLES:
            continue
        folder = WORKSPACE_ROOT / item_role
        folder.mkdir(parents=True, exist_ok=True)
        for path in sorted(folder.rglob("*")):
            if path.is_file() and _within(path, folder) and _text_extension(path):
                try:
                    rows.append({
                        "role": item_role,
                        "path": path.relative_to(WORKSPACE_ROOT).as_posix(),
                        "bytes": path.stat().st_size
                    })
                except OSError:
                    continue
                if len(rows) >= 400:
                    return rows
    return rows


def host_status() -> dict:
    disk = shutil.disk_usage(REPO_ROOT)
    memory_total = memory_available = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {}
        try:
            for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable"):
                    values[parts[0].rstrip(":")] = int(parts[1]) * 1024
            memory_total = values.get("MemTotal")
            memory_available = values.get("MemAvailable")
        except (OSError, ValueError):
            pass
    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count() or 1,
        "memory_total_bytes": memory_total,
        "memory_available_bytes": memory_available,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "uptime_seconds": round(time.monotonic(), 1)
    }


def compose_services() -> dict:
    try:
        command = ["docker", "compose", "-f", str(COMPOSE_FILE), "ps", "--all", "--format", "json"]
        result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=12)
        if result.returncode != 0:
            return {"available": False, "services": [], "detail": result.stderr[-600:]}
        rows = []
        raw = result.stdout.strip()
        if raw.startswith("["):
            parsed = json.loads(raw) if raw else []
        else:
            parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for item in parsed:
            rows.append({
                "name": str(item.get("Name", item.get("Service", "service")))[:80],
                "service": str(item.get("Service", ""))[:48],
                "state": str(item.get("State", "unknown"))[:32],
                "status": str(item.get("Status", ""))[:100],
                "ports": str(item.get("Publishers", ""))[:120]
            })
        return {"available": True, "services": rows}
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"available": False, "services": [], "detail": str(exc)[:500]}


def ollama_request(path: str, payload: dict | None = None, timeout: int = 12) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(MAX_MODEL_RESPONSE + 1)
    if len(raw) > MAX_MODEL_RESPONSE:
        raise RuntimeError("Model server response exceeded size limit.")
    decoded = json.loads(raw.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise RuntimeError("Model server returned an invalid response.")
    return decoded


def model_status() -> dict:
    try:
        payload = ollama_request("/api/tags")
        names = sorted({
            str(item.get("name", ""))
            for item in payload.get("models", [])
            if isinstance(item, dict) and item.get("name")
        })
        models = [
            {"name": name, "label": MODEL_CATALOG[name], "installed": name in names}
            for name in MODEL_CATALOG
        ]
        extras = [{"name": name, "label": "Installed Ollama model", "installed": True}
                  for name in names if name not in MODEL_CATALOG]
        return {"online": True, "base_url": OLLAMA_BASE_URL, "models": models + extras}
    except Exception as exc:
        return {"online": False, "base_url": OLLAMA_BASE_URL, "models": [],
                "error": (type(exc).__name__ + ": " + str(exc))[:300]}


def _tool_workspace_list(arguments: dict) -> dict:
    role = arguments.get("role")
    if role is not None and role not in ALLOWED_ROLES:
        raise ValueError("Unknown workspace role.")
    return {"files": workspace_listing(role)}


def _tool_workspace_read(arguments: dict) -> dict:
    path = _safe_relative(arguments.get("path"))
    if len(path.parts) < 2 or path.parts[0] not in ALLOWED_ROLES:
        raise ValueError("Read path must begin with an agent workspace name.")
    target = workspace_path(path.parts[0], Path(*path.parts[1:]).as_posix())
    if not target.is_file():
        raise FileNotFoundError("Workspace file does not exist.")
    if target.stat().st_size > MAX_FILE:
        raise ValueError("Workspace file exceeds the read limit.")
    return {"path": path.as_posix(), "content": target.read_text(encoding="utf-8", errors="replace")}


def _tool_workspace_write(role: str, arguments: dict) -> dict:
    target = workspace_path(role, arguments.get("path", ""), write=True)
    content = arguments.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("File content must be non-empty text.")
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_FILE:
        raise ValueError("Agent workspace writes are limited to 96 KiB per file.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not _within(target, WORKSPACE_ROOT / role):
        raise ValueError("Refusing to write through a workspace symlink.")
    target.write_text(content, encoding="utf-8", newline="\n")
    return {"written": True, "path": target.relative_to(WORKSPACE_ROOT).as_posix(), "bytes": len(encoded)}


def _sandbox_command(role: str, relative: str) -> list[str]:
    target = workspace_path(role, relative, write=False)
    if target.suffix.lower() != ".py" or not target.is_file():
        raise ValueError("Sandbox tests must target an existing Python file in your own workspace.")
    if target.stat().st_size > MAX_FILE:
        raise ValueError("Sandbox test file exceeds the workspace file limit.")
    role_root = (WORKSPACE_ROOT / role).resolve()
    if not _within(role_root, WORKSPACE_ROOT):
        raise ValueError("Agent workspace root must not be a symlink outside storage.")
    mount = "type=bind,source=" + str(role_root) + ",target=/workspace,readonly"
    in_container = "/workspace/" + _safe_relative(relative).as_posix()
    return [
        "docker", "run", "--rm",
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "32",
        "--cpus", "1",
        "--memory", "256m",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
        "--mount", mount,
        "--workdir", "/workspace",
        "python:3.12-alpine", "python", "-I", "-B", in_container
    ]


def _tool_workspace_test(role: str, arguments: dict) -> dict:
    command = _sandbox_command(role, arguments.get("path", ""))
    try:
        result = subprocess.run(command, cwd=str(ROOT), capture_output=True,
                                text=True, timeout=180)
        return {
            "passed": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout[-8000:],
            "stderr": result.stderr[-8000:],
            "sandbox": "Docker network=none, read-only root/workspace, 1 CPU, 256 MiB RAM, 32 processes"
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "timeout": True, "error": "Sandboxed Python test exceeded 180 seconds."}


def _tool_project_read(arguments: dict) -> dict:
    target = project_path(arguments.get("path", ""))
    if not target.is_file():
        raise FileNotFoundError("Repository file does not exist.")
    if target.stat().st_size > MAX_FILE:
        raise ValueError("Repository file exceeds the read limit.")
    return {"path": target.relative_to(REPO_ROOT).as_posix(),
            "content": target.read_text(encoding="utf-8", errors="replace")}


def _tool_benchmark(arguments: dict) -> dict:
    size = arguments.get("size", 32)
    if isinstance(size, bool) or not isinstance(size, int) or size not in (16, 32, 48, 64):
        raise ValueError("Benchmark size must be 16, 32, 48 or 64.")
    a = [[((r * 7 + c * 3) % 16) - 8 for c in range(size)] for r in range(size)]
    b = [[((r * 5 - c * 2) % 16) - 8 for c in range(size)] for r in range(size)]
    started = time.perf_counter()
    checksum = 0
    for row in range(size):
        for col in range(size):
            checksum += sum(a[row][k] * b[k][col] for k in range(size))
    elapsed = time.perf_counter() - started
    return {"size": size, "multiply_accumulates": size ** 3,
            "checksum": checksum, "elapsed_seconds": round(elapsed, 6),
            "scope": "Python reference workload; not a MatrixFlow accelerator claim"}


def dispatch_tool(role: str, name: str, arguments: dict) -> dict:
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    if name == "workspace_list":
        return _tool_workspace_list(arguments)
    if name == "workspace_read":
        return _tool_workspace_read(arguments)
    if name == "workspace_write":
        return _tool_workspace_write(role, arguments)
    if name == "workspace_test_python":
        return _tool_workspace_test(role, arguments)
    if name == "project_read":
        return _tool_project_read(arguments)
    if name == "system_inspect":
        return {"host": host_status(), "containers": compose_services()}
    if name == "matrixflow_benchmark":
        return _tool_benchmark(arguments)
    raise ValueError("Tool is not in the MatrixFlow workstation allowlist.")


def _model_chat(model: str, messages: list[dict], *, tools: bool = True) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 1000}
    }
    if tools:
        payload["tools"] = TOOL_SCHEMAS
    result = ollama_request("/api/chat", payload, timeout=300)
    if not isinstance(result.get("message"), dict):
        raise RuntimeError("Ollama chat response did not contain a message.")
    return result["message"]


def run_expert(role: str, model: str, prompt: str) -> dict:
    if role not in ALLOWED_ROLES:
        raise ValueError("Unknown agent role.")
    if not isinstance(model, str) or not model or len(model) > 120:
        raise ValueError("Choose an installed model from the local Ollama inventory.")
    status = model_status()
    installed = {item["name"] for item in status["models"] if item["installed"]}
    if model not in installed:
        raise RuntimeError("Model is not installed. Pull it from the Models panel first.")
    system = ROLE_PROMPTS[role] + (
        "\nYou have bounded function tools. Use project_read for repository inspection. "
        "Use workspace_write to save proposed artifacts in your own workspace only. "
        "Never request host shell access, change GitHub, read secrets or claim "
        "that a test passed without evidence. Python tests may run only through "
        "workspace_test_python, which is an offline, read-only constrained container. "
        "Be explicit about assumptions."
    )
    conversation = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
    tool_count = 0
    for round_index in range(4):
        message = _model_chat(model, conversation, tools=True)
        calls = message.get("tool_calls") or []
        conversation.append(message)
        if not calls:
            return {"role": role, "model": model, "content": str(message.get("content", ""))[:24000],
                    "tool_calls": tool_count, "workspace": role}
        for call in calls[:2]:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            name = function.get("name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                if len(arguments.encode("utf-8")) > 12000:
                    result = {"error": "Tool arguments exceed limit."}
                    arguments = {}
                else:
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                        result = {"error": "Tool arguments were not valid JSON."}
            else:
                result = None
            if result is None:
                try:
                    result = dispatch_tool(role, name, arguments)
                except Exception as exc:
                    result = {"error": (type(exc).__name__ + ": " + str(exc))[:500]}
            tool_count += 1
            conversation.append({
                "role": "tool",
                "name": str(name or "unknown"),
                "content": json.dumps(result, ensure_ascii=False)[:32000]
            })
        if len(calls) > 2:
            conversation.append({"role": "system", "content": "Tool-call budget reached. Continue with the available results."})
    final = _model_chat(model, conversation, tools=False)
    return {"role": role, "model": model, "content": str(final.get("content", ""))[:24000],
            "tool_calls": tool_count, "workspace": role}


def _control_command(action: str) -> list[str]:
    base = ["docker", "compose", "-f", str(COMPOSE_FILE)]
    services = ["webtop", "code-server"]
    if BUNDLED_OLLAMA:
        base += ["--profile", "bundled-llm"]
        services.append("ollama")
    if action == "start":
        return base + ["up", "-d"] + services
    if action == "restart":
        # "up --force-recreate" also brings stopped services back online.
        return base + ["up", "-d", "--force-recreate"] + services
    if action == "shutdown":
        return base + ["stop"] + services
    raise ValueError("Action must be start, restart or shutdown.")


class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowUnifiedWorkstation/1.0"

    def log_message(self, fmt, *args):
        # Avoid writing chat contents or workspace paths into access logs.
        print("workstation request from " + str(self.client_address[0]) + " " + fmt % args, flush=True)

    def _send(self, status: int, body: bytes | str, content_type: str = "application/json; charset=utf-8"):
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, status: int, payload: dict):
        self._send(status, json.dumps(payload, ensure_ascii=False))

    def _valid_host(self) -> bool:
        host = self.headers.get("Host", "").lower().split(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _valid_mutation_origin(self) -> bool:
        if not _loopback(self.client_address[0]) or not self._valid_host():
            return False
        origin = self.headers.get("Origin", "")
        parsed = urllib.parse.urlsplit(origin)
        return parsed.scheme == "http" and parsed.netloc.lower() in (
            "127.0.0.1:8765", "localhost:8765"
        )

    def _read_json(self) -> dict:
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Content-Type must be application/json.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length.") from exc
        if length < 1 or length > MAX_BODY:
            raise ValueError("Request body must be between 1 and 65536 bytes.")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("A JSON object is required.")
        return payload

    def do_GET(self):
        if not self._valid_host() or not _loopback(self.client_address[0]):
            self._json(403, {"error": "Loopback access only."})
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/":
            try:
                self._send(200, INDEX_FILE.read_bytes(), "text/html; charset=utf-8")
            except OSError as exc:
                self._json(500, {"error": str(exc)[:300]})
        elif parsed.path == "/healthz":
            self._json(200, {"ok": True, "service": "matrixflow-unified-workstation"})
        elif parsed.path == "/api/status":
            self._json(200, {"host": host_status(), "containers": compose_services(),
                             "models": model_status(), "workspaces": workspace_listing()})
        elif parsed.path == "/api/models":
            self._json(200, model_status())
        elif parsed.path == "/api/swarm/status":
            self._json(200, SWARM.snapshot())
        elif parsed.path == "/api/workspaces":
            self._json(200, {"files": workspace_listing()})
        elif parsed.path == "/api/workspace/file":
            args = urllib.parse.parse_qs(parsed.query)
            path = args.get("path", [""])[0]
            try:
                rel = _safe_relative(path)
                if len(rel.parts) < 2 or rel.parts[0] not in ALLOWED_ROLES:
                    raise ValueError("Path must begin with an agent workspace name.")
                target = workspace_path(rel.parts[0], Path(*rel.parts[1:]).as_posix())
                if not target.is_file() or target.stat().st_size > MAX_FILE:
                    raise ValueError("File is missing or exceeds the preview limit.")
                self._json(200, {"path": rel.as_posix(),
                                 "content": target.read_text(encoding="utf-8", errors="replace")})
            except Exception as exc:
                self._json(400, {"error": str(exc)[:300]})
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self):
        if not self._valid_mutation_origin():
            self._json(403, {"error": "Control API accepts same-origin loopback requests only."})
            return
        try:
            data = self._read_json()
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/control":
                action = data.get("action")
                command = _control_command(action)
                result = subprocess.run(command, cwd=str(ROOT), capture_output=True,
                                        text=True, timeout=150)
                self._json(200 if result.returncode == 0 else 502, {
                    "ok": result.returncode == 0, "action": action,
                    "output": (result.stdout + "\n" + result.stderr)[-3000:]
                })
            elif path == "/api/models/pull":
                model = data.get("model")
                if model not in MODEL_CATALOG:
                    raise ValueError("Model is not in the approved download catalogue.")
                result = ollama_request("/api/pull", {"name": model, "stream": False}, timeout=1800)
                self._json(200, {"ok": True, "model": model, "result": result})
            elif path == "/api/agents/run":
                role, model, prompt = data.get("role"), data.get("model"), data.get("prompt")
                if role not in ALLOWED_ROLES or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
                    raise ValueError("Choose a valid role and enter a prompt of at most 8000 characters.")
                if not AGENT_LOCK.acquire(blocking=False):
                    self._json(429, {"error": "Agent queue is busy. Wait for the current task."})
                    return
                try:
                    self._json(200, {"ok": True, "result": run_expert(role, model, prompt.strip())})
                finally:
                    AGENT_LOCK.release()
            elif path == "/api/swarm/run":
                role_prompt = data.get("prompt")
                model = data.get("model")
                if not isinstance(role_prompt, str) or not role_prompt.strip() or len(role_prompt) > 8000:
                    raise ValueError("Enter a swarm task of at most 8000 characters.")
                if not AGENT_LOCK.acquire(blocking=False):
                    self._json(429, {"error": "The agent queue is busy. Wait for the current task."})
                    return
                try:
                    self._json(200, SWARM.run(model, role_prompt.strip(), model_status, run_expert))
                finally:
                    AGENT_LOCK.release()
            elif path == "/api/agents/council":
                model, prompt = data.get("model"), data.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
                    raise ValueError("Enter a task of at most 8000 characters.")
                if not AGENT_LOCK.acquire(blocking=False):
                    self._json(429, {"error": "Agent queue is busy. Wait for the current task."})
                    return
                try:
                    installed = {item["name"] for item in model_status()["models"] if item["installed"]}
                    results = []
                    for role in ("planner", "architect", "coder", "reviewer"):
                        preferred = COUNCIL_MODEL_PREFERENCES.get(role, model)
                        selected = preferred if preferred in installed else model
                        results.append(run_expert(role, selected, prompt.strip()))
                    self._json(200, {"ok": True, "results": results})
                finally:
                    AGENT_LOCK.release()
            else:
                self._json(404, {"error": "Not found."})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)[:500]})
        except urllib.error.HTTPError as exc:
            detail = exc.read(1200).decode("utf-8", "replace")
            self._json(502, {"error": "Model service returned HTTP " + str(exc.code),
                             "detail": detail[:500]})
        except Exception as exc:
            self._json(502, {"error": type(exc).__name__ + ": " + str(exc)[:500]})

    def do_HEAD(self):
        if urllib.parse.urlsplit(self.path).path == "/healthz" and _loopback(self.client_address[0]):
            self._send(200, b"")
        else:
            self._send(404, b"")


def main() -> None:
    for role in ALLOWED_ROLES:
        (WORKSPACE_ROOT / role).mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    server.daemon_threads = True
    print("MatrixFlow Unified Workstation: http://127.0.0.1:8765", flush=True)
    print("Desktop: http://127.0.0.1:3001 | Code workspace: http://127.0.0.1:8443", flush=True)
    print("Control API is loopback-only. Do not publish port 8765 through a public tunnel.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
