#!/usr/bin/env python3
"""Open, temporary MatrixFlow workstation for safe public testing.

No login or credential is required. Because the URL is public, the command
endpoint intentionally accepts only a small read-only diagnostic allowlist.
"""
import json
import os
import platform
import shlex
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

ROOT = Path(os.environ.get("WORKSTATION_ROOT", "/home/runner/workspace")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
STARTED = time.time()
MAX_SECONDS = min(max(int(os.environ.get("SESSION_MINUTES", "60")), 1), 60) * 60
HISTORY = []
LOCK = threading.Lock()
REQUESTS = defaultdict(deque)
SAFE_COMMANDS = {
    ("pwd",), ("whoami",), ("id",), ("hostname",), ("date",), ("uptime",),
    ("nproc",), ("free", "-h"), ("df", "-h"), ("lscpu",),
    ("uname", "-a"), ("python3", "--version"), ("python", "--version"),
    ("ls",), ("ls", "-la"), ("ls", "-l"), ("ls", "-a"),
}


def remaining():
    return max(0, int(MAX_SECONDS - (time.time() - STARTED)))


def client_key(handler):
    # Cloudflare supplies this header on requests through the temporary tunnel.
    return handler.headers.get("CF-Connecting-IP", "shared-client")


def rate_allowed(handler):
    now = time.time()
    key = client_key(handler)
    with LOCK:
        q = REQUESTS[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= 150:
            return False
        q.append(now)
    return True


def safe_file(name):
    name = str(name or "").strip()
    if not name or len(name) > 180 or "\x00" in name:
        raise ValueError("Choose a file name up to 180 characters.")
    candidate = (ROOT / name).resolve()
    if candidate == ROOT or not candidate.is_relative_to(ROOT):
        raise ValueError("File must stay inside the temporary workspace.")
    # Refuse symlinks, including symlinked parent directories.
    current = ROOT
    for part in Path(name).parts:
        if part in ("..", "."):
            raise ValueError("Relative path traversal is not allowed.")
        current = current / part
        if current.is_symlink():
            raise ValueError("Symbolic links are not supported.")
    return candidate


def ollama_state():
    try:
        req = Request("http://127.0.0.1:11434/api/tags")
        with urlopen(req, timeout=2) as response:
            payload = json.loads(response.read())
        names = [m.get("name", "") for m in payload.get("models", [])]
        ready = any(n == MODEL or n.startswith(MODEL + ":") for n in names)
        return {"running": True, "model_ready": ready, "models": names[:12]}
    except Exception:
        return {"running": False, "model_ready": False, "models": []}


def system_status():
    disk = shutil.disk_usage(ROOT)
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            mem = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line}
        ram_total = mem.get("MemTotal", 0) * 1024
        ram_available = mem.get("MemAvailable", 0) * 1024
    except Exception:
        ram_total = ram_available = 0
    return {
        "model": MODEL,
        "ollama": ollama_state(),
        "remaining_seconds": remaining(),
        "uptime_seconds": int(time.time() - STARTED),
        "cpu_count": os.cpu_count() or 1,
        "platform": platform.platform(),
        "ram_total": ram_total,
        "ram_available": ram_available,
        "disk_total": disk.total,
        "disk_free": disk.free,
        "workspace": str(ROOT),
        "public_test_mode": True,
    }


def ollama_chat(messages, tools=None):
    payload = {"model": MODEL, "messages": messages, "stream": False}
    if tools:
        payload["tools"] = tools
    req = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=180) as response:
        return json.loads(response.read()).get("message", {})


class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowWorkstation/0.2"

    def log_message(self, fmt, *args):
        print("[http] " + fmt % args, flush=True)

    def send_json(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size > 160000:
            raise ValueError("Request too large (160 KB maximum).")
        return json.loads(self.rfile.read(size) or b"{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)
            return
        if not rate_allowed(self):
            self.send_json(429, {"error": "Too many requests. Wait a minute and try again."})
            return
        if parsed.path == "/api/status":
            self.send_json(200, system_status())
            return
        if parsed.path == "/api/history":
            with LOCK:
                self.send_json(200, {"history": HISTORY[-80:]})
            return
        if parsed.path == "/api/files":
            query = parse_qs(parsed.query)
            if query.get("name"):
                try:
                    path = safe_file(query["name"][0])
                    if not path.is_file():
                        self.send_json(404, {"error": "File not found"})
                        return
                    if path.stat().st_size > 131072:
                        self.send_json(413, {"error": "File is larger than the 128 KB editor limit."})
                        return
                    self.send_json(200, {"name": str(path.relative_to(ROOT)), "content": path.read_text(encoding="utf-8")})
                except (ValueError, UnicodeError) as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            items = []
            for path in sorted(ROOT.rglob("*")):
                if path.is_symlink():
                    continue
                if path.is_file() and len(items) < 150:
                    items.append({"name": str(path.relative_to(ROOT)), "size": path.stat().st_size})
            self.send_json(200, {"files": items})
            return
        self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not rate_allowed(self):
            self.send_json(429, {"error": "Too many requests. Wait a minute and try again."})
            return
        if remaining() <= 0:
            self.send_json(410, {"error": "Session expired"})
            return
        try:
            data = self.read_body()
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/chat":
            prompt = str(data.get("message", "")).strip()
            if not prompt or len(prompt) > 8000:
                self.send_json(400, {"error": "Message must contain 1–8000 characters"})
                return
            state = ollama_state()
            if not state["model_ready"]:
                self.send_json(503, {"error": "The local model is still starting or downloading. Check again shortly.", "ollama": state})
                return
            system = (
                "You are the MatrixFlow Linux workstation assistant. Be practical and concise. "
                "You may propose one command using shell.propose, but it will only be run if it "
                "matches the workstation's safe read-only diagnostic allowlist. Do not suggest "
                "file deletion, privileged actions, network scanning, package installation, or "
                "arbitrary scripts. File changes should be made through the workspace file panel. "
                "Never claim a command ran unless its result is supplied."
            )
            tool = [{"type": "function", "function": {
                "name": "shell_propose",
                "description": "Propose one safe read-only workstation diagnostic command.",
                "parameters": {"type": "object", "properties": {
                    "command": {"type": "string"},
                    "reason": {"type": "string"},
                }, "required": ["command", "reason"]},
            }}]
            with LOCK:
                HISTORY.append({"role": "user", "content": prompt})
                messages = [{"role": "system", "content": system}] + [
                    {"role": m["role"], "content": m["content"]}
                    for m in HISTORY[-20:] if m["role"] in ("user", "assistant")
                ]
            try:
                response = ollama_chat(messages, tool)
                answer = response.get("content", "") or ""
                proposal = None
                calls = response.get("tool_calls", []) or []
                if calls:
                    fn = calls[0].get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    proposal = {"command": str(args.get("command", ""))[:500], "reason": str(args.get("reason", ""))[:500]}
                    answer = (answer + "\n\n" if answer else "") + "I suggested a diagnostic command. Review it in the terminal panel; only the built-in safe command list can run."
                with LOCK:
                    HISTORY.append({"role": "assistant", "content": answer})
                self.send_json(200, {"reply": answer, "proposal": proposal})
            except Exception as exc:
                self.send_json(502, {"error": "Local model request failed: " + str(exc)[:300]})
            return
        if parsed.path == "/api/command":
            command = str(data.get("command", "")).strip()
            try:
                argv = shlex.split(command)
            except ValueError as exc:
                self.send_json(400, {"error": "Invalid command: " + str(exc)})
                return
            if tuple(argv) not in SAFE_COMMANDS:
                self.send_json(403, {"error": "Public test mode allows read-only diagnostics only. Use the file panel to change workspace files."})
                return
            try:
                result = subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=12, check=False)
                output = result.stdout[-12000:]
                with LOCK:
                    HISTORY.append({"role": "user", "content": "Diagnostic command ran: $ " + command + "\nExit code: " + str(result.returncode) + "\n" + output})
                self.send_json(200, {"exit_code": result.returncode, "output": output, "cwd": str(ROOT)})
            except subprocess.TimeoutExpired:
                self.send_json(200, {"exit_code": 124, "output": "Diagnostic timed out after 12 seconds."})
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
            return
        if parsed.path == "/api/files":
            try:
                name = str(data.get("name", ""))
                content = str(data.get("content", ""))
                if len(content.encode("utf-8")) > 131072:
                    raise ValueError("Files are limited to 128 KB.")
                path = safe_file(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                self.send_json(200, {"saved": True, "name": str(path.relative_to(ROOT)), "size": path.stat().st_size})
            except Exception as exc:
                self.send_json(400, {"error": str(exc)})
            return
        self.send_json(404, {"error": "Not found"})

    def do_DELETE(self):
        if not rate_allowed(self):
            self.send_json(429, {"error": "Too many requests. Wait a minute and try again."})
            return
        if remaining() <= 0:
            self.send_json(410, {"error": "Session expired"})
            return
        query = parse_qs(urlparse(self.path).query)
        try:
            path = safe_file(query.get("name", [""])[0])
            if not path.is_file():
                self.send_json(404, {"error": "File not found"})
                return
            path.unlink()
            self.send_json(200, {"deleted": True})
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    print("MatrixFlow open test workstation listening on 0.0.0.0:8765; model=" + MODEL, flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8765), Handler).serve_forever()
