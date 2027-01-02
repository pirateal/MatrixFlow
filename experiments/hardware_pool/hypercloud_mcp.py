#!/usr/bin/env python3
"""Minimal authenticated MCP Streamable HTTP adapter for MatrixFlow HyperCloud.

This adapter exposes only the bounded task capabilities implemented by
hypercloud_api.Gateway. It does not provide shell, Python, filesystem, or
generic network access. Keep it on loopback behind a trusted HTTPS ingress.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from hypercloud_api import Gateway

PROTOCOL_VERSION = "2025-03-26"
MAX_BODY = 64 * 1024
TOOLS = [
    {
        "name": "matrixflow_list_workers",
        "description": "List online MatrixFlow CPU workers and their architecture, cache, memory, and capabilities.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "matrixflow_submit_task",
        "description": "Submit a bounded MatrixFlow CPU task. Allowed capabilities: system.inspect, fp4.vector_add, mandelbrot.tile. No shell or arbitrary code execution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "capability": {"type": "string", "enum": ["system.inspect", "fp4.vector_add", "mandelbrot.tile"]},
                "payload": {"type": "object"},
                "requirements": {
                    "type": "object",
                    "properties": {
                        "architecture": {"type": "string", "enum": ["x86_64", "aarch64"]},
                        "min_l3_cache_bytes": {"type": "integer", "minimum": 0, "maximum": 1073741824},
                    },
                    "additionalProperties": False,
                },
                "max_attempts": {"type": "integer", "minimum": 1, "maximum": 3},
            },
            "required": ["capability", "payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "matrixflow_get_task",
        "description": "Get the status and result of a MatrixFlow task by task ID.",
        "inputSchema": {
            "type": "object",
            "properties": {"task_id": {"type": "string", "minLength": 1, "maxLength": 128}},
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
]


def rpc_error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def make_handler(gateway: Gateway, token: str, allowed_origins: set[str]):
    token_bytes = token.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowHyperCloudMCP/1"
        sys_version = ""

        def log_message(self, fmt, *args):
            # Do not log headers, tokens, or tool arguments.
            super().log_message(fmt, *args)

        def send_json(self, status, value=None):
            raw = b"" if value is None else json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def authorized(self):
            header = self.headers.get("Authorization", "")
            prefix = "Bearer "
            supplied = header[len(prefix):].encode() if header.startswith(prefix) else b""
            if not supplied or not hmac.compare_digest(supplied, token_bytes):
                self.send_header if False else None
                self.send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if urlparse(self.path).path == "/health":
                self.send_json(200, {"status": "ok", "service": "matrixflow-hypercloud-mcp"})
            else:
                self.send_json(405, {"error": "method_not_allowed"})

        def do_POST(self):
            if urlparse(self.path).path != "/mcp":
                self.send_json(404, {"error": "not_found"})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in allowed_origins:
                self.send_json(403, {"error": "origin_not_allowed"})
                return
            if not self.authorized():
                return
            if "application/json" not in self.headers.get("Accept", "application/json"):
                self.send_json(406, {"error": "accept_must_include_application_json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= MAX_BODY:
                    raise ValueError("request body must be 1..65536 bytes")
                message = json.loads(self.rfile.read(length))
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    raise ValueError("expected one JSON-RPC 2.0 object")
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": "invalid_jsonrpc", "message": str(exc)})
                return

            method = message.get("method")
            request_id = message.get("id")
            if method == "notifications/initialized" or (isinstance(method, str) and method.startswith("notifications/")):
                self.send_json(202)
                return
            if request_id is None:
                self.send_json(400, {"error": "request_id_required"})
                return

            params = message.get("params") or {}
            if not isinstance(params, dict):
                self.send_json(200, rpc_error(request_id, -32602, "params must be an object"))
                return

            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "matrixflow-hypercloud", "version": "1.0.0"},
                    "instructions": "Use only the listed bounded CPU tools. Never assume shell or arbitrary code execution is available.",
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, dict):
                    self.send_json(200, rpc_error(request_id, -32602, "arguments must be an object"))
                    return
                try:
                    if name == "matrixflow_list_workers":
                        output = gateway.resources()
                    elif name == "matrixflow_submit_task":
                        output = gateway.submit(arguments)
                    elif name == "matrixflow_get_task":
                        task_id = arguments.get("task_id")
                        if not isinstance(task_id, str) or not 1 <= len(task_id) <= 128:
                            raise ValueError("task_id must contain 1..128 characters")
                        output = gateway.task(task_id)
                    else:
                        self.send_json(200, rpc_error(request_id, -32602, "unknown tool"))
                        return
                    result = {"content": [{"type": "text", "text": json.dumps(output, sort_keys=True)}],
                              "structuredContent": output, "isError": False}
                except (ValueError, RuntimeError, KeyError) as exc:
                    result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            else:
                self.send_json(200, rpc_error(request_id, -32601, "method not found"))
                return

            self.send_json(200, {"jsonrpc": "2.0", "id": request_id, "result": result})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("MATRIXFLOW_HYPERCLOUD_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MATRIXFLOW_HYPERCLOUD_MCP_PORT", "8766")))
    parser.add_argument("--db", default=os.getenv("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"))
    args = parser.parse_args()
    token = os.getenv("MATRIXFLOW_HYPERCLOUD_MCP_TOKEN", "")
    api_token = os.getenv("MATRIXFLOW_HYPERCLOUD_API_TOKEN", "")
    if len(token) < 32 or len(api_token) < 32:
        parser.error("MCP and API bearer tokens must each be at least 32 characters")
    origins = {x.strip() for x in os.getenv("MATRIXFLOW_HYPERCLOUD_ALLOWED_ORIGINS", "").split(",") if x.strip()}
    gateway = Gateway(args.db, api_token)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gateway, token, origins))
    server.daemon_threads = True
    print(json.dumps({"service": "matrixflow-hypercloud-mcp", "bind": args.host,
                      "port": args.port, "endpoint": "/mcp",
                      "transport": "Streamable HTTP", "authentication": "bearer-token",
                      "tools": [tool["name"] for tool in TOOLS]}, sort_keys=True), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
