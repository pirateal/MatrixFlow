#!/usr/bin/env python3
"""Authenticated local HTTP shard store for MatrixFlow worker nodes."""
from __future__ import annotations
import argparse, hashlib, hmac, http.server, json, os, pathlib, re, shutil, tempfile
from urllib.parse import unquote, urlsplit

KEY_RE = re.compile(r"^[A-Za-z0-9._/-]{1,240}$")
MAX_SHARD_BYTES = 64 * 1024 * 1024


def make_handler(root: pathlib.Path, token: str):
    root.mkdir(parents=True, exist_ok=True)
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "MatrixFlowShardStore/0.3"
        protocol_version = "HTTP/1.1"
        def _auth(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)
        def _path(self):
            path = unquote(urlsplit(self.path).path)
            prefix = "/v1/shards/"
            if not path.startswith(prefix):
                return None
            key = path[len(prefix):]
            if not KEY_RE.fullmatch(key) or any(p in ("", ".", "..") for p in key.split("/")):
                return None
            target = (root / key).resolve()
            return target if root.resolve() in target.parents else None
        def do_GET(self):
            if urlsplit(self.path).path == "/health":
                usage = shutil.disk_usage(root)
                body = json.dumps({"status": "ok", "root_total_bytes": usage.total,
                                   "root_free_bytes": usage.free}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if not self._auth():
                self.send_error(401)
                return
            request_path = urlsplit(self.path).path
            if request_path.startswith("/v1/stream/"):
                try:
                    length = int(request_path.rsplit("/", 1)[1])
                except ValueError:
                    self.send_error(400, "invalid stream size")
                    return
                if length <= 0 or length > MAX_SHARD_BYTES:
                    self.send_error(413)
                    return
                block = bytes((i * 29 + 7) & 255 for i in range(65536))
                digest = hashlib.sha256()
                remaining = length
                while remaining:
                    chunk = block[:min(len(block), remaining)]
                    digest.update(chunk)
                    remaining -= len(chunk)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(length))
                self.send_header("X-Content-SHA256", digest.hexdigest())
                self.end_headers()
                remaining = length
                while remaining:
                    chunk = block[:min(len(block), remaining)]
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
                return
            target = self._path()
            if target is None or not target.is_file():
                self.send_error(404)
                return
            payload = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-SHA256", hashlib.sha256(payload).hexdigest())
            self.end_headers()
            self.wfile.write(payload)
        def do_PUT(self):
            if not self._auth():
                self.send_error(401)
                return
            request_path = urlsplit(self.path).path
            if request_path == "/v1/ingest":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400, "invalid Content-Length")
                    return
                if length <= 0 or length > MAX_SHARD_BYTES:
                    self.send_error(413)
                    return
                digest = hashlib.sha256()
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        self.send_error(400, "short body")
                        return
                    digest.update(chunk)
                    remaining -= len(chunk)
                actual = digest.hexdigest()
                if not hmac.compare_digest(actual, self.headers.get("X-Content-SHA256", "")):
                    self.send_error(422, "checksum mismatch")
                    return
                body = json.dumps({"status": "received", "bytes": length, "sha256": actual}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            target = self._path()
            if target is None:
                self.send_error(400)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400, "invalid Content-Length")
                return
            if length <= 0 or length > MAX_SHARD_BYTES:
                self.send_error(413)
                return
            payload = self.rfile.read(length)
            if len(payload) != length:
                self.send_error(400, "short body")
                return
            digest = hashlib.sha256(payload).hexdigest()
            if not hmac.compare_digest(digest, self.headers.get("X-Content-SHA256", "")):
                self.send_error(422, "checksum mismatch")
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".incoming-", dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_name, target)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            body = json.dumps({"status": "stored", "bytes": length, "sha256": digest}).encode()
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, fmt, *args):
            return
    return Handler


def make_server(root: pathlib.Path, token: str, host: str = "127.0.0.1", port: int = 0):
    return http.server.ThreadingHTTPServer((host, port), make_handler(root, token))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=52052)
    args = parser.parse_args()
    token = pathlib.Path(args.token_file).read_text().strip()
    if len(token) < 32:
        raise SystemExit("token must contain at least 32 characters")
    server = make_server(pathlib.Path(args.root), token, args.host, args.port)
    print(json.dumps({"status": "ready", "host": args.host,
                      "port": server.server_address[1], "root": args.root}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
