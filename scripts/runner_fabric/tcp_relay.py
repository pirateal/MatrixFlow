#!/usr/bin/env python3
"""Small in-memory message relay for the MatrixFlow runner-fabric experiment."""
import argparse, json, queue, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

inboxes = {str(i): queue.Queue() for i in range(1, 5)}
lock = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True})
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) != 2 or parts[0] != "recv" or parts[1] not in inboxes:
            return self.reply(404, {"error":"use /recv/<node>"})
        try:
            msg = inboxes[parts[1]].get(timeout=15)
            return self.reply(200, msg)
        except queue.Empty:
            return self.reply(204, {})
    def do_POST(self):
        if self.path != "/send":
            return self.reply(404, {"error":"use /send"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n))
            src, dst = str(data["from"]), str(data["to"])
            if src not in inboxes or dst not in inboxes or src == dst:
                return self.reply(400, {"error":"invalid node pair"})
            msg = {"from":src, "to":dst, "payload":data.get("payload"), "sent_at":time.time()}
            inboxes[dst].put(msg)
            return self.reply(202, {"accepted":True})
        except Exception as exc:
            return self.reply(400, {"error":str(exc)})
    def log_message(self, *_):
        pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"MatrixFlow relay listening on 0.0.0.0:{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
