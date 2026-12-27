#!/usr/bin/env python3
"""Small authenticated, bounded, in-memory MHRF payload relay."""
from __future__ import annotations
import argparse, hashlib, json, re, secrets, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MAX_PAYLOAD = 1024 * 1024
MAX_TOTAL = 8 * 1024 * 1024
TTL = 180
ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,80}$")


class RelayStore:
    def __init__(self, secret: str, max_payload: int = MAX_PAYLOAD,
                 max_total: int = MAX_TOTAL, ttl: int = TTL):
        self.secret, self.max_payload, self.max_total, self.ttl = secret, max_payload, max_total, ttl
        self.lock = threading.Lock()
        self.items = {}
        self.bytes_used = 0

    def _clean(self):
        now = time.monotonic()
        for key, item in list(self.items.items()):
            if item["expires"] <= now:
                self.bytes_used -= len(item["payload"])
                del self.items[key]

    def publish(self, transfer_id, sender, receiver, nonce, leg, payload):
        if not ID_RE.fullmatch(transfer_id) or not ID_RE.fullmatch(nonce):
            return 400, {"error": "invalid_id"}
        if leg not in ("forward", "reply") or not sender or not receiver or sender == receiver:
            return 400, {"error": "invalid_transfer_metadata"}
        if not isinstance(payload, bytes) or len(payload) > self.max_payload:
            return 413, {"error": "payload_too_large"}
        key = (transfer_id, leg)
        with self.lock:
            self._clean()
            if key in self.items:
                return 409, {"error": "duplicate_transfer"}
            if self.bytes_used + len(payload) > self.max_total:
                return 429, {"error": "relay_capacity_exceeded"}
            self.items[key] = {"sender": sender, "receiver": receiver, "nonce": nonce,
                               "payload": payload, "digest": hashlib.sha256(payload).hexdigest(),
                               "expires": time.monotonic() + self.ttl, "received": False}
            self.bytes_used += len(payload)
            return 201, {"accepted": True, "bytes": len(payload),
                         "sha256": self.items[key]["digest"]}

    def receive(self, transfer_id, receiver, nonce, leg):
        key = (transfer_id, leg)
        with self.lock:
            self._clean()
            item = self.items.get(key)
            if not item:
                return 404, {"ready": False}
            if item["receiver"] != receiver or item["nonce"] != nonce:
                return 403, {"error": "receiver_or_nonce_mismatch"}
            if item["received"]:
                return 410, {"error": "already_received"}
            item["received"] = True
            payload = item["payload"]
            return 200, {"payload": payload, "sha256": item["digest"],
                         "bytes": len(payload), "sender": item["sender"]}

    def ack(self, transfer_id, receiver, nonce, leg):
        """Acknowledge delivery as the intended receiver, not the publisher."""
        key = (transfer_id, leg)
        with self.lock:
            self._clean()
            item = self.items.get(key)
            if not item:
                return 404, {"error": "transfer_not_found"}
            if item["receiver"] != receiver or item["nonce"] != nonce or not item["received"]:
                return 403, {"error": "ack_not_authorized_or_not_received"}
            self.bytes_used -= len(item["payload"])
            del self.items[key]
            return 200, {"acknowledged": True}


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, code, obj):
            body = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def auth(self):
            return self.headers.get("Authorization") == "Bearer " + store.secret

        def do_POST(self):
            if not self.auth():
                print("MHRF_RELAY_EVENT "+json.dumps({"method":"POST","path":self.path.split("?")[0],"status":403,"error":"forbidden","auth":"failed"}), flush=True)
                self.send_json(403, {"error":"forbidden"}); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > store.max_payload + 4096:
                    self.send_json(413, {"error":"request_too_large"}); return
                raw = self.rfile.read(length)
                path = self.path.split("?")[0]
                if path == "/publish":
                    meta = json.loads(self.headers.get("X-MHRF-Meta", "{}"))
                    code, result = store.publish(meta.get("transfer_id",""), meta.get("sender",""),
                        meta.get("receiver",""), meta.get("nonce",""), meta.get("leg",""), raw)
                elif path == "/ack":
                    meta = json.loads(raw or b"{}")
                    code, result = store.ack(meta.get("transfer_id",""), meta.get("receiver",""),
                                             meta.get("nonce",""), meta.get("leg",""))
                else:
                    code, result = 404, {"error":"not_found"}
                if path in ("/ack", "/publish"):
                    print("MHRF_RELAY_EVENT "+json.dumps({"method":"POST","path":path,"status":code,"error":result.get("error"),"auth":"ok"}), flush=True)
                self.send_json(code, result)
            except Exception:
                self.send_json(400, {"error":"bad_request"})

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ready"})
                return
            if not self.auth():
                self.send_json(403, {"error":"forbidden"}); return
            from urllib.parse import parse_qs, urlsplit
            p=urlsplit(self.path); q=parse_qs(p.query)
            if p.path != "/receive":
                self.send_json(404, {"error":"not_found"}); return
            try:
                code, result = store.receive(q.get("transfer_id",[""])[0],
                    q.get("receiver",[""])[0], q.get("nonce",[""])[0], q.get("leg",[""])[0])
                if code == 200:
                    payload=result.pop("payload")
                    result["payload_hex"]=payload.hex()
                self.send_json(code,result)
            except Exception:
                self.send_json(400, {"error":"bad_request"})

        def log_message(self, fmt, *args):
            pass
    return Handler


def post(url, secret, path, body, headers=None):
    h={"Authorization":"Bearer "+secret}
    h.update(headers or {})
    req=Request(url+path, data=body, headers=h, method="POST")
    try:
        with urlopen(req, timeout=15) as r: return r.status, r.read()
    except HTTPError as e: return e.code, e.read()


def get(url, secret, path):
    req=Request(url+path, headers={"Authorization":"Bearer "+secret})
    try:
        with urlopen(req, timeout=15) as r: return r.status, r.read()
    except HTTPError as e: return e.code, e.read()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--secret", required=True); p.add_argument("--port",type=int,default=8767)
    a=p.parse_args()
    server=ThreadingHTTPServer(("0.0.0.0",a.port),make_handler(RelayStore(a.secret)))
    server.daemon_threads=True
    print("MHRF_RELAY_READY",flush=True)
    server.serve_forever()


if __name__ == "__main__": main()
