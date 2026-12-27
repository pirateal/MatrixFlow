#!/usr/bin/env python3
"""MHRF v2 bounded binary relay with condition-based long polling."""
from __future__ import annotations
import argparse, hashlib, json, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,100}$")
CHUNK_MAX = 4 * 1024 * 1024
TOTAL_MAX = 16 * 1024 * 1024
TTL = 180

class Store:
    def __init__(self, secret, max_payload=CHUNK_MAX, max_total=TOTAL_MAX, ttl=TTL):
        self.secret, self.max_payload, self.max_total, self.ttl = secret, max_payload, max_total, ttl
        self.cv = threading.Condition()
        self.items, self.used = {}, 0

    def clean(self):
        now = time.monotonic()
        for k, v in list(self.items.items()):
            if v["expires"] <= now:
                self.used -= len(v["data"]); del self.items[k]

    def publish(self, tid, leg, sender, receiver, nonce, data):
        if not ID_RE.fullmatch(tid) or not ID_RE.fullmatch(nonce) or leg not in ("forward", "reply") or not sender or not receiver or sender == receiver:
            return 400, {"error":"invalid_metadata"}
        if len(data) > self.max_payload: return 413, {"error":"chunk_too_large"}
        with self.cv:
            self.clean(); key=(tid,leg)
            if key in self.items: return 409, {"error":"duplicate"}
            if self.used + len(data) > self.max_total: return 429, {"error":"capacity"}
            digest=hashlib.sha256(data).hexdigest()
            self.items[key]={"sender":sender,"receiver":receiver,"nonce":nonce,"data":data,"digest":digest,"expires":time.monotonic()+self.ttl,"received":False}
            self.used += len(data); self.cv.notify_all()
            return 201, {"bytes":len(data),"sha256":digest}

    def receive(self, tid, leg, receiver, nonce, wait_ms):
        key=(tid,leg); deadline=time.monotonic()+min(max(wait_ms,0),20000)/1000
        with self.cv:
            while True:
                self.clean(); item=self.items.get(key)
                if item:
                    if item["receiver"] != receiver or item["nonce"] != nonce: return 403,None,{}
                    if item["received"]: return 410,None,{}
                    item["received"]=True
                    headers={"Content-Type":"application/octet-stream","Content-Length":str(len(item["data"])),"X-MHRF-SHA256":item["digest"],"X-MHRF-Sender":item["sender"],"Cache-Control":"no-store"}
                    return 200,item["data"],headers
                remain=deadline-time.monotonic()
                if remain <= 0: return 204,None,{}
                self.cv.wait(remain)

    def ack(self, tid, leg, receiver, nonce):
        with self.cv:
            self.clean(); key=(tid,leg); item=self.items.get(key)
            if not item: return 404,{"error":"not_found"}
            if item["receiver"] != receiver or item["nonce"] != nonce or not item["received"]: return 403,{"error":"not_authorized"}
            self.used -= len(item["data"]); del self.items[key]
            return 200,{"acknowledged":True}

def handler(store):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def auth(self): return self.headers.get("Authorization") == "Bearer "+store.secret
        def json_out(self,code,obj):
            b=json.dumps(obj,separators=(",",":")).encode()
            self.send_response(code); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            p=urlsplit(self.path)
            if p.path=="/health": return self.json_out(200,{"status":"ready","protocol":"mhrf-relay-v2"})
            if p.path!="/v2/receive": return self.json_out(404,{"error":"not_found"})
            if not self.auth(): return self.json_out(403,{"error":"forbidden"})
            q=parse_qs(p.query)
            code,data,headers=store.receive(q.get("id",[""])[0],q.get("leg",[""])[0],q.get("receiver",[""])[0],q.get("nonce",[""])[0],int(q.get("wait_ms",["15000"])[0]))
            if code==204:
                self.send_response(204); self.send_header("Content-Length","0"); self.end_headers(); return
            if code!=200: return self.json_out(code,{"error":"receive_failed"})
            self.send_response(200)
            for k,v in headers.items(): self.send_header(k,v)
            self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if not self.auth(): return self.json_out(403,{"error":"forbidden"})
            p=urlsplit(self.path); length=int(self.headers.get("Content-Length","0"))
            limit=store.max_payload if p.path=="/v2/publish" else 4096
            if length<0 or length>limit: return self.json_out(413,{"error":"request_too_large"})
            raw=self.rfile.read(length)
            try:
                if p.path=="/v2/publish":
                    m=json.loads(self.headers.get("X-MHRF-Meta","{}"))
                    code,obj=store.publish(m.get("id",""),m.get("leg",""),m.get("sender",""),m.get("receiver",""),m.get("nonce",""),raw)
                elif p.path=="/v2/ack":
                    m=json.loads(raw or b"{}"); code,obj=store.ack(m.get("id",""),m.get("leg",""),m.get("receiver",""),m.get("nonce",""))
                else: code,obj=404,{"error":"not_found"}
                return self.json_out(code,obj)
            except Exception: return self.json_out(400,{"error":"bad_request"})
        def log_message(self,*args): pass
    return H

def main():
    p=argparse.ArgumentParser(); p.add_argument("--secret",required=True); p.add_argument("--port",type=int,default=8767); a=p.parse_args()
    s=ThreadingHTTPServer(("0.0.0.0",a.port),handler(Store(a.secret))); s.daemon_threads=True
    print("MHRF_RELAY_V2_READY",flush=True); s.serve_forever()
if __name__=="__main__": main()
