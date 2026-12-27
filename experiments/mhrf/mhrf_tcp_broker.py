#!/usr/bin/env python3
"""Authenticated metadata-only rendezvous for MHRF direct TCP tests."""
import argparse, hmac, ipaddress, json, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

class State:
    def __init__(self, secret):
        self.secret=secret; self.lock=threading.Lock(); self.peer=None; self.result=None
    def register(self, data):
        wid=str(data.get("worker_id",""))
        try: ip=ipaddress.ip_address(str(data.get("private_ip","")))
        except ValueError: return False,"invalid_ip"
        port=int(data.get("port",0))
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}",wid) or ip.version!=4 or not ip.is_private or ip.is_loopback or ip.is_link_local or not 1024<=port<=65535:
            return False,"invalid_endpoint"
        row={"worker_id":wid,"architecture":str(data.get("architecture",""))[:32],"private_ip":str(ip),"port":port,"registered":time.time()}
        with self.lock: self.peer=row
        return True,"registered"
    def snapshot(self):
        with self.lock: return {"ready":True,"peer":dict(self.peer) if self.peer else None,"result":self.result}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--secret",required=True); p.add_argument("--port",type=int,default=8768); a=p.parse_args()
    state=State(a.secret)
    class H(BaseHTTPRequestHandler):
        def sendj(self,code,obj):
            b=json.dumps(obj,separators=(",",":")).encode(); self.send_response(code); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(b)
        def auth(self): return hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+state.secret)
        def do_GET(self):
            if not self.auth(): return self.sendj(403,{"error":"forbidden"})
            if urlsplit(self.path).path in ("/health","/peer"): return self.sendj(200,state.snapshot())
            self.sendj(404,{"error":"not_found"})
        def do_POST(self):
            if not self.auth(): return self.sendj(403,{"error":"forbidden"})
            if self.path!="/register": return self.sendj(404,{"error":"not_found"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 1<=n<=8192: raise ValueError("body_size")
                ok,why=state.register(json.loads(self.rfile.read(n)))
                self.sendj(200 if ok else 400,{"accepted":ok,"reason":why})
            except Exception as e: self.sendj(400,{"error":str(e)[:120]})
        def log_message(self,fmt,*args): print("MHRF_TCP_BROKER "+(fmt%args),flush=True)
    srv=ThreadingHTTPServer(("0.0.0.0",a.port),H); srv.daemon_threads=True
    print("MHRF_TCP_BROKER_READY",flush=True); srv.serve_forever()
if __name__=="__main__": main()
