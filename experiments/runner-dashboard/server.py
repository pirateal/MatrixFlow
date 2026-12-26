#!/usr/bin/env python3
"""Read-only resource dashboard plus a small whitelist of safe diagnostics."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import json, os, platform, shutil, socket, subprocess, time, urllib.request, math

START = time.time()
ROOT = os.path.dirname(os.path.abspath(__file__))

def read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8") as f: return f.read()
    except Exception: return default

def mem_info():
    vals = {}
    for line in read_text("/proc/meminfo").splitlines():
        p = line.split()
        if len(p) >= 2:
            try: vals[p[0].rstrip(":")] = int(p[1]) * 1024
            except: pass
    total, avail = vals.get("MemTotal", 0), vals.get("MemAvailable", 0)
    return {"total_bytes": total, "available_bytes": avail, "used_bytes": max(0,total-avail)}

def cpu_info():
    model = "Unknown"
    for line in read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":",1)[-1].strip(); break
    return {"model": model, "logical_cores": os.cpu_count() or 1,
            "load_average": list(os.getloadavg()) if hasattr(os,"getloadavg") else []}

def ip_info():
    local = []
    try:
        out = subprocess.check_output(["hostname","-I"], text=True, timeout=2).strip()
        local = out.split()
    except Exception: pass
    public = "unavailable"
    try:
        req = urllib.request.Request("https://api.ipify.org", headers={"User-Agent":"MatrixFlowRunnerDashboard/1.0"})
        with urllib.request.urlopen(req, timeout=4) as r: public = r.read(100).decode("ascii","replace").strip()
    except Exception as e: public = "lookup failed"
    return {"hostname": socket.gethostname(), "local_addresses": local, "public_egress_ip": public}

def net_bytes():
    rx=tx=0
    for line in read_text("/proc/net/dev").splitlines()[2:]:
        if ":" not in line: continue
        name, data = line.split(":",1)
        if name.strip() == "lo": continue
        p=data.split()
        try: rx += int(p[0]); tx += int(p[8])
        except: pass
    return {"rx_bytes":rx,"tx_bytes":tx}

def status():
    du=shutil.disk_usage("/")
    try: procs=len([x for x in os.listdir("/proc") if x.isdigit()])
    except: procs=None
    return {"timestamp":time.time(),"uptime_seconds":round(time.time()-START,1),
      "os":platform.platform(),"kernel":platform.release(),"python":platform.python_version(),
      "cpu":cpu_info(),"memory":mem_info(),"disk":{"total_bytes":du.total,"used_bytes":du.used,"free_bytes":du.free},
      "network":net_bytes(),"ip":ip_info(),"process_count":procs}

def run_task(task):
    if task == "cpu":
        t0=time.perf_counter(); n=0; x=0.0
        deadline=t0+1.5
        while time.perf_counter()<deadline:
            for i in range(1000): x += math.sqrt((i+1)*(n%997+1))
            n += 1000
        return {"task":"CPU arithmetic sample","duration_seconds":round(time.perf_counter()-t0,3),
                "iterations":n,"checksum":round(x,3),"note":"Short single-process diagnostic; not a benchmark ranking."}
    if task == "disk":
        path=os.path.join(ROOT,".dashboard-disk-probe")
        payload=b"MatrixFlow temporary disk I/O probe\n"*32768
        t0=time.perf_counter()
        with open(path,"wb") as f: f.write(payload); f.flush(); os.fsync(f.fileno())
        written=os.path.getsize(path)
        os.remove(path)
        return {"task":"Temporary disk write/readiness probe","bytes_written":written,
                "duration_seconds":round(time.perf_counter()-t0,3),"temporary_file_removed":True}
    if task == "network":
        results={}
        for host in ("github.com","api.ipify.org","cloudflare.com"):
            t0=time.perf_counter()
            try:
                socket.getaddrinfo(host,443)
                with socket.create_connection((host,443),timeout=3): pass
                results[host]={"tcp_443":"PASS","seconds":round(time.perf_counter()-t0,3)}
            except Exception as e: results[host]={"tcp_443":"FAIL","error":str(e)[:180]}
        return {"task":"Outbound DNS/TCP connectivity check","targets":results}
    if task == "refresh": return {"task":"Status refreshed","status":status()}
    raise ValueError("Unknown diagnostic")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): print("HTTP", self.address_string(), fmt%args, flush=True)
    def send(self, code, body, typ="application/json; charset=utf-8"):
        raw=body if isinstance(body,bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type",typ)
        self.send_header("Content-Length",str(len(raw))); self.send_header("Cache-Control","no-store")
        self.send_header("Access-Control-Allow-Origin","*"); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        p=urlparse(self.path).path
        if p=="/api/status":
            self.send(200,json.dumps(status()))
        elif p=="/health":
            self.send(200,'{"ok":true}')
        elif p=="/" or p=="/index.html":
            try: self.send(200,open(os.path.join(ROOT,"index.html"),"rb").read(),"text/html; charset=utf-8")
            except Exception as e: self.send(500,str(e),"text/plain")
        else: self.send(404,'{"error":"not found"}')
    def do_POST(self):
        if urlparse(self.path).path!="/api/task": return self.send(404,'{"error":"not found"}')
        try:
            n=int(self.headers.get("Content-Length","0"))
            if n>2048: return self.send(413,'{"error":"too large"}')
            data=json.loads(self.rfile.read(n) or b"{}")
            result=run_task(data.get("task",""))
            self.send(200,json.dumps({"ok":True,"result":result}))
        except Exception as e: self.send(400,json.dumps({"ok":False,"error":str(e)[:300]}))
    def do_OPTIONS(self):
        self.send(204,"")
if __name__=="__main__":
    server=ThreadingHTTPServer(("0.0.0.0",8000),Handler)
    print("MatrixFlow resource dashboard listening on 0.0.0.0:8000",flush=True)
    server.serve_forever()
