#!/usr/bin/env python3
"""MatrixFlow KVM orchestration control plane; standard-library only."""
from __future__ import annotations
import argparse, json, os, re, sqlite3, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

IDENT=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ARCHES={"x86_64","aarch64"}
class OrchestrationError(ValueError): pass

def positive(v,field,maximum):
    if type(v) is not int or not 1<=v<=maximum: raise OrchestrationError(f"{field} must be an integer in 1..{maximum}")
    return v

def validate_host(raw):
    if not isinstance(raw,dict): raise OrchestrationError("host must be an object")
    hid,arch=raw.get("host_id"),raw.get("architecture")
    if not isinstance(hid,str) or not IDENT.fullmatch(hid): raise OrchestrationError("invalid host_id")
    if arch not in ARCHES: raise OrchestrationError("architecture must be x86_64 or aarch64")
    labels=raw.get("labels",{})
    if not isinstance(labels,dict) or len(json.dumps(labels))>4096: raise OrchestrationError("invalid labels")
    return {"host_id":hid,"architecture":arch,"total_vcpus":positive(raw.get("total_vcpus"),"total_vcpus",4096),
      "total_memory_mb":positive(raw.get("total_memory_mb"),"total_memory_mb",4194304),
      "total_storage_mb":positive(raw.get("total_storage_mb"),"total_storage_mb",16777216),
      "kvm_usable":raw.get("kvm_usable") is True,"labels":labels}

def validate_cluster(raw):
    if not isinstance(raw,dict): raise OrchestrationError("cluster must be an object")
    cid,nodes=raw.get("cluster_id"),raw.get("nodes")
    if not isinstance(cid,str) or not IDENT.fullmatch(cid): raise OrchestrationError("invalid cluster_id")
    if not isinstance(nodes,list) or not 1<=len(nodes)<=64: raise OrchestrationError("nodes must contain 1..64 requests")
    clean=[]; seen=set()
    for n in nodes:
        if not isinstance(n,dict): raise OrchestrationError("node must be an object")
        vid,arch=n.get("vm_id"),n.get("architecture","x86_64")
        if not isinstance(vid,str) or not IDENT.fullmatch(vid) or vid in seen: raise OrchestrationError("invalid or duplicate vm_id")
        if arch not in ARCHES: raise OrchestrationError("unsupported guest architecture")
        seen.add(vid)
        clean.append({"vm_id":vid,"architecture":arch,"vcpus":positive(n.get("vcpus"),"vcpus",256),
          "memory_mb":positive(n.get("memory_mb"),"memory_mb",1048576),"disk_mb":positive(n.get("disk_mb"),"disk_mb",2097152),
          "requires_kvm":n.get("requires_kvm") is not False})
    return {"cluster_id":cid,"nodes":clean}

class Orchestrator:
    def __init__(self,database,heartbeat_ttl=90):
        self.database=str(database); self.heartbeat_ttl=heartbeat_ttl; self.lock=threading.RLock()
        Path(self.database).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS hosts(host_id TEXT PRIMARY KEY,architecture TEXT NOT NULL,total_vcpus INTEGER NOT NULL,total_memory_mb INTEGER NOT NULL,total_storage_mb INTEGER NOT NULL,kvm_usable INTEGER NOT NULL,labels_json TEXT NOT NULL,last_seen REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS reservations(cluster_id TEXT NOT NULL,vm_id TEXT NOT NULL,host_id TEXT NOT NULL REFERENCES hosts(host_id),architecture TEXT NOT NULL,vcpus INTEGER NOT NULL,memory_mb INTEGER NOT NULL,disk_mb INTEGER NOT NULL,state TEXT NOT NULL,created_at REAL NOT NULL,PRIMARY KEY(cluster_id,vm_id));
            CREATE INDEX IF NOT EXISTS reservation_host_state ON reservations(host_id,state);
            """)
    def connect(self):
        db=sqlite3.connect(self.database,timeout=15,isolation_level=None); db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON"); return db
    def register_host(self,raw):
        h=validate_host(raw); now=time.time()
        with self.lock,self.connect() as db:
            db.execute("""INSERT INTO hosts VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(host_id) DO UPDATE SET architecture=excluded.architecture,total_vcpus=excluded.total_vcpus,total_memory_mb=excluded.total_memory_mb,total_storage_mb=excluded.total_storage_mb,kvm_usable=excluded.kvm_usable,labels_json=excluded.labels_json,last_seen=excluded.last_seen""",
            (h["host_id"],h["architecture"],h["total_vcpus"],h["total_memory_mb"],h["total_storage_mb"],int(h["kvm_usable"]),json.dumps(h["labels"],sort_keys=True),now))
        return {"host_id":h["host_id"],"registered":True,"last_seen":now}
    def inventory(self):
        now=time.time(); result=[]
        with self.connect() as db:
            for h in db.execute("SELECT * FROM hosts ORDER BY host_id"):
                u=db.execute("""SELECT COALESCE(SUM(vcpus),0) v,COALESCE(SUM(memory_mb),0) m,COALESCE(SUM(disk_mb),0) d FROM reservations WHERE host_id=? AND state='reserved'""",(h["host_id"],)).fetchone()
                result.append({"host_id":h["host_id"],"architecture":h["architecture"],"online":now-h["last_seen"]<=self.heartbeat_ttl,
                  "heartbeat_age_seconds":round(max(0,now-h["last_seen"]),2),"kvm_usable":bool(h["kvm_usable"]),
                  "capacity":{"vcpus":h["total_vcpus"],"memory_mb":h["total_memory_mb"],"storage_mb":h["total_storage_mb"]},
                  "reserved":{"vcpus":u["v"],"memory_mb":u["m"],"storage_mb":u["d"]},
                  "available":{"vcpus":max(0,h["total_vcpus"]-u["v"]),"memory_mb":max(0,h["total_memory_mb"]-u["m"]),"storage_mb":max(0,h["total_storage_mb"]-u["d"])},
                  "labels":json.loads(h["labels_json"])})
        return result
    def plan_cluster(self,raw,commit=False):
        c=validate_cluster(raw); now=time.time()
        with self.lock,self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM reservations WHERE cluster_id=?",(c["cluster_id"],)).fetchall()
            if old:
                wanted={n["vm_id"]:n for n in c["nodes"]}; saved={r["vm_id"]:r for r in old}
                if set(wanted)!=set(saved): db.rollback(); raise OrchestrationError("cluster_id already exists with different VM roster")
                for vid,n in wanted.items():
                    r=saved[vid]
                    if (r["architecture"],r["vcpus"],r["memory_mb"],r["disk_mb"])!=(n["architecture"],n["vcpus"],n["memory_mb"],n["disk_mb"]):
                        db.rollback(); raise OrchestrationError("cluster_id already exists with different VM specification")
                db.commit()
                return {"cluster_id":c["cluster_id"],"committed":True,"idempotent_replay":True,"placements":[{"vm_id":r["vm_id"],"host_id":r["host_id"],"state":r["state"]} for r in old]}
            hosts=db.execute("SELECT * FROM hosts WHERE last_seen>=? ORDER BY host_id",(now-self.heartbeat_ttl,)).fetchall()
            usage={}
            for h in hosts:
                u=db.execute("""SELECT COALESCE(SUM(vcpus),0) v,COALESCE(SUM(memory_mb),0) m,COALESCE(SUM(disk_mb),0) d FROM reservations WHERE host_id=? AND state='reserved'""",(h["host_id"],)).fetchone()
                usage[h["host_id"]]=[u["v"],u["m"],u["d"]]
            plans=[]
            for n in sorted(c["nodes"],key=lambda x:(-(x["memory_mb"]+x["disk_mb"]),-x["vcpus"],x["vm_id"])):
                choices=[]
                for h in hosts:
                    if h["architecture"]!=n["architecture"] or (n["requires_kvm"] and not h["kvm_usable"]): continue
                    used=usage[h["host_id"]]; caps=[h["total_vcpus"],h["total_memory_mb"],h["total_storage_mb"]]
                    free=[a-b for a,b in zip(caps,used)]; need=[n["vcpus"],n["memory_mb"],n["disk_mb"]]
                    if all(a>=b for a,b in zip(free,need)):
                        score=sum((a-b)/max(1,cap) for a,b,cap in zip(free,need,caps)); choices.append((score,h["host_id"],h))
                if not choices: db.rollback(); raise OrchestrationError(f"insufficient compatible capacity for VM {n['vm_id']}")
                _,_,h=min(choices,key=lambda x:(x[0],x[1])); u=usage[h["host_id"]]
                u[0]+=n["vcpus"]; u[1]+=n["memory_mb"]; u[2]+=n["disk_mb"]
                plans.append({"vm_id":n["vm_id"],"host_id":h["host_id"],"architecture":n["architecture"],"vcpus":n["vcpus"],"memory_mb":n["memory_mb"],"disk_mb":n["disk_mb"],"requires_kvm":n["requires_kvm"],"state":"planned"})
            plans.sort(key=lambda p:p["vm_id"])
            if commit:
                for p in plans: db.execute("INSERT INTO reservations VALUES(?,?,?,?,?,?,?,?,?)",(c["cluster_id"],p["vm_id"],p["host_id"],p["architecture"],p["vcpus"],p["memory_mb"],p["disk_mb"],"reserved",now))
                db.commit()
            else: db.rollback()
            return {"cluster_id":c["cluster_id"],"committed":commit,"idempotent_replay":False,"placements":plans}
    def release_cluster(self,cid):
        if not isinstance(cid,str) or not IDENT.fullmatch(cid): raise OrchestrationError("invalid cluster_id")
        with self.lock,self.connect() as db:
            db.execute("BEGIN IMMEDIATE"); cur=db.execute("UPDATE reservations SET state='released' WHERE cluster_id=? AND state='reserved'",(cid,)); db.commit()
        return {"cluster_id":cid,"released_reservations":cur.rowcount}

class Handler(BaseHTTPRequestHandler):
    server_version="MatrixFlowOrchestrator/0.1"
    def send_json(self,status,obj):
        raw=json.dumps(obj,sort_keys=True).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(raw))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(raw)
    def authorized(self):
        token=self.server.api_token
        return bool(token) and self.headers.get("Authorization","")=="Bearer "+token
    def body(self):
        try: size=int(self.headers.get("Content-Length","0"))
        except ValueError: raise OrchestrationError("invalid Content-Length")
        if not 1<=size<=65536: raise OrchestrationError("body must be 1..65536 bytes")
        return json.loads(self.rfile.read(size))
    def do_GET(self):
        if not self.authorized(): return self.send_json(401,{"error":"unauthorized"})
        if self.path=="/health": return self.send_json(200,{"ok":True,"service":"matrixflow-kvm-orchestrator"})
        if self.path=="/v1/hosts": return self.send_json(200,{"hosts":self.server.service.inventory()})
        return self.send_json(404,{"error":"not_found"})
    def do_POST(self):
        if not self.authorized(): return self.send_json(401,{"error":"unauthorized"})
        try:
            body=self.body()
            if self.path=="/v1/hosts": return self.send_json(201,self.server.service.register_host(body))
            if self.path=="/v1/clusters/plan": return self.send_json(200,self.server.service.plan_cluster(body,self.headers.get("X-MF-Commit-Plan")=="true"))
            if self.path.startswith("/v1/clusters/") and self.path.endswith("/release"):
                cid=self.path[len("/v1/clusters/"):-len("/release")].strip("/"); return self.send_json(200,self.server.service.release_cluster(cid))
            return self.send_json(404,{"error":"not_found"})
        except (OrchestrationError,json.JSONDecodeError) as exc: return self.send_json(400,{"error":str(exc)})
        except Exception as exc: return self.send_json(500,{"error":type(exc).__name__})
    def log_message(self,*args): pass

class ApiServer(ThreadingHTTPServer):
    daemon_threads=True; allow_reuse_address=True
    def __init__(self,address,service,token):
        self.service=service; self.api_token=token; super().__init__(address,Handler)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--database",default="state/orchestrator.sqlite3")
    p.add_argument("--bind",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765)
    p.add_argument("--token",default=os.environ.get("MATRIXFLOW_ORCHESTRATOR_TOKEN")); a=p.parse_args()
    if not a.token or len(a.token)<24: p.error("set MATRIXFLOW_ORCHESTRATOR_TOKEN (minimum 24 characters)")
    if not 1<=a.port<=65535: p.error("port must be 1..65535")
    service=Orchestrator(a.database); server=ApiServer((a.bind,a.port),service,a.token)
    print(json.dumps({"event":"orchestrator_ready","bind":a.bind,"port":a.port,"database":a.database}),flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=="__main__": main()
