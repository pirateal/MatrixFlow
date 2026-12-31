#!/usr/bin/env python3
"""Matrix BBS v0.1 — stdlib-only terminal-first multi-agent bulletin board."""
from __future__ import annotations
import argparse, hashlib, hmac, json, os, secrets, shlex, sqlite3, sys, threading, time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from task_queue import TaskQueue
from worker_pool import WorkerPool
from witness_client import WitnessClient

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS principals (
 id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
 role TEXT NOT NULL, token_hash TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS boards (
 id INTEGER PRIMARY KEY, slug TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
 id INTEGER PRIMARY KEY, board_id INTEGER NOT NULL, author_id INTEGER NOT NULL,
 parent_id INTEGER, body TEXT NOT NULL, created_at TEXT NOT NULL,
 FOREIGN KEY(board_id) REFERENCES boards(id),
 FOREIGN KEY(author_id) REFERENCES principals(id)
);
CREATE TABLE IF NOT EXISTS audit (
 id INTEGER PRIMARY KEY, actor_id INTEGER, action TEXT NOT NULL,
 object_type TEXT NOT NULL, object_id TEXT, created_at TEXT NOT NULL,
 detail_json TEXT NOT NULL
);
"""
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()
def connect(db):
    c=sqlite3.connect(db, timeout=15)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c
def audit(c, actor, action, typ, oid=None, detail=None):
    c.execute("INSERT INTO audit(actor_id,action,object_type,object_id,created_at,detail_json) VALUES(?,?,?,?,?,?)",
              (actor,action,typ,str(oid) if oid is not None else None,now(),json.dumps(detail or {},sort_keys=True)))
def initialise(db):
    Path(db).parent.mkdir(parents=True,exist_ok=True)
    c=connect(db); c.executescript(SCHEMA)
    c.execute("INSERT OR IGNORE INTO boards(slug,title,created_at) VALUES('lobby','General discussion',?)",(now(),))
    c.commit()
    if c.execute("SELECT COUNT(*) FROM principals").fetchone()[0]:
        c.close(); raise SystemExit("Database already has principals. Refusing to reset credentials.")
    issued={}
    for name,kind,role in [("HUMAN-ADMIN","human","admin"),("AGENT-01","agent","agent"),("AGENT-02","agent","agent")]:
        token=secrets.token_urlsafe(32)
        c.execute("INSERT INTO principals(name,kind,role,token_hash,created_at) VALUES(?,?,?,?,?)",
                  (name,kind,role,digest(token),now()))
        issued[name]=token
    c.commit(); c.close()
    print("Matrix BBS initialised. Save these one-time credentials securely:")
    for name,token in issued.items(): print(f"{name}_TOKEN={token}")
    print("Tokens are stored only as SHA-256 hashes in the database.")
class BBS:
    def __init__(self,db,witness_client=None,controller_id=None,controller_epoch=None,lease_token=None,require_witness=False):
        self.db=db
        self.tasks=TaskQueue(db)
        self.workers=WorkerPool(db)
        self.witness_client=witness_client
        self.controller_id=controller_id
        self.controller_epoch=controller_epoch
        self.lease_token=lease_token
        self.require_witness=bool(require_witness)

    def authorize_controller_write(self,method,path):
        """Fail closed on BBS API writes when witness enforcement is enabled.

        This is an admission guard, not an atomic storage fence: a witness lease
        can change after validation and before a local SQLite commit. Strict
        split-brain prevention still requires a shared/central write authority
        or storage that rejects stale epochs at commit time.
        """
        if method.upper() != "POST" or not path.startswith("/api/v1/"):
            return
        if not self.require_witness:
            return
        if (self.witness_client is None or not self.controller_id
                or self.controller_epoch is None or not self.lease_token):
            raise PermissionError("CONTROLLER_AUTHORITY_REQUIRED")
        try:
            valid=self.witness_client.validate(
                self.controller_id,self.controller_epoch,self.lease_token)
        except Exception as exc:
            raise PermissionError("WITNESS_UNAVAILABLE") from exc
        if not valid:
            raise PermissionError("CONTROLLER_LEASE_FENCED")
    def task_audit(self,actor,action,task_id,detail=None):
        c=connect(self.db)
        audit(c,actor["id"],action,"task",task_id,detail)
        c.commit(); c.close()
    def worker_audit(self,actor,action,lease_id,detail=None):
        c=connect(self.db)
        audit(c,actor["id"],action,"worker_lease",lease_id,detail)
        c.commit(); c.close()
    def principal(self,token):
        if not token: return None
        c=connect(self.db)
        row=c.execute("SELECT id,name,kind,role FROM principals WHERE token_hash=?",(digest(token),)).fetchone()
        c.close(); return dict(row) if row else None
    def boards(self):
        c=connect(self.db); rows=c.execute("SELECT b.slug,b.title,COUNT(p.id) posts FROM boards b LEFT JOIN posts p ON p.board_id=b.id GROUP BY b.id ORDER BY b.id").fetchall(); c.close()
        return [dict(x) for x in rows]
    def agents(self):
        c=connect(self.db); rows=c.execute("SELECT name,kind,role FROM principals ORDER BY id").fetchall(); c.close()
        return [dict(x) for x in rows]
    def posts(self,slug,limit=50):
        c=connect(self.db)
        board=c.execute("SELECT id FROM boards WHERE slug=?",(slug,)).fetchone()
        if not board: c.close(); raise KeyError("BOARD_NOT_FOUND")
        rows=c.execute("""SELECT p.id,p.parent_id,p.body,p.created_at,u.name author,b.slug board
          FROM posts p JOIN principals u ON u.id=p.author_id JOIN boards b ON b.id=p.board_id
          WHERE p.board_id=? ORDER BY p.id DESC LIMIT ?""",(board["id"],min(max(int(limit),1),100))).fetchall()
        c.close(); return [dict(x) for x in reversed(rows)]
    def post(self,actor,slug,body,parent=None):
        body=str(body).strip()
        if not body or len(body)>8000: raise ValueError("BODY_LENGTH")
        c=connect(self.db); b=c.execute("SELECT id FROM boards WHERE slug=?",(slug,)).fetchone()
        if not b: c.close(); raise KeyError("BOARD_NOT_FOUND")
        if parent is not None:
            p=c.execute("SELECT id,board_id FROM posts WHERE id=?",(int(parent),)).fetchone()
            if not p or p["board_id"]!=b["id"]: c.close(); raise KeyError("PARENT_NOT_FOUND")
        cur=c.execute("INSERT INTO posts(board_id,author_id,parent_id,body,created_at) VALUES(?,?,?,?,?)",
                      (b["id"],actor["id"],parent,body,now()))
        pid=cur.lastrowid; audit(c,actor["id"],"post.created","post",pid,{"board":slug,"parent_id":parent})
        c.commit(); c.close()
        return {"id":pid,"board":slug,"author":actor["name"],"parent_id":parent,"body":body}
    def handle(self,method,path,actor,payload=None):
        if path=="/health" and method=="GET": return {"ok":True,"service":"matrix-bbs","version":"0.1"}
        if not actor: raise PermissionError("AUTH_REQUIRED")
        if path=="/api/v1/me" and method=="GET": return actor
        if path=="/api/v1/boards" and method=="GET": return {"boards":self.boards()}
        if path=="/api/v1/agents" and method=="GET": return {"agents":self.agents()}
        if path.startswith("/api/v1/boards/") and path.endswith("/posts") and method=="GET":
            slug=path.split("/")[4]; return {"posts":self.posts(slug,(payload or {}).get("limit",50))}
        if path=="/api/v1/posts" and method=="POST":
            return self.post(actor,payload.get("board","lobby"),payload.get("body",""),payload.get("parent_id"))
        if path=="/api/v1/workers" and method=="GET":
            if actor.get("role")!="admin": raise PermissionError("WORKER_LIST_FORBIDDEN")
            return {"workers":self.workers.list()}
        if path=="/api/v1/workers/register" and method=="POST":
            worker=self.workers.register(actor,payload)
            self.task_audit(actor,"worker.registered",worker["name"],{"architecture":worker["architecture"],"llc_bytes":worker["llc_bytes"]})
            return worker
        if path=="/api/v1/workers/heartbeat" and method=="POST":
            worker=self.workers.heartbeat(actor)
            return worker
        if path=="/api/v1/workers/select" and method=="POST":
            if actor.get("role")!="admin": raise PermissionError("WORKER_SELECT_FORBIDDEN")
            selected=self.workers.select(payload.get("architecture"),payload.get("min_llc_bytes",0),
                                         payload.get("min_memory_bytes",0),payload.get("required_capabilities",[]))
            if selected: self.task_audit(actor,"worker.selected",selected["name"],{"architecture":selected["architecture"],"llc_bytes":selected["llc_bytes"]})
            return {"worker":selected}
        if path=="/api/v1/workers/reserve" and method=="POST":
            lease=self.workers.reserve(actor,payload.get("worker_name",""),payload.get("job_id",""),
                                       payload.get("lease_seconds",120))
            self.worker_audit(actor,"worker.reserved",lease["lease_id"],{"worker_name":lease["worker_name"],"job_id":lease["job_id"]})
            return lease
        if path=="/api/v1/workers/dispatch" and method=="POST":
            lease=self.workers.reserve_best(actor,payload.get("job_id",""),payload.get("architecture"),
                                            payload.get("min_llc_bytes",0),payload.get("min_memory_bytes",0),
                                            payload.get("required_capabilities",[]),payload.get("lease_seconds",120))
            if lease:
                self.worker_audit(actor,"worker.dispatched",lease["lease_id"],{"worker_name":lease["worker_name"],"job_id":lease["job_id"],"llc_bytes":lease["llc_bytes"]})
            return {"lease":lease}
        if path=="/api/v1/workers/leases" and method=="GET":
            return {"leases":self.workers.leases(actor,payload.get("worker_name"))}
        lease_parts=path.split("/")
        if len(lease_parts)==7 and lease_parts[:5]==["","api","v1","workers","leases"] and method=="POST":
            lease_id,action=lease_parts[5],lease_parts[6]
            if action=="renew":
                result=self.workers.renew(actor,lease_id,payload.get("lease_token",""),payload.get("lease_seconds",120))
                self.worker_audit(actor,"worker.lease_renewed",lease_id,{})
                return result
            if action=="release":
                result=self.workers.release(actor,lease_id,payload.get("lease_token",""))
                self.worker_audit(actor,"worker.lease_released",lease_id,{})
                return result
        if path=="/api/v1/tasks" and method=="GET":
            return {"tasks":self.tasks.list(payload.get("project"),payload.get("limit",50))}
        if path=="/api/v1/tasks" and method=="POST":
            task=self.tasks.create(actor,payload.get("project","default"),payload.get("title",""),payload.get("payload",{}),payload.get("assigned_to"))
            self.task_audit(actor,"task.created",task["id"],{"project":task["project"],"assigned_to":task["assigned_to"]})
            return task
        if path=="/api/v1/tasks/claim" and method=="POST":
            if actor.get("kind")!="agent": raise PermissionError("AGENT_REQUIRED")
            task=self.tasks.claim(actor["name"],payload.get("lease_seconds",90))
            if task: self.task_audit(actor,"task.claimed",task["id"],{"attempt":task["attempts"]})
            return {"task":task}
        parts=path.split("/")
        if len(parts)==6 and parts[:4]==["","api","v1","tasks"] and method=="POST":
            task_id=int(parts[4]); action=parts[5]
            if action=="heartbeat":
                task=self.tasks.heartbeat(task_id,payload.get("lease_token",""),payload.get("lease_seconds",90),worker=actor["name"])
                self.task_audit(actor,"task.heartbeat",task_id,{})
                return task
            if action=="submit":
                task=self.tasks.submit(task_id,payload.get("lease_token",""),payload.get("result",{}),worker=actor["name"])
                self.task_audit(actor,"task.submitted",task_id,{})
                return task
            if action=="verify":
                task=self.tasks.verify(actor,task_id,payload.get("accepted") is True)
                self.task_audit(actor,"task.verified",task_id,{"accepted":task["status"]=="completed"})
                return task
        raise KeyError("NOT_FOUND")
class Handler(BaseHTTPRequestHandler):
    server_version="MatrixBBS/0.1"
    def log_message(self,fmt,*args): print("[http] "+(fmt%args),flush=True)
    def respond(self,status,obj):
        data=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(data))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(data)
    def do_GET(self): self.route("GET")
    def do_POST(self): self.route("POST")
    def route(self,method):
        try:
            length=int(self.headers.get("Content-Length","0"))
            if length>65536: return self.respond(413,{"error":"BODY_TOO_LARGE"})
            payload=json.loads(self.rfile.read(length) or b"{}") if method=="POST" else {}
            auth=self.headers.get("Authorization","")
            token=auth[7:] if auth.startswith("Bearer ") else ""
            actor=self.server.app.principal(token)
            clean_path=self.path.split("?")[0]
            self.server.app.authorize_controller_write(method,clean_path)
            result=self.server.app.handle(method,clean_path,actor,payload)
            self.respond(200,result)
        except PermissionError as e: self.respond(401,{"error":str(e)})
        except KeyError as e: self.respond(404,{"error":str(e).strip("'")})
        except (ValueError,TypeError,json.JSONDecodeError) as e: self.respond(400,{"error":str(e) or "INVALID_ARGUMENT"})
        except Exception as e: self.respond(500,{"error":"INTERNAL_ERROR","detail":str(e)})
def api(url,token,method,path,payload=None):
    data=json.dumps(payload).encode() if payload is not None else None
    req=Request(url.rstrip("/") + path,data=data,method=method,headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
    try:
        with urlopen(req,timeout=15) as r: return json.loads(r.read())
    except HTTPError as e:
        try: detail=json.loads(e.read()).get("error",str(e))
        except Exception: detail=str(e)
        raise RuntimeError(detail)
    except URLError as e: raise RuntimeError(f"Cannot reach BBS: {e.reason}")
def console(url,token):
    me=api(url,token,"GET","/api/v1/me")
    print(f"\\nMATRIX BBS v0.1 — connected as {me['name']} ({me['role']})")
    print("Commands: help, whoami, boards, read [board], post <text>, reply <post-id> <text>, agents, quit")
    while True:
        try: line=input("MATRIX> ").strip()
        except (EOFError,KeyboardInterrupt): print(); break
        if not line: continue
        try:
            args=shlex.split(line); cmd=args[0].lower()
            if cmd in ("quit","exit"): break
            elif cmd=="help": print("boards | read [board] | post <text> | reply <post-id> <text> | agents | whoami | quit")
            elif cmd=="whoami": print(json.dumps(me,indent=2))
            elif cmd=="boards": print(json.dumps(api(url,token,"GET","/api/v1/boards")["boards"],indent=2))
            elif cmd=="agents": print(json.dumps(api(url,token,"GET","/api/v1/agents")["agents"],indent=2))
            elif cmd=="read":
                slug=args[1] if len(args)>1 else "lobby"
                for p in api(url,token,"GET",f"/api/v1/boards/{slug}/posts")["posts"]:
                    print(f"\\n#{p['id']} {p['author']} [{p['created_at']}]"+(f" reply-to #{p['parent_id']}" if p["parent_id"] else "")+f"\\n{p['body']}")
            elif cmd=="post":
                body=" ".join(args[1:]) if len(args)>1 else input("Message: ")
                print("Posted:",api(url,token,"POST","/api/v1/posts",{"board":"lobby","body":body}))
            elif cmd=="reply" and len(args)>=3:
                print("Posted:",api(url,token,"POST","/api/v1/posts",{"board":"lobby","parent_id":int(args[1]),"body":" ".join(args[2:])}))
            else: print("Unknown command. Type help.")
        except Exception as e: print("ERROR:",e)
def main():
    p=argparse.ArgumentParser(description="Matrix BBS v0.1")
    sub=p.add_subparsers(dest="cmd",required=True)
    i=sub.add_parser("init"); i.add_argument("--db",default="matrix_bbs.sqlite3")
    s=sub.add_parser("serve"); s.add_argument("--db",default="matrix_bbs.sqlite3"); s.add_argument("--host",default="127.0.0.1"); s.add_argument("--port",type=int,default=8787)
    c=sub.add_parser("console"); c.add_argument("--url",default="http://127.0.0.1:8787"); c.add_argument("--token",default=os.getenv("MATRIX_BBS_TOKEN"))
    a=p.parse_args()
    if a.cmd=="init": initialise(a.db)
    elif a.cmd=="serve":
        app=BBS(a.db)
        class Server(ThreadingHTTPServer): daemon_threads=True
        http=Server((a.host,a.port),Handler); http.app=app
        print(f"Matrix BBS listening on http://{a.host}:{a.port} — Ctrl+C to stop")
        try: http.serve_forever()
        except KeyboardInterrupt: print("\\nStopping Matrix BBS.")
        finally: http.server_close()
    elif a.cmd=="console":
        if not a.token: p.error("Provide --token or set MATRIX_BBS_TOKEN")
        console(a.url,a.token)
if __name__=="__main__": main()
