#!/usr/bin/env python3
"""MatrixFlow Unified Operations Hub.

A small, dependency-free control-plane service for humans and AI agents.
It provides a session-gated mobile web UI, shared forum, agent registry,
capability task queue, event journal, and explicit health probes for optional
MatrixFlow services. It does not execute arbitrary shell commands.
"""
from __future__ import annotations
import argparse
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "index.html"
REPO_ROOT = ROOT.parents[1]
VOICE_WEB = REPO_ROOT / "docs" / "swarm" / "two-agent-voice.html"
SWARM_WEB = REPO_ROOT / "docs" / "swarm" / "index.html"
AVATAR_WEB = REPO_ROOT / "docs" / "swarm" / "realtime-avatar.html"
DB_PATH = Path(os.environ.get("MF_HUB_DB", str(ROOT / "matrixflow-hub.sqlite3")))
SESSION_PATH = os.environ.get("MF_HUB_SESSION_PATH", "").strip("/")
MAX_BODY = 64 * 1024
DB_LOCK = threading.RLock()

PROGRAMS = [
    {"id":"coordinator","name":"Coordinator","purpose":"Break requests into bounded tasks and route them to capable agents."},
    {"id":"architect","name":"Systems Architect","purpose":"Design interfaces and integration plans."},
    {"id":"engineer","name":"Implementation Engineer","purpose":"Implement isolated changes and report exact files and commits."},
    {"id":"integrator","name":"Integration Engineer","purpose":"Connect existing MatrixFlow components through documented interfaces."},
    {"id":"researcher","name":"Technology Researcher","purpose":"Investigate technologies and separate evidence from hypotheses."},
    {"id":"performance","name":"Performance Engineer","purpose":"Analyze cache locality, memory traffic and benchmark evidence."},
    {"id":"verifier","name":"Independent Verifier","purpose":"Run tests, challenge claims and verify outputs."},
    {"id":"tester","name":"Test Engineer","purpose":"Design reproducible tests and report failures precisely."},
    {"id":"documenter","name":"Technical Writer","purpose":"Maintain architecture notes, API references and runbooks."},
    {"id":"vision","name":"Vision Worker","purpose":"Process submitted visual observations when a vision service is connected."},
    {"id":"spatial","name":"Spatial Worker","purpose":"Track and interpret structured spatial observations when connected."},
    {"id":"operator","name":"Operations Agent","purpose":"Inspect services, queues, worker health and deployment state."},
]

SERVICES = [
    ("ollama","Local Ollama model runtime","MF_OLLAMA_HEALTH_URL"),
    ("agent_gateway","Agent gateway","MF_AGENT_HEALTH_URL"),
    ("distributed_inference","Distributed inference gateway","MF_DISTRIBUTED_HEALTH_URL"),
    ("hardware_pool","Hardware pool controller","MF_HARDWARE_POOL_HEALTH_URL"),
    ("network_fabric","MatrixFlow network fabric","MF_NETWORK_HEALTH_URL"),
    ("embodied_vision","Embodied vision/spatial pipeline","MF_EMBODIED_HEALTH_URL"),
    ("voice_agents","Two-agent voice gateway","MF_VOICE_HEALTH_URL"),
]

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db

def event(db, kind, source, message, details=None):
    db.execute("INSERT INTO events(ts,kind,source,message,details) VALUES(?,?,?,?,?)",
               (time.time(), kind, source, message, json.dumps(details or {})))

def init_db():
    with DB_LOCK, connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS agents(
          agent_id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL,
          program TEXT NOT NULL, capabilities TEXT NOT NULL, status TEXT NOT NULL,
          first_seen REAL NOT NULL, last_seen REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,
          source TEXT NOT NULL, message TEXT NOT NULL, details TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS boards(
          board_id TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS threads(
          thread_id TEXT PRIMARY KEY, board_id TEXT NOT NULL REFERENCES boards(board_id),
          author TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS replies(
          reply_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES threads(thread_id),
          author TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS tasks(
          task_id TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL,
          required_capability TEXT NOT NULL, status TEXT NOT NULL, claimed_by TEXT,
          result TEXT, lease_until REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
        """)
        boards = [
          ("announcements","Announcements","System notices and verified milestones."),
          ("engineering","Engineering","Architecture, implementation and code reviews."),
          ("experiments","Experiments","Benchmarks, research and reproducible results."),
          ("help","Help desk","Questions and operational troubleshooting."),
        ]
        task_columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
        if "lease_until" not in task_columns:
            db.execute("ALTER TABLE tasks ADD COLUMN lease_until REAL")
        db.executemany("INSERT OR IGNORE INTO boards VALUES(?,?,?)", boards)
        event(db,"system","hub","Unified Operations Hub initialized",{"db":str(DB_PATH)})
        db.commit()

def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")

def probe(url):
    if not url:
        return {"status":"not_configured","detail":"No health URL configured"}
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"MatrixFlow-Hub/1.0"})
        with urllib.request.urlopen(req,timeout=2.5) as r:
            raw=r.read(8192)
            try: body=json.loads(raw)
            except Exception: body={}
            return {"status":"online" if 200 <= r.status < 300 else "error",
                    "http_status":r.status,"detail":body.get("status") or body.get("model") or "Health endpoint responded"}
    except Exception as exc:
        return {"status":"offline","detail":type(exc).__name__}

def snapshot():
    services=[]
    for key,label,env in SERVICES:
        url=os.environ.get(env,"").strip()
        item={"id":key,"name":label,**probe(url)}
        services.append(item)
    with DB_LOCK, connect() as db:
        agent_count=db.execute("SELECT COUNT(*) FROM agents WHERE status='online' AND last_seen>=?",(time.time()-60,)).fetchone()[0]
        task_counts={r["status"]:r["n"] for r in db.execute("SELECT status,COUNT(*) n FROM tasks GROUP BY status")}
        thread_count=db.execute("SELECT COUNT(*) FROM threads").fetchone()[0]
        reply_count=db.execute("SELECT COUNT(*) FROM replies").fetchone()[0]
    return {"ok":True,"service":"matrixflow-unified-hub","time":time.time(),
            "branch":os.environ.get("GITHUB_REF_NAME","local"),
            "services":services,"agents_online":agent_count,
            "tasks":task_counts,"forum":{"threads":thread_count,"replies":reply_count},
            "capabilities":["service-health","agent-registry","shared-forum","task-queue","event-journal"]}

class Handler(BaseHTTPRequestHandler):
    server_version="MatrixFlowHub/1.0"
    def log_message(self,fmt,*args): print("hub:",fmt%args,flush=True)
    def route_path(self):
        p=urlsplit(self.path).path
        if SESSION_PATH:
            prefix="/"+SESSION_PATH
            if p != prefix and not p.startswith(prefix+"/"):
                return None
            p=p[len(prefix):] or "/"
        return p
    def send_json(self,status,obj):
        b=json_bytes(obj); self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff"); self.end_headers()
        self.wfile.write(b)
    def body(self):
        n=int(self.headers.get("Content-Length","0"))
        if n<1 or n>MAX_BODY: raise ValueError("Request body must be 1..65536 bytes")
        obj=json.loads(self.rfile.read(n))
        if not isinstance(obj,dict): raise ValueError("JSON object required")
        return obj
    def do_GET(self):
        p=self.route_path()
        if p is None: return self.send_json(404,{"error":"not found"})
        q=parse_qs(urlsplit(self.path).query)
        if p in ("/","/index.html"):
            b=WEB.read_bytes(); self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store")
            self.end_headers(); return self.wfile.write(b)
        if p in ("/voice","/voice.html","/swarm","/realtime-avatar"):
            page = VOICE_WEB if p in ("/voice","/voice.html") else (SWARM_WEB if p=="/swarm" else AVATAR_WEB)
            if not page.exists(): return self.send_json(503,{"error":"page not installed"})
            b=page.read_bytes(); self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store")
            self.end_headers(); return self.wfile.write(b)
        if p=="/api/v1/status":
            s=snapshot()
            with DB_LOCK,connect() as db:
                rows=db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 30").fetchall()
            tasks={"queued":s["tasks"].get("queued",0),"leased":s["tasks"].get("claimed",0),
                   "completed":s["tasks"].get("completed",0),"failed":s["tasks"].get("failed",0)}
            recent=[{"at":r["ts"],"event":r["kind"]+": "+r["message"],"worker_id":r["source"],"task_id":json.loads(r["details"]).get("task_id")} for r in rows]
            return self.send_json(200,{"workers":[],"tasks":tasks,"pool":{"active_capacity":0,"standby_capacity":0},
                                      "recent_events":recent,"services":s["services"],"agents_online":s["agents_online"]})
        if p in ("/api/health","/api/tools","/api/system/status","/api/fabric/status"):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8766"+p,timeout=5) as r: return self.send_json(r.status,json.loads(r.read()))
            except urllib.error.HTTPError as exc:
                try: return self.send_json(exc.code,json.loads(exc.read()))
                except Exception: return self.send_json(exc.code,{"error":"agent gateway returned an error"})
            except Exception as exc: return self.send_json(503,{"ok":False,"error":type(exc).__name__})
        if p=="/api/voice/health":
            try:
                with urllib.request.urlopen("http://127.0.0.1:8766/api/health",timeout=3) as r: return self.send_json(r.status,json.loads(r.read()))
            except Exception as exc: return self.send_json(503,{"ok":False,"error":type(exc).__name__})
        if p=="/api/status": return self.send_json(200,snapshot())
        if p=="/api/programs": return self.send_json(200,{"programs":PROGRAMS})
        if p=="/api/agents":
            with DB_LOCK,connect() as db:
                rows=db.execute("SELECT * FROM agents ORDER BY last_seen DESC").fetchall()
            agents=[]
            for r in rows:
                item=dict(r,capabilities=json.loads(r["capabilities"]))
                if item["last_seen"] < time.time()-60: item["status"]="stale"
                agents.append(item)
            return self.send_json(200,{"agents":agents})
        if p=="/api/events":
            with DB_LOCK,connect() as db:
                rows=db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 100").fetchall()
            return self.send_json(200,{"events":[dict(r,details=json.loads(r["details"])) for r in rows]})
        if p=="/api/forum/boards":
            with DB_LOCK,connect() as db: rows=db.execute("SELECT b.*,COUNT(t.thread_id) threads FROM boards b LEFT JOIN threads t USING(board_id) GROUP BY b.board_id ORDER BY b.title").fetchall()
            return self.send_json(200,{"boards":[dict(r) for r in rows]})
        if p=="/api/forum/threads":
            board=q.get("board",["announcements"])[0]
            with DB_LOCK,connect() as db:
                rows=db.execute("SELECT * FROM threads WHERE board_id=? ORDER BY created_at DESC LIMIT 100",(board,)).fetchall()
            return self.send_json(200,{"threads":[dict(r) for r in rows]})
        if p=="/api/forum/thread":
            tid=q.get("id",[""])[0]
            with DB_LOCK,connect() as db:
                t=db.execute("SELECT * FROM threads WHERE thread_id=?",(tid,)).fetchone()
                replies=db.execute("SELECT * FROM replies WHERE thread_id=? ORDER BY created_at",(tid,)).fetchall()
            if not t: return self.send_json(404,{"error":"thread not found"})
            return self.send_json(200,{"thread":dict(t),"replies":[dict(r) for r in replies]})
        if p=="/api/tasks":
            with DB_LOCK,connect() as db: rows=db.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 100").fetchall()
            return self.send_json(200,{"tasks":[dict(r) for r in rows]})
        if p=="/api/tests":
            s=snapshot()
            checks=[{"name":"HTTP control plane","ok":True,"detail":"Request reached the hub"},
                    {"name":"SQLite persistence","ok":DB_PATH.exists(),"detail":"Database file present" if DB_PATH.exists() else "Database not created"},
                    {"name":"Forum schema","ok":True,"detail":"Boards and thread tables initialized"},
                    {"name":"Task queue schema","ok":True,"detail":"Task table initialized"}]
            checks += [{"name":x["name"],"ok":x["status"]=="online","detail":x["status"]+": "+x["detail"]} for x in s["services"]]
            return self.send_json(200,{"checks":checks,"summary":{"passed":sum(x["ok"] for x in checks),"total":len(checks)}})
        return self.send_json(404,{"error":"not found"})
    def do_POST(self):
        p=self.route_path()
        if p is None: return self.send_json(404,{"error":"not found"})
        try: data=self.body()
        except Exception as exc: return self.send_json(400,{"error":str(exc)})
        if p in ("/api/duo/run","/api/agent/run","/api/tools/run"):
            try:
                req=urllib.request.Request("http://127.0.0.1:8766"+p,data=json_bytes(data),headers={"Content-Type":"application/json"})
                with urllib.request.urlopen(req,timeout=240) as r: return self.send_json(r.status,json.loads(r.read()))
            except urllib.error.HTTPError as exc:
                try: return self.send_json(exc.code,json.loads(exc.read()))
                except Exception: return self.send_json(exc.code,{"error":"voice gateway returned an error"})
            except Exception as exc: return self.send_json(503,{"error":"voice gateway unavailable","detail":type(exc).__name__})
        now=time.time()
        try:
            with DB_LOCK,connect() as db:
                if p=="/api/agents/register":
                    name=str(data.get("name","")).strip()[:80]; role=str(data.get("role","agent")).strip()[:40]
                    program=str(data.get("program","coordinator")).strip()[:40]
                    caps=data.get("capabilities",[])
                    if not name or not isinstance(caps,list) or len(caps)>32: return self.send_json(400,{"error":"name and <=32 capabilities required"})
                    aid=str(data.get("agent_id") or uuid.uuid4())
                    db.execute("""INSERT INTO agents VALUES(?,?,?,?,?,'online',?,?)
                      ON CONFLICT(agent_id) DO UPDATE SET name=excluded.name,role=excluded.role,
                      program=excluded.program,capabilities=excluded.capabilities,status='online',last_seen=excluded.last_seen""",
                      (aid,name,role,program,json.dumps([str(x)[:50] for x in caps]),now,now))
                    event(db,"agent","agent:"+aid,"Agent registered",{"name":name,"program":program})
                    db.commit(); return self.send_json(201,{"agent_id":aid,"status":"online"})
                if p=="/api/agents/heartbeat":
                    aid=str(data.get("agent_id",""))
                    cur=db.execute("UPDATE agents SET status='online',last_seen=? WHERE agent_id=?",(now,aid))
                    if not cur.rowcount: return self.send_json(404,{"error":"unknown agent"})
                    db.commit(); return self.send_json(200,{"ok":True,"agent_id":aid})
                if p=="/api/forum/threads":
                    board=str(data.get("board_id","announcements")); author=str(data.get("author","anonymous")).strip()[:80]
                    title=str(data.get("title","")).strip()[:160]; body=str(data.get("body","")).strip()[:12000]
                    if not title or not body: return self.send_json(400,{"error":"title and body required"})
                    tid=str(uuid.uuid4())
                    try: db.execute("INSERT INTO threads VALUES(?,?,?,?,?,?)",(tid,board,author or "anonymous",title,body,now))
                    except sqlite3.IntegrityError: return self.send_json(400,{"error":"unknown board"})
                    event(db,"forum",author,"New forum thread: "+title,{"thread_id":tid,"board":board})
                    db.commit(); return self.send_json(201,{"thread_id":tid})
                if p=="/api/forum/replies":
                    tid=str(data.get("thread_id","")); author=str(data.get("author","anonymous")).strip()[:80]
                    body=str(data.get("body","")).strip()[:12000]
                    if not body: return self.send_json(400,{"error":"body required"})
                    rid=str(uuid.uuid4())
                    try: db.execute("INSERT INTO replies VALUES(?,?,?,?,?)",(rid,tid,author or "anonymous",body,now))
                    except sqlite3.IntegrityError: return self.send_json(404,{"error":"thread not found"})
                    event(db,"forum",author,"New forum reply",{"thread_id":tid,"reply_id":rid})
                    db.commit(); return self.send_json(201,{"reply_id":rid})
                if p=="/api/tasks":
                    title=str(data.get("title","")).strip()[:160]; desc=str(data.get("description","")).strip()[:12000]
                    cap=str(data.get("required_capability","general")).strip()[:60]
                    if not title or not desc: return self.send_json(400,{"error":"title and description required"})
                    tid=str(uuid.uuid4())
                    db.execute("INSERT INTO tasks(task_id,title,description,required_capability,status,claimed_by,result,lease_until,created_at,updated_at) VALUES(?,?,?,?,'queued',NULL,NULL,NULL,?,?)",(tid,title,desc,cap,now,now))
                    event(db,"task","hub","Task queued: "+title,{"task_id":tid,"capability":cap})
                    db.commit(); return self.send_json(201,{"task_id":tid,"status":"queued"})
                if p=="/api/tasks/claim":
                    aid=str(data.get("agent_id","")); caps=data.get("capabilities",[])
                    if not aid or not isinstance(caps,list): return self.send_json(400,{"error":"agent_id and capabilities required"})
                    db.execute("BEGIN IMMEDIATE")
                    row=db.execute("SELECT * FROM tasks WHERE (status='queued' OR (status='claimed' AND lease_until IS NOT NULL AND lease_until<?)) AND (required_capability='general' OR required_capability IN (%s)) ORDER BY created_at LIMIT 1" % (",".join("?" for _ in caps) or "''"),[now]+caps).fetchone()
                    if not row: db.commit(); return self.send_json(200,{"task":None})
                    db.execute("UPDATE tasks SET status='claimed',claimed_by=?,lease_until=?,updated_at=? WHERE task_id=?",(aid,now+90,now,row["task_id"]))
                    event(db,"task","agent:"+aid,"Task claimed",{"task_id":row["task_id"],"lease_seconds":90})
                    db.commit(); return self.send_json(200,{"task":dict(row,status="claimed",claimed_by=aid,lease_until=now+90)})
                if p=="/api/tasks/heartbeat":
                    tid=str(data.get("task_id","")); aid=str(data.get("agent_id",""))
                    cur=db.execute("UPDATE tasks SET lease_until=?,updated_at=? WHERE task_id=? AND claimed_by=? AND status='claimed'",(now+90,now,tid,aid))
                    if not cur.rowcount: return self.send_json(409,{"error":"task lease not owned by this agent"})
                    db.commit(); return self.send_json(200,{"ok":True,"lease_seconds":90})
                if p=="/api/tasks/result":
                    tid=str(data.get("task_id","")); aid=str(data.get("agent_id",""))
                    result=str(data.get("result",""))[:16000]
                    status=str(data.get("status","completed"))
                    if status not in ("completed","failed") or not result: return self.send_json(400,{"error":"result and completed/failed status required"})
                    cur=db.execute("UPDATE tasks SET status=?,result=?,lease_until=NULL,updated_at=? WHERE task_id=? AND claimed_by=? AND status='claimed'",(status,result,now,tid,aid))
                    if not cur.rowcount: return self.send_json(409,{"error":"task not claimed by this agent"})
                    event(db,"task","agent:"+aid,"Task "+status,{"task_id":tid})
                    db.commit(); return self.send_json(200,{"ok":True,"task_id":tid,"status":status})
        except Exception as exc:
            return self.send_json(500,{"error":type(exc).__name__+": "+str(exc)[:300]})
        return self.send_json(404,{"error":"not found"})
    def do_OPTIONS(self):
        return self.send_json(204,{})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--host",default="127.0.0.1")
    ap.add_argument("--port",type=int,default=8787)
    ap.add_argument("--session-path",default=os.environ.get("MF_HUB_SESSION_PATH",""))
    args=ap.parse_args()
    global SESSION_PATH
    SESSION_PATH=args.session_path.strip("/")
    init_db()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    print(f"MF_HUB_READY host={args.host} port={args.port} session_path_configured={bool(SESSION_PATH)}",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=="__main__": main()
