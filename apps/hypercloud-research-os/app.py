import os, json, sqlite3, time, uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

DB_PATH = os.getenv("DB_PATH", "./data/research_os.db")
os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
app = FastAPI(title="HyperCloud Research OS", version="0.1.0")

@contextmanager
def db():
    c = sqlite3.connect(DB_PATH, timeout=20)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()

def require_worker_auth(token):
    expected = os.getenv('WORKER_TOKEN')
    if expected and token != expected:
        raise HTTPException(401, 'invalid worker token')

def now():
    return datetime.now(timezone.utc).isoformat()

def init():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, title TEXT NOT NULL, objective TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'researcher', priority INTEGER NOT NULL DEFAULT 5, status TEXT NOT NULL DEFAULT 'queued', worker_id TEXT, lease_until REAL, attempts INTEGER NOT NULL DEFAULT 0, result TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY, name TEXT NOT NULL, architecture TEXT, capabilities TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'online', last_seen REAL NOT NULL, current_task TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL);
        """)
        count = c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        if count == 0:
            for title, objective, role in [
                ("Qualify the research agent harness", "Compare CPU-only model and agent combinations. Require real file edits and independently passing tests.", "experimenter"),
                ("Map HyperCloud recovery requirements", "Specify heartbeat, leases, checkpointing, retry policy and controller failover with failure-injection tests.", "architect"),
                ("Establish MatrixFlow research backlog", "Identify reproducible CPU-first experiments for FP4 fabrics, tensor networks and cache-local execution.", "researcher")]:
                c.execute("INSERT INTO tasks(id,title,objective,role,created_at,updated_at) VALUES(?,?,?,?,?,?)",(str(uuid.uuid4()),title,objective,role,now(),now()))
        c.execute("INSERT INTO events(kind,message,created_at) VALUES(?,?,?)",("system","Research OS initialized; demo mode enabled.",now()))
init()

class TaskIn(BaseModel):
    title: str = Field(min_length=3,max_length=160)
    objective: str = Field(min_length=5,max_length=4000)
    role: str = Field(default="researcher",max_length=40)
    priority: int = Field(default=5,ge=1,le=10)
class WorkerIn(BaseModel):
    id: str = Field(min_length=2,max_length=100)
    name: str = Field(min_length=2,max_length=100)
    architecture: str = Field(default="unknown",max_length=80)
    capabilities: list[str] = []
class CompleteIn(BaseModel):
    worker_id: str
    result: str = Field(max_length=12000)
    success: bool = True

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(PAGE)

@app.get("/api/health")
def health():
    with db() as c: c.execute("SELECT 1")
    return {"ok":True,"service":"HyperCloud Research OS","version":"0.1.0","mode":"public-test-no-login","time":now()}

@app.get("/api/state")
def state():
    with db() as c:
        tasks=[dict(x) for x in c.execute("SELECT * FROM tasks ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END, priority ASC, created_at DESC LIMIT 100")]
        workers=[dict(x) for x in c.execute("SELECT * FROM workers ORDER BY last_seen DESC")]
        events=[dict(x) for x in c.execute("SELECT * FROM events ORDER BY id DESC LIMIT 30")]
    for w in workers: w["capabilities"]=json.loads(w["capabilities"])
    return {"tasks":tasks,"workers":workers,"events":events,"counts":{"queued":sum(t["status"]=="queued" for t in tasks),"running":sum(t["status"]=="running" for t in tasks),"completed":sum(t["status"]=="completed" for t in tasks),"failed":sum(t["status"]=="failed" for t in tasks)}}

@app.post("/api/tasks")
def create_task(x:TaskIn):
    ident=str(uuid.uuid4()); stamp=now()
    with db() as c:
        c.execute("INSERT INTO tasks(id,title,objective,role,priority,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",(ident,x.title,x.objective,x.role,x.priority,stamp,stamp))
        c.execute("INSERT INTO events(kind,message,created_at) VALUES(?,?,?)",("task",f"Task queued: {x.title}",stamp))
    return {"id":ident,"status":"queued"}

@app.post("/api/workers/register")
def register_worker(x:WorkerIn, token: str | None = Header(default=None, alias='X-Worker-Token')):
    require_worker_auth(token)
    with db() as c:
        c.execute("""INSERT INTO workers(id,name,architecture,capabilities,status,last_seen) VALUES(?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET name=excluded.name,architecture=excluded.architecture,capabilities=excluded.capabilities,status='online',last_seen=excluded.last_seen""",(x.id,x.name,x.architecture,json.dumps(x.capabilities),"online",time.time()))
        c.execute("INSERT INTO events(kind,message,created_at) VALUES(?,?,?)",("worker",f"Worker registered: {x.name} ({x.architecture})",now()))
    return {"ok":True,"worker_id":x.id}

@app.post("/api/workers/{worker_id}/heartbeat")
def heartbeat(worker_id:str, token: str | None = Header(default=None, alias='X-Worker-Token')):
    require_worker_auth(token)
    with db() as c:
        stamp=time.time()
        cur=c.execute("UPDATE workers SET last_seen=?,status=CASE WHEN current_task IS NULL THEN 'online' ELSE 'busy' END WHERE id=?",(stamp,worker_id))
        c.execute("UPDATE tasks SET lease_until=?,updated_at=? WHERE id=(SELECT current_task FROM workers WHERE id=?) AND status='running' AND worker_id=?",(stamp+180,now(),worker_id,worker_id))
        if cur.rowcount==0: raise HTTPException(404,"worker not registered")
    return {"ok":True}

@app.post("/api/workers/{worker_id}/claim")
def claim(worker_id:str, token: str | None = Header(default=None, alias='X-Worker-Token')):
    require_worker_auth(token)
    stamp=time.time()
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        w=c.execute("SELECT * FROM workers WHERE id=?",(worker_id,)).fetchone()
        if not w: raise HTTPException(404,"worker not registered")
        c.execute("UPDATE tasks SET status='queued',worker_id=NULL,lease_until=NULL,updated_at=? WHERE status='running' AND lease_until<?",(now(),stamp))
        task=c.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY priority ASC,created_at ASC LIMIT 1").fetchone()
        if not task: return {"task":None}
        lease=stamp+180
        c.execute("UPDATE tasks SET status='running',worker_id=?,lease_until=?,attempts=attempts+1,updated_at=? WHERE id=? AND status='queued'",(worker_id,lease,now(),task["id"]))
        c.execute("UPDATE workers SET current_task=?,last_seen=?,status='busy' WHERE id=?",(task["id"],stamp,worker_id))
        c.execute("INSERT INTO events(kind,message,created_at) VALUES(?,?,?)",("dispatch",f"{worker_id} claimed {task['title']}",now()))
        return {"task":dict(c.execute("SELECT * FROM tasks WHERE id=?",(task["id"],)).fetchone())}

@app.post("/api/tasks/{task_id}/complete")
def complete(task_id:str,x:CompleteIn, token: str | None = Header(default=None, alias='X-Worker-Token')):
    require_worker_auth(token)
    with db() as c:
        t=c.execute("SELECT * FROM tasks WHERE id=?",(task_id,)).fetchone()
        if not t: raise HTTPException(404,"task not found")
        if t["worker_id"]!=x.worker_id or t["status"]!="running": raise HTTPException(409,"worker does not hold this task lease")
        status="completed" if x.success else "failed"
        c.execute("UPDATE tasks SET status=?,result=?,lease_until=NULL,updated_at=? WHERE id=?",(status,x.result,now(),task_id))
        c.execute("UPDATE workers SET current_task=NULL,status='online',last_seen=? WHERE id=?",(time.time(),x.worker_id))
        c.execute("INSERT INTO events(kind,message,created_at) VALUES(?,?,?)",("result",f"{status}: {t['title']}",now()))
    return {"ok":True,"status":status}

@app.get("/api/ready")
def ready(): return {"ready":True}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HyperCloud Research OS</title><style>
:root{color-scheme:dark;--bg:#090d16;--panel:#111a29;--line:#25344a;--muted:#91a3ba;--text:#eaf1fa;--blue:#65a8ff;--green:#50d6a0;--amber:#f2bd65}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 70% -20%,#1d3658 0,transparent 45%),var(--bg);color:var(--text);font:14px Inter,system-ui,Arial}.wrap{max-width:1400px;margin:auto;padding:26px}.top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}.brand{display:flex;gap:12px;align-items:center}.logo{width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,#4f9bff,#8b70ef);display:grid;place-items:center;font-size:22px}.muted{color:var(--muted)}.pill{border:1px solid #6c5730;background:#302817;color:#f5cc7b;border-radius:20px;padding:7px 11px;font-size:11px;letter-spacing:.06em}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin:25px 0}.panel,.metric{background:linear-gradient(145deg,#141f30,#101725);border:1px solid var(--line);border-radius:15px;padding:17px}.metric span{color:var(--muted);font-size:12px}.metric strong{display:block;font-size:29px;margin-top:8px}.layout{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(290px,1fr);gap:14px}.panel h2{font-size:15px;margin:0 0 14px}.task{border-top:1px solid var(--line);padding:13px 0;display:flex;justify-content:space-between;gap:12px}.task:first-of-type{border:0}.task strong{display:block;font-size:13px}.task small{display:block;color:var(--muted);margin-top:5px;line-height:1.5}.tag{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--blue);white-space:nowrap}.event{border-top:1px solid var(--line);padding:10px 0;color:#c2cee0;font-size:12px}.event small{color:var(--muted);display:block;margin-top:4px}.btn{background:#347de0;border:0;border-radius:9px;padding:10px 14px;color:white;font-weight:650;cursor:pointer}.btn.secondary{background:#202e42;border:1px solid #34445d}.toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.form{display:grid;grid-template-columns:1fr 130px;gap:8px;margin-top:12px}.form input,.form textarea,.form select{background:#0b1320;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px;font:inherit;min-width:0}.form textarea{grid-column:1/-1;min-height:70px;resize:vertical}.form button{grid-column:1/-1}.wide{grid-column:1/-1}.empty{color:var(--muted);padding:20px 0}.foot{color:#6e8097;font-size:11px;margin:22px 0}.worker{padding:11px;border:1px solid var(--line);border-radius:10px;margin-top:9px}.result{display:block;margin-top:9px;padding:10px;border:1px solid var(--line);border-radius:8px;background:#0b1320;max-height:260px;overflow:auto}.result summary{cursor:pointer;color:var(--blue);font-size:12px}.result pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,monospace;margin:8px 0 0}.dot{display:inline-block;width:7px;height:7px;background:var(--green);border-radius:50%;margin-right:7px}@media(max-width:800px){.grid{grid-template-columns:repeat(2,1fr)}.layout{grid-template-columns:1fr}.wrap{padding:16px}}@media(max-width:430px){.grid{grid-template-columns:1fr 1fr}.metric strong{font-size:24px}}</style></head><body><div class="wrap"><header class="top"><div class="brand"><div class="logo">⌘</div><div><div style="font-weight:750;font-size:19px">HyperCloud Research OS</div><div class="muted" style="font-size:12px">Autonomous research laboratory · control plane preview</div></div></div><div class="toolbar"><span class="pill">PUBLIC TEST · NO LOGIN</span><button class="btn secondary" onclick="refresh()">↻ Refresh</button></div></header>
<div class="grid"><div class="metric"><span>Queued tasks</span><strong id="queued">—</strong></div><div class="metric"><span>Running tasks</span><strong id="running">—</strong></div><div class="metric"><span>Completed</span><strong id="completed">—</strong></div><div class="metric"><span>Registered workers</span><strong id="workers">—</strong></div></div>
<div class="layout"><section class="panel"><div class="top"><h2>Research task queue</h2><span class="muted" id="updated">Connecting…</span></div><div id="tasks"></div><h2 style="margin-top:20px">Create research task</h2><form class="form" id="taskform"><input id="title" placeholder="Task title" required maxlength="160"><select id="role"><option>researcher</option><option>architect</option><option>programmer</option><option>experimenter</option><option>reviewer</option><option>model-researcher</option></select><textarea id="objective" placeholder="Describe the research objective and expected evidence…" required maxlength="4000"></textarea><button class="btn">＋ Queue task</button></form></section>
<aside><section class="panel"><h2>Worker pool</h2><div class="muted" style="font-size:12px">HyperCloud and GitHub runner registrations will appear here.</div><div id="workerlist" class="empty">No external workers connected yet.</div></section><section class="panel" style="margin-top:14px"><h2>System activity</h2><div id="events"></div></section></aside></div>
<div class="foot">Demo control plane · Public access is enabled for testing. Do not enter secrets or confidential research. Task submission is enabled; arbitrary shell execution, repository writes and deployment controls are deliberately not exposed. Worker API: /docs · Health: /api/health</div></div>
<script>
async function refresh(){try{let r=await fetch('/api/state');let d=await r.json();for(let k of ['queued','running','completed'])document.getElementById(k).textContent=d.counts[k];document.getElementById('workers').textContent=d.workers.length;document.getElementById('updated').textContent='Updated '+new Date().toLocaleTimeString();document.getElementById('tasks').innerHTML=d.tasks.map(t=>'<div class="task"><div><strong>'+esc(t.title)+'</strong><small>'+esc(t.objective)+'</small><small>'+esc(t.role)+' · '+t.attempts+' attempts</small>'+(t.result?'<details class="result"><summary>View worker result</summary><pre>'+esc(t.result)+'</pre></details>':'')+'</div><span class="tag">'+esc(t.status)+'</span></div>').join('')||'<div class="empty">No tasks queued.</div>';document.getElementById('workerlist').innerHTML=d.workers.map(w=>'<div class="worker"><strong><span class="dot"></span>'+esc(w.name)+'</strong><div class="muted">'+esc(w.architecture)+' · '+esc(w.status)+'</div></div>').join('')||'No external workers connected yet.';document.getElementById('events').innerHTML=d.events.map(e=>'<div class="event">'+esc(e.message)+'<small>'+new Date(e.created_at).toLocaleString()+'</small></div>').join('')||'<div class="empty">No activity yet.</div>'}catch(e){document.getElementById('updated').textContent='API unavailable'}}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
document.getElementById('taskform').addEventListener('submit',async e=>{e.preventDefault();let b=e.target.querySelector('button');b.disabled=true;try{let r=await fetch('/api/tasks',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:document.getElementById('title').value,objective:document.getElementById('objective').value,role:document.getElementById('role').value})});if(!r.ok)throw Error(await r.text());e.target.reset();await refresh()}catch(x){alert('Could not queue task: '+x.message)}finally{b.disabled=false}});
refresh();setInterval(refresh,7000);
</script></body></html>"""
