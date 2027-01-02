#!/usr/bin/env python3
"""SQLite-backed worker registry and leased job queue for MatrixFlow's CPU agent pool.

Workers initiate outbound HTTPS requests to the controller. No inbound worker ports,
peer mesh, external queue broker, or third-party message service is required.
"""
from __future__ import annotations
import hashlib, json, re, secrets, sqlite3, time, uuid
from datetime import datetime, timezone
from pathlib import Path

WORKER_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")

def now() -> str:
    return datetime.now(timezone.utc).isoformat()

class WorkerPool:
    def __init__(self, database: str, lease_seconds: int = 90):
        self.database = database
        self.lease_seconds = max(30, min(int(lease_seconds), 600))
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS pool_workers(
              worker_id TEXT PRIMARY KEY, role TEXT NOT NULL, model TEXT NOT NULL,
              status TEXT NOT NULL, last_seen REAL NOT NULL, current_job TEXT,
              registered_at TEXT NOT NULL, auth_token_hash TEXT
            );
            CREATE TABLE IF NOT EXISTS pool_jobs(
              job_id TEXT PRIMARY KEY, worker_id TEXT, prompt TEXT NOT NULL,
              status TEXT NOT NULL, response TEXT NOT NULL DEFAULT '', error TEXT,
              created_at TEXT NOT NULL, started_at TEXT, updated_at TEXT NOT NULL,
              completed_at TEXT, lease_until REAL, metrics_json TEXT, context_json TEXT
            );
            CREATE INDEX IF NOT EXISTS ix_pool_jobs_queue ON pool_jobs(status,created_at);
            CREATE TABLE IF NOT EXISTS pool_chunks(
              id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
              content TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_pool_chunks_job ON pool_chunks(job_id,id);
            """)
            worker_columns={r["name"] for r in db.execute("PRAGMA table_info(pool_workers)").fetchall()}
            if "auth_token_hash" not in worker_columns:
                db.execute("ALTER TABLE pool_workers ADD COLUMN auth_token_hash TEXT")
            columns={r["name"] for r in db.execute("PRAGMA table_info(pool_jobs)").fetchall()}
            if "metrics_json" not in columns:
                db.execute("ALTER TABLE pool_jobs ADD COLUMN metrics_json TEXT")
            if "context_json" not in columns:
                db.execute("ALTER TABLE pool_jobs ADD COLUMN context_json TEXT")

    def connect(self):
        db=sqlite3.connect(self.database, timeout=20)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA busy_timeout=20000")
        return db

    @staticmethod
    def valid_worker(worker_id: str) -> str:
        if not isinstance(worker_id,str) or not WORKER_ID.fullmatch(worker_id):
            raise ValueError("invalid worker_id")
        return worker_id

    def register(self, worker_id: str, role: str, model: str) -> dict:
        worker_id=self.valid_worker(worker_id)
        if not isinstance(role,str) or not isinstance(model,str):
            raise ValueError("role and model must be strings")
        role=role[:100].strip() or "specialist"
        model=model[:120].strip() or "unknown"
        session_token=secrets.token_urlsafe(36)
        token_hash=hashlib.sha256(session_token.encode()).hexdigest()
        with self.connect() as db:
            db.execute("""INSERT INTO pool_workers(worker_id,role,model,status,last_seen,current_job,registered_at,auth_token_hash)
              VALUES(?,?,?,'online',?,NULL,?,?)
              ON CONFLICT(worker_id) DO UPDATE SET role=excluded.role,model=excluded.model,
              status='online',last_seen=excluded.last_seen,auth_token_hash=excluded.auth_token_hash""",
              (worker_id,role,model,time.time(),now(),token_hash))
        return {"worker_id":worker_id,"role":role,"model":model,"status":"online",
                "session_token":session_token}

    def authenticate_token(self, token: str) -> str | None:
        if not isinstance(token,str) or len(token)<32:
            return None
        digest=hashlib.sha256(token.encode()).hexdigest()
        with self.connect() as db:
            row=db.execute("SELECT worker_id FROM pool_workers WHERE auth_token_hash=?",(digest,)).fetchone()
        return row["worker_id"] if row else None

    def heartbeat(self, worker_id: str, job_id: str | None = None) -> bool:
        worker_id=self.valid_worker(worker_id)
        with self.connect() as db:
            if job_id:
                cur=db.execute("""UPDATE pool_jobs SET lease_until=?,updated_at=?
                  WHERE job_id=? AND worker_id=? AND status='running'""",
                  (time.time()+self.lease_seconds,now(),job_id,worker_id))
                if cur.rowcount != 1: return False
                db.execute("UPDATE pool_workers SET status='busy',last_seen=? WHERE worker_id=?",
                           (time.time(),worker_id))
                return True
            cur=db.execute("UPDATE pool_workers SET status='online',last_seen=? WHERE worker_id=?",
                           (time.time(),worker_id))
            return cur.rowcount==1

    def list_workers(self) -> list[dict]:
        cutoff=time.time()-45
        with self.connect() as db:
            rows=db.execute("""SELECT w.*,j.status AS job_status FROM pool_workers w
              LEFT JOIN pool_jobs j ON j.job_id=w.current_job ORDER BY w.worker_id""").fetchall()
        return [{"worker_id":r["worker_id"],"role":r["role"],"model":r["model"],
                 "status":"online" if r["last_seen"]>=cutoff else "offline",
                 "current_job":r["current_job"],"job_status":r["job_status"],
                 "last_seen_seconds":max(0,int(time.time()-r["last_seen"]))} for r in rows]

    def create_job(self, prompt: str, worker_id: str | None = None,
                   history: list[dict] | None = None) -> dict:
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>6000:
            raise ValueError("prompt must contain 1 to 6000 characters")
        history=history or []
        if not isinstance(history,list) or len(history)>8:
            raise ValueError("history must contain at most 8 messages")
        safe_history=[]; total=0
        for item in history:
            if not isinstance(item,dict) or item.get("role") not in ("user","assistant"):
                raise ValueError("history messages must have user or assistant role")
            text=item.get("content")
            if not isinstance(text,str) or not text or len(text)>3000:
                raise ValueError("history message content must contain 1 to 3000 characters")
            total+=len(text)
            if total>8000: raise ValueError("conversation history exceeds 8000 characters")
            safe_history.append({"role":item["role"],"content":text})
        context_json=json.dumps(safe_history,ensure_ascii=False)
        job_id=uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if worker_id:
                worker_id=self.valid_worker(worker_id)
                row=db.execute("SELECT last_seen FROM pool_workers WHERE worker_id=?",(worker_id,)).fetchone()
                if not row or row["last_seen"] < time.time()-45:
                    raise ValueError("selected worker is not online")
            else:
                row=db.execute("""SELECT worker_id FROM pool_workers
                  WHERE last_seen>=? ORDER BY CASE WHEN current_job IS NULL THEN 0 ELSE 1 END,last_seen DESC LIMIT 1""",
                  (time.time()-45,)).fetchone()
                if not row: raise ValueError("no online workers")
                worker_id=row["worker_id"]
            db.execute("""INSERT INTO pool_jobs(job_id,worker_id,prompt,status,created_at,updated_at,context_json)
              VALUES(?,?,?,'queued',?,?,?)""",(job_id,worker_id,prompt,now(),now(),context_json))
        return {"job_id":job_id,"worker_id":worker_id,"status":"queued"}

    def claim(self, worker_id: str) -> dict | None:
        worker_id=self.valid_worker(worker_id)
        t=time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            worker=db.execute("SELECT worker_id FROM pool_workers WHERE worker_id=?",(worker_id,)).fetchone()
            if not worker: db.rollback(); return None
            # A lost worker's lease is returned to the queue; attempts are bounded by controller policy.
            expired=db.execute("SELECT job_id,worker_id FROM pool_jobs WHERE status='running' AND lease_until<?",(t,)).fetchall()
            db.execute("""UPDATE pool_jobs SET status='queued',worker_id=NULL,lease_until=NULL,updated_at=?
              WHERE status='running' AND lease_until<?""",(now(),t))
            for item in expired:
                db.execute("UPDATE pool_workers SET status='online',current_job=NULL WHERE worker_id=? AND current_job=?",
                           (item["worker_id"],item["job_id"]))
            # Jobs queued for a worker that vanished before claiming are also made available.
            stale=db.execute("SELECT worker_id FROM pool_workers WHERE last_seen<?",(t-45,)).fetchall()
            for item in stale:
                db.execute("UPDATE pool_jobs SET worker_id=NULL,updated_at=? WHERE status='queued' AND worker_id=?",
                           (now(),item["worker_id"]))
            row=db.execute("""SELECT * FROM pool_jobs WHERE status='queued' AND (worker_id=? OR worker_id IS NULL)
              ORDER BY created_at LIMIT 1""",(worker_id,)).fetchone()
            if not row:
                db.execute("UPDATE pool_workers SET last_seen=?,status='online' WHERE worker_id=?",(t,worker_id))
                db.commit(); return None
            lease=t+self.lease_seconds
            db.execute("UPDATE pool_jobs SET worker_id=? WHERE job_id=?",(worker_id,row["job_id"]))
            db.execute("""UPDATE pool_jobs SET status='running',started_at=COALESCE(started_at,?),
              updated_at=?,lease_until=? WHERE job_id=?""",(now(),now(),lease,row["job_id"]))
            db.execute("UPDATE pool_workers SET last_seen=?,status='busy',current_job=? WHERE worker_id=?",
                       (t,row["job_id"],worker_id))
            db.commit()
        try: history=json.loads(row["context_json"]) if row["context_json"] else []
        except (ValueError,TypeError): history=[]
        return {"job_id":row["job_id"],"worker_id":worker_id,"prompt":row["prompt"],
                "history":history,"status":"running","lease_seconds":self.lease_seconds}

    def _owned_running(self, db, worker_id: str, job_id: str):
        row=db.execute("SELECT * FROM pool_jobs WHERE job_id=? AND worker_id=? AND status='running'",
                       (job_id,worker_id)).fetchone()
        if not row: raise ValueError("job is not leased to this worker")
        return row

    def append_chunk(self, worker_id: str, job_id: str, content: str) -> dict:
        worker_id=self.valid_worker(worker_id)
        if not isinstance(content,str) or not content or len(content)>12000:
            raise ValueError("chunk must contain 1 to 12000 characters")
        with self.connect() as db:
            row=self._owned_running(db,worker_id,job_id)
            if len(row["response"])+len(content)>180000:
                raise ValueError("response size limit exceeded")
            db.execute("INSERT INTO pool_chunks(job_id,content,created_at) VALUES(?,?,?)",
                       (job_id,content,now()))
            db.execute("UPDATE pool_jobs SET response=response||?,updated_at=?,lease_until=? WHERE job_id=?",
                       (content,now(),time.time()+self.lease_seconds,job_id))
            db.execute("UPDATE pool_workers SET last_seen=?,status='busy' WHERE worker_id=?",
                       (time.time(),worker_id))
            count=db.execute("SELECT COUNT(*) AS n FROM pool_chunks WHERE job_id=?",(job_id,)).fetchone()["n"]
        return {"job_id":job_id,"chunk_count":count}

    def complete(self, worker_id: str, job_id: str, error: str | None = None,
                 metrics: dict | None = None) -> dict:
        worker_id=self.valid_worker(worker_id)
        if metrics is not None and not isinstance(metrics,dict):
            raise ValueError("metrics must be an object")
        metrics_json=json.dumps(metrics,ensure_ascii=False) if metrics is not None else None
        if metrics_json and len(metrics_json)>8000: raise ValueError("metrics too large")
        with self.connect() as db:
            self._owned_running(db,worker_id,job_id)
            status="failed" if error else "complete"
            db.execute("""UPDATE pool_jobs SET status=?,error=?,metrics_json=?,updated_at=?,completed_at=?,lease_until=NULL
              WHERE job_id=?""",(status,str(error)[:1200] if error else None,metrics_json,now(),now(),job_id))
            db.execute("UPDATE pool_workers SET status='online',current_job=NULL,last_seen=? WHERE worker_id=?",
                       (time.time(),worker_id))
            row=db.execute("SELECT response FROM pool_jobs WHERE job_id=?",(job_id,)).fetchone()
        return {"job_id":job_id,"status":status,"response":row["response"],"error":error}

    def get_job(self, job_id: str, after_chunk: int = 0) -> dict | None:
        with self.connect() as db:
            row=db.execute("SELECT * FROM pool_jobs WHERE job_id=?",(job_id,)).fetchone()
            if not row:return None
            chunks=db.execute("SELECT id,content FROM pool_chunks WHERE job_id=? AND id>? ORDER BY id",
                              (job_id,max(0,int(after_chunk)))).fetchall()
        try: metrics=json.loads(row["metrics_json"]) if row["metrics_json"] else None
        except (ValueError,TypeError): metrics=None
        return {"job_id":row["job_id"],"worker_id":row["worker_id"],"status":row["status"],
                "response":row["response"],"error":row["error"],"metrics":metrics,"chunks":[dict(x) for x in chunks],
                "created_at":row["created_at"],"updated_at":row["updated_at"]}
