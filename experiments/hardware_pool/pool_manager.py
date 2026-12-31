#!/usr/bin/env python3
"""Durable SQLite-backed MatrixFlow hardware-pool registry and task lease manager.

This is the control-plane state machine. Transport adapters must call these
methods only after authenticating a worker on the existing MatrixFlow fabric.
No network listener, shell execution, or host mutation is provided here.
"""
from __future__ import annotations
import argparse, json, os, secrets, sqlite3, time
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS workers (
 worker_id TEXT PRIMARY KEY, status TEXT NOT NULL, role TEXT NOT NULL,
 architecture TEXT NOT NULL, capabilities_json TEXT NOT NULL,
 inventory_json TEXT NOT NULL, last_seen REAL NOT NULL,
 registered_at REAL NOT NULL, promoted_at REAL
);
CREATE TABLE IF NOT EXISTS tasks (
 task_id TEXT PRIMARY KEY, capability TEXT NOT NULL, payload_json TEXT NOT NULL,
 requirements_json TEXT NOT NULL, status TEXT NOT NULL,
 worker_id TEXT, lease_token TEXT, lease_until REAL,
 attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
 result_json TEXT, error TEXT, created_at REAL NOT NULL,
 updated_at REAL NOT NULL, completed_at REAL
);
CREATE INDEX IF NOT EXISTS tasks_ready ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS tasks_worker ON tasks(worker_id, status);
CREATE TABLE IF NOT EXISTS events (
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL,
 event TEXT NOT NULL, worker_id TEXT, task_id TEXT, detail_json TEXT NOT NULL
);
"""

def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))

def _object(raw: str) -> dict:
    value=json.loads(raw)
    if not isinstance(value,dict): raise ValueError("expected JSON object")
    return value

class HardwarePool:
    def __init__(self, database: str|Path, active_capacity: int=4,
                 standby_capacity: int=4, heartbeat_timeout: float=45.0,
                 lease_seconds: float=60.0,
                 preferred_active_architecture: str|None=None):
        if active_capacity<1 or standby_capacity<0:
            raise ValueError("active capacity must be positive and standby non-negative")
        if heartbeat_timeout<=0 or lease_seconds<=0:
            raise ValueError("timeouts must be positive")
        self.database=str(database)
        self.active_capacity=active_capacity
        self.standby_capacity=standby_capacity
        self.heartbeat_timeout=heartbeat_timeout
        self.lease_seconds=lease_seconds
        if preferred_active_architecture is not None and (
            not isinstance(preferred_active_architecture,str) or not preferred_active_architecture
        ):
            raise ValueError("preferred active architecture must be a non-empty string or None")
        # Optional admission policy: keep a chosen architecture in active
        # slots while other architectures fill standby capacity. Promotion
        # after an active failure remains architecture-agnostic.
        self.preferred_active_architecture=preferred_active_architecture
        Path(self.database).parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db: db.executescript(SCHEMA)

    def _connect(self):
        db=sqlite3.connect(self.database,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        return db

    def _event(self,db,event,worker_id=None,task_id=None,detail=None,now=None):
        db.execute("INSERT INTO events(at,event,worker_id,task_id,detail_json) VALUES(?,?,?,?,?)",
          (now or time.time(),event,worker_id,task_id,_json(detail or {})))

    def _promote(self,db,now):
        db.execute("UPDATE workers SET status='offline' WHERE status='online' AND last_seen<?",
                   (now-self.heartbeat_timeout,))
        active=db.execute("SELECT COUNT(*) FROM workers WHERE status='online' AND role='active'").fetchone()[0]
        slots=max(0,self.active_capacity-active)
        if self.preferred_active_architecture is None:
            candidates=db.execute("""SELECT worker_id FROM workers
              WHERE status='online' AND role='standby'
              ORDER BY last_seen DESC, registered_at ASC LIMIT ?""",(slots,)).fetchall()
        else:
            # During initial formation, do not promote a standby merely because
            # the preferred architecture has not joined yet. Once a preferred
            # active node actually goes offline, any compatible standby may
            # fill that failed slot (ARM promotion is the intended failover).
            failed_preferred=db.execute("""SELECT COUNT(*) FROM workers
              WHERE architecture=? AND role='active' AND status='offline'""",
              (self.preferred_active_architecture,)).fetchone()[0]
            if failed_preferred:
                candidates=db.execute("""SELECT worker_id FROM workers
                  WHERE status='online' AND role='standby'
                  ORDER BY CASE WHEN architecture=? THEN 0 ELSE 1 END,
                           last_seen DESC, registered_at ASC LIMIT ?""",
                  (self.preferred_active_architecture,slots)).fetchall()
            else:
                candidates=db.execute("""SELECT worker_id FROM workers
                  WHERE status='online' AND role='standby' AND architecture=?
                  ORDER BY last_seen DESC, registered_at ASC LIMIT ?""",
                  (self.preferred_active_architecture,slots)).fetchall()
        for row in candidates:
            wid=row["worker_id"]
            db.execute("UPDATE workers SET role='active',promoted_at=? WHERE worker_id=?",(now,wid))
            self._event(db,"standby_promoted",wid,detail={"reason":"active_capacity_available"},now=now)
        # A disconnected worker's lease is immediately eligible for recovery.
        expired=db.execute("""SELECT task_id,worker_id FROM tasks
          WHERE status='leased' AND (lease_until<? OR worker_id IN
          (SELECT worker_id FROM workers WHERE status='offline'))""",(now,)).fetchall()
        for row in expired:
            db.execute("""UPDATE tasks SET status=CASE WHEN attempts<max_attempts THEN 'queued' ELSE 'failed' END,
              worker_id=NULL,lease_token=NULL,lease_until=NULL,error='worker heartbeat lost or lease expired',
              updated_at=? WHERE task_id=?""",(now,row["task_id"]))
            self._event(db,"lease_recovered",row["worker_id"],row["task_id"],now=now)

    def register(self,worker_id: str, inventory: dict, capabilities: list[str], now: float|None=None):
        now=now or time.time()
        if not isinstance(worker_id,str) or not worker_id or len(worker_id)>128:
            raise ValueError("worker_id must contain 1..128 characters")
        if not isinstance(inventory,dict) or not isinstance(capabilities,list) or not capabilities:
            raise ValueError("inventory and non-empty capabilities are required")
        if any(not isinstance(x,str) or not x or len(x)>96 for x in capabilities):
            raise ValueError("invalid capability list")
        arch=str(inventory.get("cpu",{}).get("architecture","unknown"))
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            existing=db.execute("SELECT role,promoted_at FROM workers WHERE worker_id=?",(worker_id,)).fetchone()
            if existing:
                role=existing["role"]
                online_active=db.execute("SELECT COUNT(*) FROM workers WHERE status='online' AND role='active'").fetchone()[0]
                if role=="active" and online_active>=self.active_capacity:
                    role="standby"
                db.execute("""UPDATE workers SET status='online',role=?,architecture=?,capabilities_json=?,
                  inventory_json=?,last_seen=? WHERE worker_id=?""",
                  (role,arch,_json(sorted(set(capabilities))),_json(inventory),now,worker_id))
                event="worker_reconnected"
            else:
                active=db.execute("SELECT COUNT(*) FROM workers WHERE status='online' AND role='active'").fetchone()[0]
                standby=db.execute("SELECT COUNT(*) FROM workers WHERE status='online' AND role='standby'").fetchone()[0]
                prefer_active = (
                    self.preferred_active_architecture is None or
                    arch == self.preferred_active_architecture
                )
                if prefer_active and active<self.active_capacity:
                    role="active"
                elif standby<self.standby_capacity:
                    role="standby"
                elif active<self.active_capacity and self.preferred_active_architecture is None:
                    role="active"
                else:
                    raise RuntimeError("hardware pool is at active and standby capacity")
                db.execute("""INSERT INTO workers VALUES(?,?,?,?,?,?,?,?,NULL)""",
                  (worker_id,"online",role,arch,_json(sorted(set(capabilities))),_json(inventory),now,now))
                event="worker_registered"
            self._event(db,event,worker_id,detail={"role":role,"architecture":arch},now=now)
            db.commit()
        return self.worker(worker_id)

    def heartbeat(self,worker_id: str, now: float|None=None):
        now=now or time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            cur=db.execute("UPDATE workers SET status='online',last_seen=? WHERE worker_id=?",
                           (now,worker_id))
            if not cur.rowcount: db.rollback(); raise KeyError("worker is not registered")
            self._event(db,"heartbeat",worker_id,now=now); db.commit()
        return self.worker(worker_id)

    def worker(self,worker_id: str):
        with self._connect() as db:
            row=db.execute("SELECT * FROM workers WHERE worker_id=?",(worker_id,)).fetchone()
        if not row: raise KeyError(worker_id)
        return self._worker_dict(row)

    @staticmethod
    def _worker_dict(row):
        return {"worker_id":row["worker_id"],"status":row["status"],"role":row["role"],
          "architecture":row["architecture"],"capabilities":json.loads(row["capabilities_json"]),
          "inventory":json.loads(row["inventory_json"]),"last_seen":row["last_seen"],
          "registered_at":row["registered_at"],"promoted_at":row["promoted_at"]}

    def submit(self,task_id: str,capability: str,payload: dict,requirements: dict|None=None,
               max_attempts: int=3,now: float|None=None):
        now=now or time.time()
        if not isinstance(task_id,str) or not task_id or len(task_id)>128: raise ValueError("invalid task_id")
        if not isinstance(capability,str) or not capability or len(capability)>96: raise ValueError("invalid capability")
        if not isinstance(payload,dict) or len(_json(payload).encode())>65536: raise ValueError("payload must be a JSON object up to 64 KiB")
        if type(max_attempts) is not int or not 1<=max_attempts<=20: raise ValueError("max_attempts must be 1..20")
        req=requirements or {}
        if not isinstance(req,dict): raise ValueError("requirements must be an object")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("""INSERT INTO tasks(task_id,capability,payload_json,requirements_json,status,
                  attempts,max_attempts,created_at,updated_at) VALUES(?,?,?,?,'queued',0,?,?,?)""",
                  (task_id,capability,_json(payload),_json(req),max_attempts,now,now))
            except sqlite3.IntegrityError as exc: db.rollback(); raise ValueError("duplicate task_id") from exc
            self._event(db,"task_submitted",task_id=task_id,detail={"capability":capability},now=now)
            db.commit()
        return self.task(task_id)

    def claim(self,worker_id: str,now: float|None=None):
        now=now or time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            worker=db.execute("SELECT * FROM workers WHERE worker_id=?",(worker_id,)).fetchone()
            if not worker or worker["status"]!="online" or worker["role"]!="active":
                db.rollback(); return None
            caps=set(json.loads(worker["capabilities_json"]))
            inventory=json.loads(worker["inventory_json"])
            rows=db.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY created_at,task_id").fetchall()
            chosen=None
            for row in rows:
                req=json.loads(row["requirements_json"])
                if row["capability"] not in caps: continue
                # Initial worker affinity applies only to the first lease. After
                # failure, any compatible active worker may recover the task.
                if row["attempts"]==0 and req.get("initial_worker_id") and req["initial_worker_id"]!=worker_id: continue
                if row["attempts"]>0 and req.get("recovery_only_promoted") and worker["promoted_at"] is None: continue
                if req.get("architecture") and req["architecture"]!=worker["architecture"]: continue
                min_l3=int(req.get("min_l3_cache_bytes",0))
                caches=inventory.get("cpu",{}).get("cache",[])
                l3=max([int(c.get("size_bytes",0)) for c in caches if str(c.get("level"))=="3"],default=0)
                if l3<min_l3: continue
                chosen=row; break
            if chosen is None: db.commit(); return None
            token=secrets.token_urlsafe(32); until=now+self.lease_seconds
            db.execute("""UPDATE tasks SET status='leased',worker_id=?,lease_token=?,lease_until=?,
              attempts=attempts+1,updated_at=? WHERE task_id=? AND status='queued'""",
              (worker_id,token,until,now,chosen["task_id"]))
            self._event(db,"task_leased",worker_id,chosen["task_id"],{"lease_until":until},now)
            db.commit()
            return {"task_id":chosen["task_id"],"capability":chosen["capability"],
              "payload":json.loads(chosen["payload_json"]),
              "requirements":json.loads(chosen["requirements_json"]),
              "lease_token":token,"lease_until":until,"attempt":chosen["attempts"]+1}

    def complete(self,worker_id: str,task_id: str,lease_token: str,result: dict,now: float|None=None):
        now=now or time.time()
        if not isinstance(result,dict) or len(_json(result).encode())>65536: raise ValueError("result must be an object up to 64 KiB")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            current=db.execute("SELECT status,worker_id,result_json FROM tasks WHERE task_id=?",
                               (task_id,)).fetchone()
            if current and current["status"]=="completed":
                if current["worker_id"]==worker_id and current["result_json"]==_json(result):
                    db.commit()
                    return self.task(task_id)
                db.rollback()
                raise PermissionError("conflicting duplicate task completion")
            cur=db.execute("""UPDATE tasks SET status='completed',result_json=?,completed_at=?,updated_at=?,
              lease_token=NULL,lease_until=NULL WHERE task_id=? AND worker_id=? AND lease_token=?
              AND status='leased' AND lease_until>=?""",
              (_json(result),now,now,task_id,worker_id,lease_token,now))
            if not cur.rowcount: db.rollback(); raise PermissionError("invalid, expired or stale task lease")
            self._event(db,"task_completed",worker_id,task_id,now=now); db.commit()
        return self.task(task_id)

    def fail(self,worker_id: str,task_id: str,lease_token: str,error: str,now: float|None=None):
        now=now or time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            row=db.execute("SELECT attempts,max_attempts FROM tasks WHERE task_id=? AND worker_id=? AND lease_token=? AND status='leased' AND lease_until>=?",
              (task_id,worker_id,lease_token,now)).fetchone()
            if not row: db.rollback(); raise PermissionError("invalid, expired or stale task lease")
            status="queued" if row["attempts"]<row["max_attempts"] else "failed"
            db.execute("""UPDATE tasks SET status=?,worker_id=NULL,lease_token=NULL,lease_until=NULL,
              error=?,updated_at=? WHERE task_id=?""",(status,str(error)[:2048],now,task_id))
            self._event(db,"task_failed",worker_id,task_id,{"status":status},now); db.commit()
        return self.task(task_id)

    def task(self,task_id: str):
        with self._connect() as db: row=db.execute("SELECT * FROM tasks WHERE task_id=?",(task_id,)).fetchone()
        if not row: raise KeyError(task_id)
        return {"task_id":row["task_id"],"capability":row["capability"],
          "payload":json.loads(row["payload_json"]),"requirements":json.loads(row["requirements_json"]),
          "status":row["status"],"worker_id":row["worker_id"],"lease_until":row["lease_until"],
          "attempts":row["attempts"],"max_attempts":row["max_attempts"],
          "result":json.loads(row["result_json"]) if row["result_json"] else None,
          "error":row["error"],"created_at":row["created_at"],"updated_at":row["updated_at"],
          "completed_at":row["completed_at"]}

    def snapshot(self,now: float|None=None):
        now=now or time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE"); self._promote(db,now)
            workers=[self._worker_dict(r) for r in db.execute("SELECT * FROM workers ORDER BY role,worker_id")]
            counts={r["status"]:r["n"] for r in db.execute("SELECT status,COUNT(*) n FROM tasks GROUP BY status")}
            events=[dict(r) for r in db.execute("SELECT event_id,at,event,worker_id,task_id,detail_json FROM events ORDER BY event_id DESC LIMIT 100")]
            db.commit()
        for event in events: event["detail"]=json.loads(event.pop("detail_json"))
        return {"pool":{"active_online":sum(w["status"]=="online" and w["role"]=="active" for w in workers),
          "standby_online":sum(w["status"]=="online" and w["role"]=="standby" for w in workers),
          "active_capacity":self.active_capacity,"standby_capacity":self.standby_capacity},
          "workers":workers,"tasks":counts,"recent_events":events}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",default=os.getenv("MATRIXFLOW_POOL_DB","matrixflow-pool.sqlite3"))
    parser.add_argument("--active-capacity",type=int,default=4)
    parser.add_argument("--standby-capacity",type=int,default=4)
    args=parser.parse_args()
    pool=HardwarePool(args.db,args.active_capacity,args.standby_capacity)
    print(json.dumps(pool.snapshot(),indent=2,sort_keys=True))
if __name__=="__main__": main()
