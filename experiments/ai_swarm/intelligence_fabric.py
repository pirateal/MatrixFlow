#!/usr/bin/env python3
"""Transport-neutral control-plane core for the MatrixFlow intelligence fabric.

Provides a durable SQLite registry, capability-aware task leasing and resource
budgets. Network access must be supplied by the authenticated MatrixFlow fabric;
this module never opens listeners or executes arbitrary commands.
"""
from __future__ import annotations
import json, secrets, sqlite3, time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS workers (
 worker_id TEXT PRIMARY KEY, inventory_json TEXT NOT NULL,
 online INTEGER NOT NULL DEFAULT 1, heartbeat REAL NOT NULL);
CREATE TABLE IF NOT EXISTS services (
 service_id TEXT PRIMARY KEY, worker_id TEXT NOT NULL,
 service_type TEXT NOT NULL, capabilities_json TEXT NOT NULL,
 cpu_cores REAL NOT NULL, memory_mb INTEGER NOT NULL,
 status TEXT NOT NULL, updated REAL NOT NULL,
 FOREIGN KEY(worker_id) REFERENCES workers(worker_id));
CREATE TABLE IF NOT EXISTS tasks (
 task_id TEXT PRIMARY KEY, task_type TEXT NOT NULL, payload_json TEXT NOT NULL,
 required_capability TEXT NOT NULL, cpu_cores REAL NOT NULL, memory_mb INTEGER NOT NULL,
 priority INTEGER NOT NULL, owner TEXT NOT NULL, status TEXT NOT NULL,
 worker_id TEXT, lease_token TEXT, lease_until REAL, result_json TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS tasks_ready ON tasks(status,priority DESC,created);
CREATE TABLE IF NOT EXISTS agent_events (
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, sender TEXT NOT NULL,
 recipient TEXT NOT NULL, event_type TEXT NOT NULL, payload_json TEXT NOT NULL, created REAL NOT NULL);
"""
def _json(value: Any) -> str:
    return json.dumps(value,separators=(",",":"),sort_keys=True)

class IntelligenceFabric:
    """Durable worker/service registry and bounded resource-aware task broker."""
    def __init__(self,database:str|Path,research_budget_fraction:float=0.20):
        if not 0.0 <= research_budget_fraction <= 0.5:
            raise ValueError("research budget must be between 0 and 0.5")
        self.database=str(database); self.research_budget_fraction=research_budget_fraction
        with self._connect() as db: db.executescript(SCHEMA)
    def _connect(self):
        db=sqlite3.connect(self.database,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row; db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000"); return db
    @contextmanager
    def _transaction(self):
        db=self._connect()
        try:
            db.execute("BEGIN IMMEDIATE"); yield db; db.commit()
        except Exception:
            db.rollback(); raise
        finally: db.close()
    @staticmethod
    def _validate_worker(worker_id,inventory):
        if not isinstance(worker_id,str) or not worker_id or len(worker_id)>96:
            raise ValueError("invalid worker ID")
        if not isinstance(inventory,dict): raise TypeError("inventory must be an object")
        cores,memory=inventory.get("logical_cpus"),inventory.get("memory_mb")
        if type(cores) not in (int,float) or not 0<cores<=4096:
            raise ValueError("logical_cpus must be in (0, 4096]")
        if type(memory) is not int or not 128<=memory<=4194304:
            raise ValueError("memory_mb must be in [128, 4194304]")
        if inventory.get("architecture") not in ("x86_64","aarch64","arm64"):
            raise ValueError("unsupported worker architecture")
    def register_worker(self,worker_id:str,inventory:dict,services:list[dict]):
        self._validate_worker(worker_id,inventory)
        if not isinstance(services,list) or len(services)>64:
            raise ValueError("services must be a list of at most 64 entries")
        now=time.time()
        with self._transaction() as db:
            db.execute("""INSERT INTO workers VALUES(?,?,1,?) ON CONFLICT(worker_id)
              DO UPDATE SET inventory_json=excluded.inventory_json,online=1,heartbeat=excluded.heartbeat""",
              (worker_id,_json(inventory),now))
            db.execute("DELETE FROM services WHERE worker_id=?",(worker_id,))
            for s in services:
                if not isinstance(s,dict): raise ValueError("service entry must be an object")
                sid,kind,caps=s.get("service_id"),s.get("service_type"),s.get("capabilities",[])
                cpu,mem=s.get("cpu_cores",0.25),s.get("memory_mb",256)
                if not isinstance(sid,str) or not sid or len(sid)>128: raise ValueError("invalid service_id")
                if not isinstance(kind,str) or not kind or len(kind)>64: raise ValueError("invalid service_type")
                if not isinstance(caps,list) or len(caps)>64 or any(not isinstance(x,str) or len(x)>96 for x in caps):
                    raise ValueError("invalid service capabilities")
                if type(cpu) not in (int,float) or not 0<cpu<=float(inventory["logical_cpus"]):
                    raise ValueError("invalid service CPU requirement")
                if type(mem) is not int or not 1<=mem<=inventory["memory_mb"]:
                    raise ValueError("invalid service memory requirement")
                db.execute("INSERT INTO services VALUES(?,?,?,?,?,?,?,?)",
                  (sid,worker_id,kind,_json(caps),float(cpu),mem,s.get("status","ready"),now))
        return {"worker_id":worker_id,"services_registered":len(services)}
    def heartbeat(self,worker_id:str):
        with self._transaction() as db:
            cur=db.execute("UPDATE workers SET online=1,heartbeat=? WHERE worker_id=?",(time.time(),worker_id))
            if cur.rowcount!=1: raise KeyError("unknown worker")
        return {"worker_id":worker_id,"online":True}
    def snapshot(self):
        with self._connect() as db:
            workers=[{"worker_id":r["worker_id"],"online":bool(r["online"]),
              "heartbeat":r["heartbeat"],"inventory":json.loads(r["inventory_json"])}
              for r in db.execute("SELECT * FROM workers ORDER BY worker_id")]
            services=[dict(r)|{"capabilities":json.loads(r["capabilities_json"])}
              for r in db.execute("SELECT * FROM services ORDER BY service_id")]
            counts={r["status"]:r["n"] for r in db.execute("SELECT status,COUNT(*) n FROM tasks GROUP BY status")}
        return {"workers":workers,"services":services,"task_counts":counts,
                "research_budget_fraction":self.research_budget_fraction}
    def submit(self,task_id,task_type,payload,required_capability,cpu_cores,memory_mb,owner,priority=0):
        if not all(isinstance(x,str) and x for x in (task_id,task_type,required_capability,owner)):
            raise ValueError("task identifiers, type, capability and owner are required")
        if len(task_id)>128 or len(task_type)>96 or len(owner)>96: raise ValueError("task metadata too long")
        if not isinstance(payload,dict) or len(_json(payload))>48*1024:
            raise ValueError("task payload must be an object no larger than 48 KiB")
        if type(cpu_cores) not in (int,float) or not 0<cpu_cores<=4096: raise ValueError("invalid task CPU request")
        if type(memory_mb) is not int or not 1<=memory_mb<=4194304: raise ValueError("invalid task memory request")
        if type(priority) is not int or not -100<=priority<=100: raise ValueError("priority must be between -100 and 100")
        with self._transaction() as db:
            db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (task_id,task_type,_json(payload),required_capability,float(cpu_cores),memory_mb,
               priority,owner,"queued",None,None,None,None,time.time()))
        return {"task_id":task_id,"status":"queued"}
    def claim(self,worker_id,lease_seconds:int=120):
        if type(lease_seconds) is not int or not 10<=lease_seconds<=3600:
            raise ValueError("lease_seconds must be in [10, 3600]")
        now=time.time()
        with self._transaction() as db:
            worker=db.execute("SELECT * FROM workers WHERE worker_id=? AND online=1",(worker_id,)).fetchone()
            if worker is None: raise PermissionError("worker is not registered and online")
            inv=json.loads(worker["inventory_json"])
            db.execute("""UPDATE tasks SET status='queued',worker_id=NULL,lease_token=NULL,lease_until=NULL
              WHERE status='leased' AND lease_until<?""",(now,))
            rows=db.execute("""SELECT t.* FROM tasks t WHERE t.status='queued'
              AND EXISTS (SELECT 1 FROM services s WHERE s.worker_id=? AND s.status='ready'
              AND (s.service_type=t.required_capability OR EXISTS
              (SELECT 1 FROM json_each(s.capabilities_json) c WHERE c.value=t.required_capability)))
              AND t.cpu_cores<=? AND t.memory_mb<=? ORDER BY t.priority DESC,t.created ASC LIMIT 32""",
              (worker_id,inv["logical_cpus"],inv["memory_mb"])).fetchall()
            used=db.execute("""SELECT COALESCE(SUM(cpu_cores),0),COALESCE(SUM(memory_mb),0)
              FROM tasks WHERE worker_id=? AND status='leased' AND lease_until>?""",
              (worker_id,now)).fetchone()
            used_cpu,used_mem=float(used[0]),int(used[1])
            research_used=db.execute("""SELECT COALESCE(SUM(cpu_cores),0) FROM tasks
              WHERE worker_id=? AND status='leased' AND owner='research' AND lease_until>?""",
              (worker_id,now)).fetchone()[0]
            selected=None
            for row in rows:
                if used_cpu+row["cpu_cores"]>float(inv["logical_cpus"]): continue
                if used_mem+row["memory_mb"]>int(inv["memory_mb"]): continue
                if row["owner"]=="research" and research_used+row["cpu_cores"]>max(0.25,inv["logical_cpus"]*self.research_budget_fraction):
                    continue
                selected=row; break
            if selected is None: return None
            token=secrets.token_urlsafe(24); until=now+lease_seconds
            db.execute("""UPDATE tasks SET status='leased',worker_id=?,lease_token=?,lease_until=?
              WHERE task_id=? AND status='queued'""",(worker_id,token,until,selected["task_id"]))
            return {"task_id":selected["task_id"],"task_type":selected["task_type"],
              "payload":json.loads(selected["payload_json"]),"lease_token":token,"lease_until":until,
              "cpu_cores":selected["cpu_cores"],"memory_mb":selected["memory_mb"],"owner":selected["owner"]}
    def complete(self,worker_id,task_id,lease_token,result):
        if not isinstance(result,dict) or len(_json(result))>48*1024:
            raise ValueError("result must be an object no larger than 48 KiB")
        with self._transaction() as db:
            cur=db.execute("""UPDATE tasks SET status='completed',result_json=?,lease_until=NULL
              WHERE task_id=? AND worker_id=? AND lease_token=? AND status='leased' AND lease_until>?""",
              (_json(result),task_id,worker_id,lease_token,time.time()))
            if cur.rowcount!=1: raise PermissionError("invalid, expired or mismatched task lease")
        return {"task_id":task_id,"status":"completed"}
    def send_event(self,task_id,sender,recipient,event_type,payload):
        if not all(isinstance(x,str) and x for x in (sender,recipient,event_type)):
            raise ValueError("sender, recipient and event_type are required")
        if len(event_type)>64 or not isinstance(payload,dict) or len(_json(payload))>16*1024:
            raise ValueError("agent event payload exceeds bounds")
        with self._transaction() as db:
            cur=db.execute("""INSERT INTO agent_events(task_id,sender,recipient,event_type,payload_json,created)
              VALUES(?,?,?,?,?,?)""",(task_id,sender,recipient,event_type,_json(payload),time.time()))
            return {"event_id":cur.lastrowid}
    def read_events(self,recipient,after_id=0,limit=50):
        if type(limit) is not int or not 1<=limit<=200: raise ValueError("event limit must be in [1, 200]")
        with self._connect() as db:
            rows=db.execute("""SELECT * FROM agent_events WHERE recipient=? AND event_id>?
              ORDER BY event_id LIMIT ?""",(recipient,after_id,limit)).fetchall()
        return [{"event_id":r["event_id"],"task_id":r["task_id"],"sender":r["sender"],
          "recipient":r["recipient"],"event_type":r["event_type"],
          "payload":json.loads(r["payload_json"]),"created":r["created"]} for r in rows]
