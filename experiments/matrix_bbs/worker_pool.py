"""MatrixFlow warm worker registry and cache-aware placement v0.1.

This module records worker capabilities and selects an already-online worker.
It does not provision cloud machines or launch arbitrary commands.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
import uuid
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    name TEXT PRIMARY KEY,
    architecture TEXT NOT NULL,
    vendor TEXT,
    cpu_model TEXT,
    llc_bytes INTEGER NOT NULL DEFAULT 0,
    memory_bytes INTEGER NOT NULL DEFAULT 0,
    physical_cores INTEGER NOT NULL DEFAULT 0,
    benchmark_score REAL NOT NULL DEFAULT 0,
    network_rtt_ms REAL,
    hourly_cost REAL,
    max_jobs INTEGER NOT NULL DEFAULT 1,
    active_jobs INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK(state IN ('standby','busy','offline','draining')),
    capabilities_json TEXT NOT NULL,
    last_heartbeat REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS workers_ready_idx
ON workers(state, architecture, active_jobs, max_jobs);
CREATE TABLE IF NOT EXISTS worker_leases (
    lease_id TEXT PRIMARY KEY,
    worker_name TEXT NOT NULL REFERENCES workers(name),
    job_id TEXT NOT NULL,
    lease_token_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active','released','expired')),
    expires_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS worker_leases_active_idx
ON worker_leases(worker_name, status, expires_at);
"""


class WorkerPool:
    def __init__(self, db_path: str, heartbeat_timeout: int = 90):
        self.db_path = str(db_path)
        self.heartbeat_timeout = max(15, int(heartbeat_timeout))
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=20000")
        return db

    @staticmethod
    def _validate_profile(profile: dict) -> dict:
        if not isinstance(profile, dict):
            raise ValueError("PROFILE_MUST_BE_OBJECT")
        name = str(profile.get("name", "")).strip()
        arch = str(profile.get("architecture", "")).lower().strip()
        if not name or len(name) > 80:
            raise ValueError("INVALID_WORKER_NAME")
        if arch not in ("x86_64", "amd64", "aarch64", "arm64"):
            raise ValueError("UNSUPPORTED_ARCHITECTURE")
        def integer(key, minimum=0, maximum=2**50):
            value = profile.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError("INVALID_" + key.upper())
            return value
        score = profile.get("benchmark_score", 0.0)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1e9:
            raise ValueError("INVALID_BENCHMARK_SCORE")
        rtt = profile.get("network_rtt_ms")
        if rtt is not None and (isinstance(rtt, bool) or not isinstance(rtt, (int, float)) or not 0 <= rtt <= 60000):
            raise ValueError("INVALID_NETWORK_RTT")
        cost = profile.get("hourly_cost")
        if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or not 0 <= cost <= 10000):
            raise ValueError("INVALID_HOURLY_COST")
        p = {
            "name": name, "architecture": arch,
            "vendor": str(profile.get("vendor", ""))[:80],
            "cpu_model": str(profile.get("cpu_model", ""))[:160],
            "llc_bytes": integer("llc_bytes"),
            "memory_bytes": integer("memory_bytes"),
            "physical_cores": integer("physical_cores", 0, 65536),
            "benchmark_score": float(score),
            "network_rtt_ms": float(rtt) if rtt is not None else None,
            "hourly_cost": float(cost) if cost is not None else None,
            "max_jobs": integer("max_jobs", 1, 1024),
            "capabilities": profile.get("capabilities", {}),
        }
        if not isinstance(p["capabilities"], dict):
            raise ValueError("INVALID_CAPABILITIES")
        return p

    def register(self, actor: dict, profile: dict) -> dict:
        if not isinstance(profile, dict):
            raise ValueError("PROFILE_MUST_BE_OBJECT")
        claimed_name = str(profile.get("name", "")).strip()
        if actor.get("kind") != "agent" or actor.get("name") != claimed_name:
            raise PermissionError("WORKER_IDENTITY_MISMATCH")
        p = self._validate_profile(profile)
        now = time.time()
        state = "standby"
        encoded = json.dumps(p["capabilities"], sort_keys=True, separators=(",", ":"))
        with self._connect() as db:
            db.execute(
                """INSERT INTO workers(name,architecture,vendor,cpu_model,llc_bytes,memory_bytes,
                   physical_cores,benchmark_score,network_rtt_ms,hourly_cost,max_jobs,active_jobs,
                   state,capabilities_json,last_heartbeat,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?)
                   ON CONFLICT(name) DO UPDATE SET architecture=excluded.architecture,
                   vendor=excluded.vendor,cpu_model=excluded.cpu_model,llc_bytes=excluded.llc_bytes,
                   memory_bytes=excluded.memory_bytes,physical_cores=excluded.physical_cores,
                   benchmark_score=excluded.benchmark_score,network_rtt_ms=excluded.network_rtt_ms,
                   hourly_cost=excluded.hourly_cost,max_jobs=excluded.max_jobs,
                   state=CASE WHEN workers.active_jobs>0 THEN 'busy' ELSE 'standby' END,
                   capabilities_json=excluded.capabilities_json,last_heartbeat=excluded.last_heartbeat,
                   updated_at=excluded.updated_at""",
                (p["name"],p["architecture"],p["vendor"],p["cpu_model"],p["llc_bytes"],
                 p["memory_bytes"],p["physical_cores"],p["benchmark_score"],p["network_rtt_ms"],
                 p["hourly_cost"],p["max_jobs"],state,encoded,now,now))
            return self.get(p["name"])

    def heartbeat(self, actor: dict, active_jobs: int | None = None) -> dict:
        name = actor.get("name")
        if actor.get("kind") != "agent" or not name:
            raise PermissionError("WORKER_IDENTITY_REQUIRED")
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            row = db.execute("SELECT * FROM workers WHERE name=?", (name,)).fetchone()
            if row is None:
                db.rollback()
                raise KeyError("WORKER_NOT_REGISTERED")
            active = row["active_jobs"] if active_jobs is None else active_jobs
            if isinstance(active, bool) or not isinstance(active, int) or not 0 <= active <= row["max_jobs"]:
                raise ValueError("INVALID_ACTIVE_JOB_COUNT")
            # A worker heartbeat may report locally running work, but it must
            # never erase reservations tracked by the controller's lease table.
            leased = db.execute(
                "SELECT COUNT(*) FROM worker_leases WHERE worker_name=? AND status='active' AND expires_at>=?",
                (name, now)
            ).fetchone()[0]
            active = max(active, leased)
            state = "busy" if active else "standby"
            db.execute("UPDATE workers SET active_jobs=?,state=?,last_heartbeat=?,updated_at=? WHERE name=?",
                       (active,state,now,now,name))
            db.commit()
        return self.get(name)

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _expire_leases(self, db, now: float) -> None:
        expired = db.execute(
            "SELECT worker_name,COUNT(*) AS n FROM worker_leases "
            "WHERE status='active' AND expires_at<? GROUP BY worker_name", (now,)
        ).fetchall()
        db.execute("UPDATE worker_leases SET status='expired',updated_at=? "
                   "WHERE status='active' AND expires_at<?", (now, now))
        for item in expired:
            db.execute(
                "UPDATE workers SET active_jobs=MAX(0,active_jobs-?),"
                "state=CASE WHEN active_jobs-?<=0 THEN 'standby' ELSE 'busy' END,"
                "updated_at=? WHERE name=?",
                (item["n"], item["n"], now, item["worker_name"])
            )

    def reserve(self, actor: dict, worker_name: str, job_id: str,
                lease_seconds: int = 120) -> dict:
        if actor.get("role") != "admin":
            raise PermissionError("WORKER_RESERVE_FORBIDDEN")
        worker_name, job_id = str(worker_name).strip(), str(job_id).strip()
        if not worker_name or len(worker_name) > 80 or not job_id or len(job_id) > 120:
            raise ValueError("INVALID_WORKER_OR_JOB_ID")
        lease_seconds = min(max(int(lease_seconds), 15), 3600)
        now, token, lease_id = time.time(), secrets.token_urlsafe(32), uuid.uuid4().hex
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            worker = db.execute("SELECT * FROM workers WHERE name=?", (worker_name,)).fetchone()
            if worker is None:
                db.rollback()
                raise KeyError("WORKER_NOT_FOUND")
            if now - worker["last_heartbeat"] > self.heartbeat_timeout:
                db.rollback()
                raise RuntimeError("WORKER_OFFLINE")
            if worker["state"] == "draining" or worker["active_jobs"] >= worker["max_jobs"]:
                db.rollback()
                raise RuntimeError("WORKER_CAPACITY_UNAVAILABLE")
            db.execute(
                "INSERT INTO worker_leases(lease_id,worker_name,job_id,lease_token_hash,status,"
                "expires_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (lease_id,worker_name,job_id,self._token_hash(token),"active",
                 now+lease_seconds,now,now)
            )
            db.execute("UPDATE workers SET active_jobs=active_jobs+1,state='busy',updated_at=? WHERE name=?",
                       (now,worker_name))
            db.commit()
        return {"lease_id":lease_id,"worker_name":worker_name,"job_id":job_id,
                "lease_token":token,"expires_at":now+lease_seconds}

    def reserve_best(self, actor: dict, job_id: str, architecture: str | None = None,
                     min_llc_bytes: int = 0, min_memory_bytes: int = 0,
                     required_capabilities: list[str] | None = None,
                     lease_seconds: int = 120) -> dict | None:
        if actor.get("role") != "admin":
            raise PermissionError("WORKER_RESERVE_FORBIDDEN")
        job_id = str(job_id).strip()
        if not job_id or len(job_id) > 120:
            raise ValueError("INVALID_JOB_ID")
        lease_seconds = min(max(int(lease_seconds), 15), 3600)
        now, required = time.time(), set(required_capabilities or [])
        aliases = {"amd64":"x86_64","arm64":"aarch64"}
        wanted_arch = aliases.get(architecture.lower(), architecture.lower()) if architecture else None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            rows = db.execute(
                """SELECT * FROM workers WHERE state IN ('standby','busy')
                   AND active_jobs < max_jobs AND last_heartbeat>=?""",
                (now-self.heartbeat_timeout,)
            ).fetchall()
            candidates = []
            for row in rows:
                item = dict(row)
                caps = json.loads(item["capabilities_json"])
                actual_arch = aliases.get(item["architecture"], item["architecture"])
                if wanted_arch and actual_arch != wanted_arch:
                    continue
                if item["llc_bytes"] < min_llc_bytes or item["memory_bytes"] < min_memory_bytes:
                    continue
                if not all(caps.get(cap) is True for cap in required):
                    continue
                score = item["benchmark_score"]
                if item["network_rtt_ms"] is not None:
                    score -= min(item["network_rtt_ms"], 1000) * 0.0001
                if item["hourly_cost"] is not None:
                    score -= item["hourly_cost"] * 0.00001
                item["selection_score"] = score
                candidates.append(item)
            if not candidates:
                db.commit()
                return None
            chosen = max(candidates, key=lambda item: (item["llc_bytes"], item["selection_score"], item["name"]))
            token, lease_id = secrets.token_urlsafe(32), uuid.uuid4().hex
            db.execute(
                "INSERT INTO worker_leases(lease_id,worker_name,job_id,lease_token_hash,status,"
                "expires_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (lease_id,chosen["name"],job_id,self._token_hash(token),"active",
                 now+lease_seconds,now,now)
            )
            db.execute("UPDATE workers SET active_jobs=active_jobs+1,state='busy',updated_at=? WHERE name=?",
                       (now,chosen["name"]))
            db.commit()
        return {"lease_id":lease_id,"worker_name":chosen["name"],"job_id":job_id,
                "lease_token":token,"expires_at":now+lease_seconds,
                "architecture":chosen["architecture"],"llc_bytes":chosen["llc_bytes"],
                "benchmark_score":chosen["benchmark_score"]}

    def renew(self, actor: dict, lease_id: str, token: str,
              lease_seconds: int = 120) -> dict:
        if actor.get("kind") != "agent" or not actor.get("name"):
            raise PermissionError("WORKER_IDENTITY_REQUIRED")
        lease_seconds = min(max(int(lease_seconds), 15), 3600)
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            row = db.execute("SELECT * FROM worker_leases WHERE lease_id=?", (lease_id,)).fetchone()
            if row is None or row["status"] != "active" or row["expires_at"] < now:
                db.rollback()
                raise PermissionError("WORKER_LEASE_NOT_ACTIVE")
            if is_agent and row["worker_name"] != actor["name"]:
                db.rollback()
                raise PermissionError("WORKER_LEASE_OWNED_BY_ANOTHER")
            if not secrets.compare_digest(row["lease_token_hash"], self._token_hash(token)):
                db.rollback()
                raise PermissionError("INVALID_WORKER_LEASE_TOKEN")
            expiry = now + lease_seconds
            db.execute("UPDATE worker_leases SET expires_at=?,updated_at=? WHERE lease_id=?",
                       (expiry,now,lease_id))
            db.commit()
        return {"lease_id":lease_id,"worker_name":actor["name"],"expires_at":expiry}

    def release(self, actor: dict, lease_id: str, token: str) -> dict:
        is_agent = actor.get("kind") == "agent" and bool(actor.get("name"))
        is_admin = actor.get("role") == "admin"
        if not is_agent and not is_admin:
            raise PermissionError("WORKER_LEASE_RELEASE_FORBIDDEN")
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM worker_leases WHERE lease_id=?", (lease_id,)).fetchone()
            if row is None:
                db.rollback()
                raise KeyError("WORKER_LEASE_NOT_FOUND")
            if row["worker_name"] != actor["name"]:
                db.rollback()
                raise PermissionError("WORKER_LEASE_OWNED_BY_ANOTHER")
            if row["status"] != "active":
                db.rollback()
                raise PermissionError("WORKER_LEASE_NOT_ACTIVE")
            if not secrets.compare_digest(row["lease_token_hash"], self._token_hash(token)):
                db.rollback()
                raise PermissionError("INVALID_WORKER_LEASE_TOKEN")
            db.execute("UPDATE worker_leases SET status='released',updated_at=? WHERE lease_id=?",
                       (now,lease_id))
            db.execute("UPDATE workers SET active_jobs=MAX(0,active_jobs-1),"
                       "state=CASE WHEN active_jobs-1<=0 THEN 'standby' ELSE 'busy' END,"
                       "updated_at=? WHERE name=?", (now,row["worker_name"]))
            db.commit()
        return {"lease_id":lease_id,"worker_name":row["worker_name"],"status":"released"}

    def leases(self, actor: dict, worker_name: str | None = None) -> list[dict]:
        if actor.get("role") != "admin":
            raise PermissionError("WORKER_LEASE_LIST_FORBIDDEN")
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            if worker_name:
                rows = db.execute("SELECT lease_id,worker_name,job_id,status,expires_at,created_at "
                                  "FROM worker_leases WHERE worker_name=? ORDER BY created_at DESC",
                                  (worker_name,)).fetchall()
            else:
                rows = db.execute("SELECT lease_id,worker_name,job_id,status,expires_at,created_at "
                                  "FROM worker_leases ORDER BY created_at DESC").fetchall()
            db.commit()
        return [dict(row) for row in rows]

    def get(self, name: str) -> dict:
        with self._connect() as db:
            row = db.execute("SELECT * FROM workers WHERE name=?", (name,)).fetchone()
            if row is None:
                raise KeyError("WORKER_NOT_FOUND")
            result = dict(row)
            result["capabilities"] = json.loads(result.pop("capabilities_json"))
            return result

    def list(self) -> list[dict]:
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            rows = db.execute("SELECT * FROM workers ORDER BY name").fetchall()
            db.commit()
        result = []
        for row in rows:
            item = dict(row)
            item["capabilities"] = json.loads(item.pop("capabilities_json"))
            if now - item["last_heartbeat"] > self.heartbeat_timeout:
                item["state"] = "offline"
            result.append(item)
        return result

    def select(self, architecture: str | None = None, min_llc_bytes: int = 0,
               min_memory_bytes: int = 0, required_capabilities: list[str] | None = None) -> dict | None:
        now = time.time()
        required = set(required_capabilities or [])
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._expire_leases(db, now)
            rows = db.execute(
                """SELECT * FROM workers WHERE state IN ('standby','busy')
                   AND active_jobs < max_jobs AND last_heartbeat>=?""",
                (now - self.heartbeat_timeout,)).fetchall()
            db.commit()
        candidates = []
        for row in rows:
            item = dict(row)
            caps = json.loads(item.pop("capabilities_json"))
            if architecture and item["architecture"] != architecture.lower():
                aliases = {"amd64":"x86_64","arm64":"aarch64"}
                if aliases.get(item["architecture"],item["architecture"]) != aliases.get(architecture.lower(),architecture.lower()):
                    continue
            if item["llc_bytes"] < min_llc_bytes or item["memory_bytes"] < min_memory_bytes:
                continue
            if not all(caps.get(cap) is True for cap in required):
                continue
            # Cache capacity is the first ordering key; measured workload
            # throughput, latency and cost break ties within a cache tier.
            score = item["benchmark_score"]
            if item["network_rtt_ms"] is not None:
                score -= min(item["network_rtt_ms"], 1000) * 0.0001
            if item["hourly_cost"] is not None:
                score -= item["hourly_cost"] * 0.00001
            item["selection_score"] = round(score, 6)
            item["capabilities"] = caps
            candidates.append(item)
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item["llc_bytes"], item["selection_score"], item["name"]))
