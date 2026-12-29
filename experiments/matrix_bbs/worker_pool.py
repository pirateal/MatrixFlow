"""MatrixFlow warm worker registry and cache-aware placement v0.1.

This module records worker capabilities and selects an already-online worker.
It does not provision cloud machines or launch arbitrary commands.
"""
from __future__ import annotations

import json
import sqlite3
import time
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
        return {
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

    def register(self, actor: dict, profile: dict) -> dict:
        if actor.get("kind") != "agent" or actor.get("name") != profile.get("name"):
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
        with self._connect() as db:
            row = db.execute("SELECT * FROM workers WHERE name=?", (name,)).fetchone()
            if row is None:
                raise KeyError("WORKER_NOT_REGISTERED")
            active = row["active_jobs"] if active_jobs is None else active_jobs
            if isinstance(active, bool) or not isinstance(active, int) or not 0 <= active <= row["max_jobs"]:
                raise ValueError("INVALID_ACTIVE_JOB_COUNT")
            now = time.time()
            state = "busy" if active else "standby"
            db.execute("UPDATE workers SET active_jobs=?,state=?,last_heartbeat=?,updated_at=? WHERE name=?",
                       (active,state,now,now,name))
            return self.get(name)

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
            rows = db.execute("SELECT * FROM workers ORDER BY name").fetchall()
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
            rows = db.execute(
                """SELECT * FROM workers WHERE state IN ('standby','busy')
                   AND active_jobs < max_jobs AND last_heartbeat>=?""",
                (now - self.heartbeat_timeout,)).fetchall()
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
            if not required.issubset(set(caps.keys())):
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
