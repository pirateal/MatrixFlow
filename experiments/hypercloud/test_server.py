#!/usr/bin/env python3
from __future__ import annotations
import sqlite3
import time
import tempfile
import unittest
from pathlib import Path

from server import read_pool, read_storage, snapshot
from hardware_pool.pool_manager import HardwarePool


class HypercloudTelemetryTests(unittest.TestCase):
    def test_missing_sources_are_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = snapshot(root / "missing.sqlite3", root / "missing-storage")
            self.assertEqual(result["overall"], "degraded")
            self.assertEqual(result["summary"]["workers_online"], 0)
            self.assertEqual(result["components"]["hardware_pool"]["state"], "unavailable")
            self.assertEqual(result["components"]["distributed_storage"]["nodes"], [])
            self.assertEqual(result["components"]["routed_network"]["state"], "not_connected")
            self.assertEqual(result["components"]["agent_services"]["state"], "not_connected")

    def test_reads_actual_pool_worker_and_task_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "pool.sqlite3"
            db = sqlite3.connect(db_path)
            db.executescript("""
              CREATE TABLE workers(worker_id TEXT,status TEXT,role TEXT,architecture TEXT,
                last_seen REAL,registered_at REAL,promoted_at REAL);
              CREATE TABLE tasks(status TEXT);
              CREATE TABLE events(event_id INTEGER,at REAL,event TEXT,worker_id TEXT,
                task_id TEXT,detail_json TEXT);
            """)
            import time, json
            now = time.time()
            db.execute("INSERT INTO workers VALUES(?,?,?,?,?,?,NULL)",
                       ("arm-node-1", "online", "active", "aarch64", now, now))
            db.execute("INSERT INTO tasks VALUES('completed')")
            db.execute("INSERT INTO events VALUES(1,?,'worker_registered','arm-node-1',NULL,?)",
                       (now, json.dumps({"role":"active"})))
            db.commit()
            db.close()
            pool = read_pool(db_path)
            self.assertEqual(pool["state"], "online")
            self.assertEqual(pool["workers"][0]["worker_id"], "arm-node-1")
            self.assertTrue(pool["workers"][0]["online"])
            self.assertEqual(pool["tasks"]["completed"], 1)
            self.assertEqual(pool["events"][0]["event"], "worker_registered")

    def test_reports_elastic_capacity_from_pool_settings_and_worker_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "pool.sqlite3"
            pool = HardwarePool(db_path, active_capacity=2, standby_capacity=2,
                                heartbeat_timeout=3600)
            now = time.time()
            for index in range(4):
                pool.register(
                    f"worker-{index}",
                    {"cpu": {"architecture": "aarch64", "cache": []}},
                    ["fp4.vector_add"],
                    now=now,
                )
            pool.set_active_capacity(3, now=now + 1)
            observed = read_pool(db_path)
            self.assertEqual(observed["elastic"]["base_active_capacity"], 2)
            self.assertEqual(observed["elastic"]["target_active_capacity"], 3)
            self.assertEqual(observed["elastic"]["max_capacity"], 4)
            self.assertEqual(observed["elastic"]["active_online"], 3)
            self.assertEqual(observed["elastic"]["standby_online"], 1)

    def test_discovers_storage_node_from_blob_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            node = root / "storage-arm-1"
            node.mkdir()
            db = sqlite3.connect(node / "index.sqlite3")
            db.executescript("""
              CREATE TABLE blobs(blob_id TEXT,complete INTEGER);
              CREATE TABLE chunks(blob_id TEXT,chunk_index INTEGER);
            """)
            db.execute("INSERT INTO blobs VALUES('blob-a',1)")
            db.execute("INSERT INTO blobs VALUES('blob-b',0)")
            db.execute("INSERT INTO chunks VALUES('blob-a',0)")
            db.commit()
            db.close()
            result = read_storage(root)
            self.assertEqual(result["state"], "online")
            self.assertEqual(result["nodes"][0]["node_id"], "storage-arm-1")
            self.assertEqual(result["nodes"][0]["complete_blobs"], 1)
            self.assertEqual(result["nodes"][0]["chunks"], 1)


if __name__ == "__main__":
    unittest.main()
