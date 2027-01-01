#!/usr/bin/env python3
from __future__ import annotations
import sqlite3
import time
import tempfile
import unittest
from pathlib import Path

from server import read_pool, read_storage, snapshot, Handler
from hypercloud.vm_control import VmCommandQueue
from http.server import ThreadingHTTPServer
import json, threading, urllib.request, urllib.error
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
            self.assertEqual(result["summary"]["vms_running"], 0)
            self.assertEqual(result["components"]["virtual_machines"]["state"], "not_configured")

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
              CREATE TABLE vm_instances(vm_id TEXT,worker_id TEXT,image_id TEXT,guest_architecture TEXT,
                vcpus INTEGER,memory_mb INTEGER,acceleration TEXT,state TEXT,disk_bytes INTEGER,
                created_at REAL,updated_at REAL,last_command_id TEXT,worker_seen_at REAL);
              CREATE TABLE vm_commands(command_id TEXT,request_id TEXT,operation TEXT,target_worker TEXT,
                guest_architecture TEXT,payload_json TEXT,state TEXT,attempts INTEGER,error TEXT,
                created_at REAL,updated_at REAL,result_json TEXT);
            """)
            import time, json
            now = time.time()
            db.execute("INSERT INTO workers VALUES(?,?,?,?,?,?,NULL)",
                       ("arm-node-1", "online", "active", "aarch64", now, now))
            db.execute("INSERT INTO tasks VALUES('completed')")
            db.execute("INSERT INTO events VALUES(1,?,'worker_registered','arm-node-1',NULL,?)",
                       (now, json.dumps({"role":"active"})))
            vm_spec = json.dumps({"architecture":"aarch64","vcpus":1,"memory_mb":256,"acceleration":"tcg"})
            db.execute("INSERT INTO vm_instances VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       ("vm-arm-1","arm-node-1","ubuntu-minimal","aarch64",1,256,"tcg","running",
                        16777216,now,now,"vmcmd-123",now))
            db.commit()
            db.close()
            pool = read_pool(db_path)
            self.assertEqual(pool["state"], "online")
            self.assertEqual(pool["workers"][0]["worker_id"], "arm-node-1")
            self.assertTrue(pool["workers"][0]["online"])
            self.assertEqual(pool["tasks"]["completed"], 1)
            self.assertEqual(pool["events"][0]["event"], "worker_registered")
            self.assertEqual(pool["virtualization_registry"]["state"], "configured")
            self.assertEqual(pool["virtual_machines"][0]["vm_id"], "vm-arm-1")
            self.assertEqual(pool["virtual_machines"][0]["guest_architecture"], "aarch64")
            self.assertEqual(pool["virtual_machines"][0]["memory_mb"], 256)
            self.assertNotIn("log_path", pool["virtual_machines"][0])

    def test_marks_running_vm_unreachable_when_worker_heartbeat_is_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path=Path(tmp)/"pool.sqlite3"
            HardwarePool(db_path,active_capacity=1,standby_capacity=0)
            queue=VmCommandQueue(db_path)
            queued=queue.enqueue_create("stale-vm-create","busybox-minimal","x86_64")
            lease=queue.claim("worker-stale","x86_64")
            queue.finish(queued["command_id"],"worker-stale",lease["lease_token"],
                {"vm_id":"vm-stale","state":"running","disk_bytes":1048576})
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE vm_instances SET worker_seen_at=? WHERE vm_id='vm-stale'",(time.time()-120,))
            observed=read_pool(db_path)
            self.assertEqual(observed["virtual_machines"][0]["health"],"unreachable")
            self.assertEqual(observed["virtual_machines"][0]["state"],"unreachable")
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

    def test_reports_verified_vm_checkpoint_replica_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path=Path(tmp)/"pool.sqlite3"
            pool=HardwarePool(db_path,active_capacity=1,standby_capacity=2,heartbeat_timeout=3600)
            for worker_id in ("worker-a","worker-b","worker-c"):
                pool.register(worker_id,{"cpu":{"architecture":"x86_64"}},["fp4.vector_add"])
            queue=VmCommandQueue(db_path)
            create=queue.enqueue_create("checkpoint-inventory-create","busybox-minimal","x86_64",
                                         target_worker="worker-a")
            lease=queue.claim("worker-a","x86_64")
            queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                         {"vm_id":"vm-inventory","state":"running","disk_bytes":1048576})
            stop=queue.enqueue_stop("checkpoint-inventory-stop","vm-inventory","worker-a")
            lease=queue.claim("worker-a","x86_64")
            queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                         {"vm_id":"vm-inventory","state":"stopped"})
            checkpoint=queue.enqueue_checkpoint("checkpoint-inventory","vm-inventory","worker-a")
            lease=queue.claim("worker-a","x86_64")
            digest="c"*64
            result={"vm_id":"vm-inventory","blob_id":"vm-checkpoint-inventory","sha256":digest,
                    "size_bytes":1048576,"guest_architecture":"x86_64","verified":True}
            queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],result)
            with sqlite3.connect(db_path) as db:
                db.execute("CREATE TABLE vm_checkpoint_replications(command_id TEXT PRIMARY KEY,blob_id TEXT NOT NULL,source_worker TEXT NOT NULL,replica_workers_json TEXT NOT NULL,sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL,guest_architecture TEXT NOT NULL,state TEXT NOT NULL,error TEXT,updated_at REAL NOT NULL)")
                db.execute("INSERT INTO vm_checkpoint_replications VALUES(?,?,?,?,?,?,?,'complete',NULL,?)",
                    (checkpoint["command_id"],result["blob_id"],"worker-a",'["worker-b","worker-c"]',
                     digest,1048576,"x86_64",time.time()))
            observed=read_pool(db_path)
            self.assertEqual(len(observed["vm_checkpoints"]),1)
            item=observed["vm_checkpoints"][0]
            self.assertEqual(item["source_vm_id"],"vm-inventory")
            self.assertEqual(item["image_id"],"busybox-minimal")
            self.assertEqual(item["replica_workers"],["worker-b","worker-c"])
            self.assertEqual([x["role"] for x in item["replica_status"]],["standby","standby"])
            view=snapshot(db_path,Path(tmp)/"storage")
            self.assertEqual(view["components"]["virtual_machines"]["checkpoints"][0]["blob_id"],
                             "vm-checkpoint-inventory")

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
