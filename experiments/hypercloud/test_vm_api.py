import json, tempfile, threading, unittest, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from server import Handler, read_pool
from hypercloud.vm_control import VmCommandQueue
from hardware_pool.pool_manager import HardwarePool

class VmApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.db=self.root/"pool.sqlite3"
        VmCommandQueue(self.db)
        self.pool=HardwarePool(self.db,active_capacity=1,standby_capacity=2,heartbeat_timeout=3600)
        self.pool.register("active-x86",{"cpu":{"architecture":"x86_64"}},["fp4.vector_add"])
        Handler.pool_db=self.db
        Handler.storage_root=self.root/"storage"
        Handler.elastic_scaling_enabled=False
        Handler.vm_api_token="unit-test-secret"
        self.http=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()
        self.base="http://127.0.0.1:"+str(self.http.server_port)
    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()
    def request(self,path,body,token=None):
        headers={"Content-Type":"application/json"}
        if token: headers["Authorization"]="Bearer "+token
        req=urllib.request.Request(self.base+path,data=json.dumps(body).encode(),headers=headers,method="POST")
        return urllib.request.urlopen(req)
    def test_create_requires_bearer_and_queues_typed_command(self):
        body={"request_id":"http-create-1","image_id":"ubuntu-minimal","architecture":"x86_64",
              "vcpus":1,"memory_mb":256,"acceleration":"tcg","timeout_seconds":120}
        with self.assertRaises(urllib.error.HTTPError) as denied: self.request("/api/vms/create",body)
        self.assertEqual(denied.exception.code,401)
        with self.request("/api/vms/create",body,"unit-test-secret") as response:
            self.assertEqual(response.status,202)
            result=json.loads(response.read())
        self.assertTrue(result["accepted"])
        direct=read_pool(self.db)
        self.assertEqual(direct["state"],"online",direct)
        self.assertEqual(len(direct.get("vm_commands",[])),1,direct)
        with urllib.request.urlopen(self.base+"/api/vms") as response:
            inventory=json.loads(response.read())
        self.assertEqual(inventory["commands"][0]["request_id"],"http-create-1")
    def test_disabled_api_refuses_even_valid_token(self):
        Handler.vm_api_token=None
        body={"request_id":"http-disabled","image_id":"ubuntu-minimal","architecture":"x86_64"}
        with self.assertRaises(urllib.error.HTTPError) as disabled:
            self.request("/api/vms/create",body,"unit-test-secret")
        self.assertEqual(disabled.exception.code,503)
    def test_target_worker_must_be_online_active_and_architecture_compatible(self):
        body={"request_id":"http-target-invalid","image_id":"ubuntu-minimal",
              "architecture":"aarch64","target_worker":"active-x86"}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/create",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)
    def test_stop_request_must_match_registered_vm_owner(self):
        queue=VmCommandQueue(self.db)
        queued=queue.enqueue_create("http-seed-vm","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(queued["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-owned","state":"running","disk_bytes":1048576})
        body={"request_id":"http-stop-wrong-owner","vm_id":"vm-owned","target_worker":"other-worker"}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/stop",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)
    def test_unknown_request_fields_are_rejected(self):
        body={"request_id":"http-invalid","image_id":"ubuntu-minimal","architecture":"x86_64",
              "qemu_args":["-daemonize"]}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/create",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)
    def test_checkpoint_endpoint_queues_only_for_stopped_owned_vm(self):
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("http-checkpoint-create","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-checkpoint-api","state":"running","disk_bytes":1048576})
        stop=queue.enqueue_stop("http-checkpoint-stop","vm-checkpoint-api","active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(stop["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-checkpoint-api","state":"stopped"})
        body={"request_id":"http-checkpoint","vm_id":"vm-checkpoint-api","target_worker":"active-x86",
              "chunk_size":65536}
        with self.request("/api/vms/checkpoint",body,"unit-test-secret") as response:
            self.assertEqual(response.status,202)
            accepted=json.loads(response.read())
        self.assertEqual(accepted["command"]["operation"],"checkpoint")
        self.assertEqual(accepted["command"]["payload"]["chunk_size"],65536)

    def test_vm_inventory_endpoint_includes_verified_checkpoint_replicas(self):
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("api-checkpoint-create","busybox-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-checkpoint","state":"running","disk_bytes":1048576})
        stopped=queue.enqueue_stop("api-checkpoint-stop","vm-api-checkpoint","active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(stopped["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-checkpoint","state":"stopped"})
        checkpoint=queue.enqueue_checkpoint("api-checkpoint-command","vm-api-checkpoint","active-x86")
        lease=queue.claim("active-x86","x86_64")
        digest="d"*64
        queue.finish(checkpoint["command_id"],"active-x86",lease["lease_token"],
            {"vm_id":"vm-api-checkpoint","blob_id":"vm-api-blob","sha256":digest,
             "size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        with __import__("sqlite3").connect(self.db) as db:
            db.execute("CREATE TABLE vm_checkpoint_replications(command_id TEXT PRIMARY KEY,blob_id TEXT NOT NULL,source_worker TEXT NOT NULL,replica_workers_json TEXT NOT NULL,sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL,guest_architecture TEXT NOT NULL,state TEXT NOT NULL,error TEXT,updated_at REAL NOT NULL)")
            db.execute("INSERT INTO vm_checkpoint_replications VALUES(?,?,?,?,?,?,?,'complete',NULL,?)",
                (checkpoint["command_id"],"vm-api-blob","active-x86",'["replica-a","replica-b"]',
                 digest,1048576,"x86_64",__import__("time").time()))
        with urllib.request.urlopen(self.base+"/api/vms") as response:
            payload=json.loads(response.read())
        self.assertEqual(payload["checkpoints"][0]["blob_id"],"vm-api-blob")
        self.assertEqual(payload["checkpoints"][0]["source_vm_id"],"vm-api-checkpoint")

    def test_checkpoint_endpoint_rejects_running_vm(self):
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("http-checkpoint-running","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-checkpoint-running","state":"running","disk_bytes":1048576})
        body={"request_id":"http-checkpoint-running-request","vm_id":"vm-checkpoint-running",
              "target_worker":"active-x86"}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/checkpoint",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)

    def test_restore_endpoint_requires_stopped_source_and_acknowledged_replica(self):
        self.pool.register("restore-target",{"cpu":{"architecture":"x86_64"}},["fp4.vector_add"])
        self.pool.set_active_capacity(2)
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("api-restore-create","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-source","state":"running","disk_bytes":1048576})
        stopped=queue.enqueue_stop("api-restore-stop","vm-api-restore-source","active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(stopped["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-source","state":"stopped"})
        checkpoint=queue.enqueue_checkpoint("api-restore-checkpoint","vm-api-restore-source","active-x86",65536)
        lease=queue.claim("active-x86","x86_64")
        queue.finish(checkpoint["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-source","blob_id":"vm-api-restore-blob",
                      "sha256":"e"*64,"size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        with __import__("sqlite3").connect(self.db) as db:
            db.execute("CREATE TABLE vm_checkpoint_replications(command_id TEXT PRIMARY KEY,blob_id TEXT NOT NULL,source_worker TEXT NOT NULL,replica_workers_json TEXT NOT NULL,sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL,guest_architecture TEXT NOT NULL,state TEXT NOT NULL,error TEXT,updated_at REAL NOT NULL)")
            db.execute("INSERT INTO vm_checkpoint_replications VALUES(?,?,?,?,?,?,?,'complete',NULL,?)",
                (checkpoint["command_id"],"vm-api-restore-blob","active-x86",'["restore-target"]',
                 "e"*64,1048576,"x86_64",__import__("time").time()))
        body={"request_id":"api-restore-request","source_vm_id":"vm-api-restore-source",
              "blob_id":"vm-api-restore-blob","image_id":"ubuntu-minimal",
              "target_worker":"restore-target"}
        with self.request("/api/vms/restore",body,"unit-test-secret") as response:
            self.assertEqual(response.status,202)
            accepted=json.loads(response.read())
        self.assertEqual(accepted["command"]["operation"],"restore")
        self.assertEqual(accepted["command"]["target_worker"],"restore-target")
        self.assertEqual(accepted["command"]["payload"]["source_vm_id"],"vm-api-restore-source")

    def test_restore_endpoint_fails_closed_when_source_worker_is_unreachable(self):
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("api-restore-fence-create","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-fence","state":"running","disk_bytes":1048576})
        stopped=queue.enqueue_stop("api-restore-fence-stop","vm-api-restore-fence","active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(stopped["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-fence","state":"stopped"})
        # Simulate loss of the authenticated source worker after its last stop acknowledgement.
        with __import__("sqlite3").connect(self.db) as db:
            db.execute("UPDATE workers SET status='offline' WHERE worker_id='active-x86'")
        body={"request_id":"api-restore-fence","source_vm_id":"vm-api-restore-fence",
              "blob_id":"not-needed-before-fence-check","image_id":"ubuntu-minimal",
              "target_worker":"active-x86"}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/restore",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)
        self.assertIn("live source worker",invalid.exception.read().decode())

    def test_restore_endpoint_rejects_worker_without_replica(self):
        self.pool.register("restore-no-replica",{"cpu":{"architecture":"x86_64"}},["fp4.vector_add"])
        self.pool.set_active_capacity(2)
        queue=VmCommandQueue(self.db)
        created=queue.enqueue_create("api-restore-no-replica-create","ubuntu-minimal","x86_64",target_worker="active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(created["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-no-replica","state":"running","disk_bytes":1048576})
        stopped=queue.enqueue_stop("api-restore-no-replica-stop","vm-api-restore-no-replica","active-x86")
        lease=queue.claim("active-x86","x86_64")
        queue.finish(stopped["command_id"],"active-x86",lease["lease_token"],
                     {"vm_id":"vm-api-restore-no-replica","state":"stopped"})
        with __import__("sqlite3").connect(self.db) as db:
            db.execute("CREATE TABLE vm_checkpoint_replications(command_id TEXT PRIMARY KEY,blob_id TEXT NOT NULL,source_worker TEXT NOT NULL,replica_workers_json TEXT NOT NULL,sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL,guest_architecture TEXT NOT NULL,state TEXT NOT NULL,error TEXT,updated_at REAL NOT NULL)")
            db.execute("INSERT INTO vm_checkpoint_replications VALUES(?,?,?,?,?,?,?,'complete',NULL,?)",
                ("checkpoint-api-restore-2","vm-api-restore-blob-2","active-x86",'["another-worker"]',
                 "f"*64,1048576,"x86_64",__import__("time").time()))
        body={"request_id":"api-restore-no-replica","source_vm_id":"vm-api-restore-no-replica",
              "blob_id":"vm-api-restore-blob-2","image_id":"ubuntu-minimal",
              "target_worker":"restore-no-replica"}
        with self.assertRaises(urllib.error.HTTPError) as invalid:
            self.request("/api/vms/restore",body,"unit-test-secret")
        self.assertEqual(invalid.exception.code,400)
if __name__=="__main__": unittest.main(verbosity=2)
