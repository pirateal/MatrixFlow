#!/usr/bin/env python3
import tempfile, unittest
from pathlib import Path
from vm_control import VmCommandError, VmCommandQueue

class VmCommandQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.queue=VmCommandQueue(Path(self.temp.name)/"pool.sqlite3",lease_seconds=5,max_attempts=2)
    def tearDown(self): self.temp.cleanup()
    def test_create_is_idempotent_and_claim_is_architecture_bound(self):
        first=self.queue.enqueue_create("request-001","ubuntu-minimal","x86_64",target_worker=None)
        again=self.queue.enqueue_create("request-001","ubuntu-minimal","x86_64",target_worker=None)
        self.assertEqual(first["command_id"],again["command_id"])
        self.assertIsNone(self.queue.claim("arm-worker","aarch64"))
        lease=self.queue.claim("x86-worker","x86_64")
        self.assertEqual(lease["target_worker"],"x86-worker")
        self.assertEqual(lease["state"],"leased")
        done=self.queue.finish(lease["command_id"],"x86-worker",lease["lease_token"],
                               {"vm_id":"vm-test","state":"running"})
        self.assertEqual(done["state"],"completed")
        instance=self.queue.list_instances()[0]
        self.assertEqual(instance["vm_id"],"vm-test")
        self.assertEqual(instance["worker_id"],"x86-worker")
        stop=self.queue.enqueue_stop("request-stop-001","vm-test","x86-worker")
        stop_lease=self.queue.claim("x86-worker","x86_64")
        self.queue.finish(stop["command_id"],"x86-worker",stop_lease["lease_token"],
                          {"vm_id":"vm-test","state":"stopped"})
        self.assertEqual(self.queue.list_instances()[0]["state"],"stopped")
    def test_lease_cannot_be_completed_by_another_worker(self):
        self.queue.enqueue_create("request-002","ubuntu-minimal","x86_64")
        lease=self.queue.claim("worker-a","x86_64")
        with self.assertRaises(VmCommandError):
            self.queue.finish(lease["command_id"],"worker-b",lease["lease_token"],{})
        with self.assertRaises(VmCommandError):
            self.queue.finish(lease["command_id"],"worker-a","wrong-token",{})
    def test_stop_is_bound_to_target_worker(self):
        queued=self.queue.enqueue_stop("request-003","vm-test","worker-a")
        self.assertIsNone(self.queue.claim("worker-b","x86_64"))
        lease=self.queue.claim("worker-a","aarch64")
        self.assertEqual(lease["command_id"],queued["command_id"])
        self.assertEqual(lease["operation"],"stop")
    def test_schema_rejects_unbounded_or_unsafe_requests(self):
        for index,kwargs in enumerate((
            {"image_id":"../host","architecture":"x86_64"},
            {"image_id":"image","architecture":"mips"},
            {"image_id":"image","architecture":"x86_64","vcpus":99},
            {"image_id":"image","architecture":"x86_64","memory_mb":999999},
            {"image_id":"image","architecture":"x86_64","acceleration":"shell"},
        )):
            with self.assertRaises(VmCommandError):
                self.queue.enqueue_create("bad-"+str(index),**kwargs)
    def test_worker_heartbeat_reconciles_running_stopped_and_missing_vms(self):
        for request_id in ("heartbeat-a","heartbeat-b"):
            queued=self.queue.enqueue_create(request_id,"ubuntu-minimal","x86_64",target_worker="worker-a")
            lease=self.queue.claim("worker-a","x86_64")
            self.queue.finish(queued["command_id"],"worker-a",lease["lease_token"],
                {"vm_id":"vm-"+request_id,"state":"running","disk_bytes":1048576})
        report=self.queue.report_worker_state("worker-a",[
            {"vm_id":"vm-heartbeat-a","state":"stopped","disk_bytes":2097152}])
        self.assertEqual(report,{"worker_id":"worker-a","updated":1,"missing":1})
        rows={row["vm_id"]:row for row in self.queue.list_instances()}
        self.assertEqual(rows["vm-heartbeat-a"]["state"],"stopped")
        self.assertEqual(rows["vm-heartbeat-a"]["disk_bytes"],2097152)
        self.assertEqual(rows["vm-heartbeat-b"]["state"],"lost")
        self.assertIsNotNone(rows["vm-heartbeat-a"]["worker_seen_at"])
    def test_worker_heartbeat_rejects_duplicate_or_unbounded_entries(self):
        bad=[
            [{"vm_id":"vm-a","state":"running","disk_bytes":1},
             {"vm_id":"vm-a","state":"stopped","disk_bytes":1}],
            [{"vm_id":"vm-a","state":"running","disk_bytes":3*1024*1024*1024}],
            [{"vm_id":"../escape","state":"running","disk_bytes":1}],
            [{"vm_id":"vm-a","state":"starting","disk_bytes":1}],
        ]
        for entries in bad:
            with self.assertRaises(VmCommandError):
                self.queue.report_worker_state("worker-a",entries)
    def test_request_id_cannot_be_reused_for_different_operation(self):
        first=self.queue.enqueue_create("same-id","ubuntu-minimal","x86_64")
        second=self.queue.enqueue_stop("same-id","vm-other","worker-a")
        self.assertEqual(first["command_id"],second["command_id"])
        self.assertEqual(second["operation"],"create")
    def test_checkpoint_command_requires_stopped_vm_owned_by_worker(self):
        create=self.queue.enqueue_create("checkpoint-create","ubuntu-minimal","x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-checkpoint","state":"running","disk_bytes":1048576})
        checkpoint=self.queue.enqueue_checkpoint("checkpoint-running","vm-checkpoint","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        with self.assertRaises(VmCommandError):
            self.queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],
                {"vm_id":"vm-checkpoint","blob_id":"vm-disk-a","sha256":"a"*64,
                 "size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        self.queue.fail(checkpoint["command_id"],"worker-a",lease["lease_token"],"running VM")

    def test_checkpoint_command_accepts_verified_stopped_vm(self):
        create=self.queue.enqueue_create("checkpoint-create-2","ubuntu-minimal","x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-checkpoint-2","state":"running","disk_bytes":1048576})
        stop=self.queue.enqueue_stop("checkpoint-stop-2","vm-checkpoint-2","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-checkpoint-2","state":"stopped"})
        checkpoint=self.queue.enqueue_checkpoint("checkpoint-good-2","vm-checkpoint-2","worker-a",65536)
        lease=self.queue.claim("worker-a","x86_64")
        done=self.queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],
            {"vm_id":"vm-checkpoint-2","blob_id":"vm-disk-checkpoint-2","sha256":"b"*64,
             "size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        self.assertEqual(done["state"],"completed")
        self.assertEqual(done["operation"],"checkpoint")

if __name__=="__main__": unittest.main(verbosity=2)
