#!/usr/bin/env python3
import tempfile, time, unittest
from pathlib import Path
from vm_control import VmCommandError, VmCommandQueue

class VmCommandQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.queue=VmCommandQueue(Path(self.temp.name)/"pool.sqlite3",lease_seconds=5,max_attempts=2)
    def tearDown(self): self.temp.cleanup()
    def test_worker_execution_epochs_are_durable_monotonic_and_replay_safe(self):
        first=self.queue.acquire_execution_lease("worker-epoch",ttl_seconds=30)
        self.assertEqual(first["epoch"],1)
        self.assertEqual(first["sequence"],1)
        with self.assertRaises(VmCommandError):
            self.queue.acquire_execution_lease("worker-epoch",ttl_seconds=30)
        renewed=self.queue.renew_execution_lease("worker-epoch",first["epoch"],first["lease_id"],ttl_seconds=30)
        self.assertEqual(renewed["sequence"],2)
        restarted=VmCommandQueue(self.queue.database,lease_seconds=5,max_attempts=2)
        renewed_again=restarted.renew_execution_lease("worker-epoch",first["epoch"],first["lease_id"],ttl_seconds=30)
        self.assertEqual(renewed_again["sequence"],3)
        with restarted._connect() as db:
            db.execute("UPDATE vm_worker_execution_leases SET expires_at=? WHERE worker_id=?",
                       (time.time()-1,"worker-epoch"))
        second=restarted.acquire_execution_lease("worker-epoch",ttl_seconds=30)
        self.assertEqual(second["epoch"],2)
        with self.assertRaises(VmCommandError):
            restarted.renew_execution_lease("worker-epoch",first["epoch"],first["lease_id"])
        restarted.revoke_execution_lease("worker-epoch",second["epoch"],second["lease_id"])
        with self.assertRaises(VmCommandError):
            restarted.renew_execution_lease("worker-epoch",second["epoch"],second["lease_id"])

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
    def test_expired_vm_command_lease_is_quarantined_not_replayed(self):
        queued=self.queue.enqueue_create("expired-create","ubuntu-minimal","x86_64",
                                         target_worker="worker-a")
        self.queue.claim("worker-a","x86_64")
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET lease_until=? WHERE command_id=?",
                       (time.time()-1,queued["command_id"]))
        self.assertIsNone(self.queue.claim("worker-a","x86_64"))
        state=self.queue.get(queued["command_id"])
        self.assertEqual(state["state"],"uncertain")
        self.assertIn("reconciliation required",state["error"])
        self.assertEqual(state["attempts"],1)
        self.assertIsNone(self.queue.claim("worker-a","x86_64"))

    def _uncertain_create(self,request_id="reconcile-create"):
        queued=self.queue.enqueue_create(request_id,"ubuntu-minimal","x86_64",target_worker="worker-a")
        self.queue.claim("worker-a","x86_64")
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET state='uncertain',lease_token=NULL,lease_until=NULL WHERE command_id=?",
                       (queued["command_id"],))
        return queued

    def test_uncertain_reconciliation_poll_is_worker_scoped_and_cooldown_limited(self):
        queued=self._uncertain_create("reconcile-poll")
        self.assertEqual(self.queue.uncertain_for_worker("worker-b"),[])
        self.assertEqual(self.queue.uncertain_for_worker("worker-a"),[])
        # Make it eligible as if the quarantine had aged through its retry window.
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET updated_at=? WHERE command_id=?",
                       (time.time()-31,queued["command_id"]))
        rows=self.queue.uncertain_for_worker("worker-a")
        self.assertEqual([row["command_id"] for row in rows],[queued["command_id"]])

    def test_uncertain_create_completed_evidence_updates_inventory(self):
        queued=self._uncertain_create()
        vm_id="vm-"+queued["command_id"].removeprefix("vmcmd-")
        done=self.queue.resolve_uncertain(queued["command_id"],"worker-a",
            {"outcome":"completed","result":{"vm_id":vm_id,"state":"running","disk_bytes":1048576}})
        self.assertEqual(done["state"],"completed")
        self.assertEqual(self.queue.list_instances()[0]["vm_id"],vm_id)

    def test_uncertain_create_not_executed_can_be_requeued_only_by_owner(self):
        queued=self._uncertain_create("reconcile-absent")
        evidence={"outcome":"not_executed","reason":"manager record and disk absent"}
        with self.assertRaises(VmCommandError):
            self.queue.resolve_uncertain(queued["command_id"],"worker-b",evidence)
        done=self.queue.resolve_uncertain(queued["command_id"],"worker-a",evidence)
        self.assertEqual(done["state"],"queued")
        self.assertEqual(done["attempts"],1)

    def test_uncertain_create_ambiguous_stays_quarantined(self):
        queued=self._uncertain_create("reconcile-ambiguous")
        done=self.queue.resolve_uncertain(queued["command_id"],"worker-a",
            {"outcome":"ambiguous","reason":"partial disk exists"})
        self.assertEqual(done["state"],"uncertain")
        self.assertIsNone(self.queue.claim("worker-a","x86_64"))

    def test_uncertain_create_rejects_wrong_deterministic_vm_identity(self):
        queued=self._uncertain_create("reconcile-wrong-id")
        with self.assertRaises(VmCommandError):
            self.queue.resolve_uncertain(queued["command_id"],"worker-a",
                {"outcome":"completed","result":{"vm_id":"vm-forged","state":"running","disk_bytes":1024}})
        self.assertEqual(self.queue.get(queued["command_id"])["state"],"uncertain")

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

    def test_restore_requires_stopped_source_and_records_verified_destination(self):
        create=self.queue.enqueue_create("restore-source-create","ubuntu-minimal","x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-source-restore","state":"running","disk_bytes":1048576})
        with self.assertRaises(VmCommandError):
            self.queue.enqueue_restore("restore-too-early","vm-source-restore","blob-restore","ubuntu-minimal",
                                       "x86_64","worker-b")
        stop=self.queue.enqueue_stop("restore-source-stop","vm-source-restore","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-source-restore","state":"stopped"})
        checkpoint=self.queue.enqueue_checkpoint("restore-source-checkpoint","vm-source-restore","worker-a",65536)
        lease=self.queue.claim("worker-a","x86_64")
        digest="c"*64
        self.queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],
            {"vm_id":"vm-source-restore","blob_id":"blob-restore","sha256":digest,
             "size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        queued=self.queue.enqueue_restore("restore-good","vm-source-restore","blob-restore","ubuntu-minimal",
                                          "x86_64","worker-b")
        self.assertEqual(queued["operation"],"restore")
        self.assertEqual(queued["target_worker"],"worker-b")
        lease=self.queue.claim("worker-b","x86_64")
        result={"vm_id":"vm-"+queued["command_id"].removeprefix("vmcmd-"),"source_vm_id":"vm-source-restore",
                "blob_id":"blob-restore","worker_architecture":"x86_64",
                "guest_architecture":"x86_64","disk_bytes":1048576,"sha256":digest,
                "verified":True,"guest_boot_verified":True,"state":"running","network":"none"}
        done=self.queue.finish(queued["command_id"],"worker-b",lease["lease_token"],result)
        self.assertEqual(done["state"],"completed")
        rows={x["vm_id"]:x for x in self.queue.list_instances()}
        self.assertEqual(rows["vm-source-restore"]["state"],"stopped")
        self.assertEqual(rows[result["vm_id"]]["worker_id"],"worker-b")
        self.assertEqual(rows[result["vm_id"]]["state"],"running")

    def test_restore_rejects_unverified_or_wrong_architecture_result(self):
        create=self.queue.enqueue_create("restore-bad-create","ubuntu-minimal","x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-source-bad","state":"running","disk_bytes":1048576})
        stop=self.queue.enqueue_stop("restore-bad-stop","vm-source-bad","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-source-bad","state":"stopped"})
        queued=self.queue.enqueue_restore("restore-bad","vm-source-bad","blob-bad","ubuntu-minimal",
                                          "x86_64","worker-b")
        lease=self.queue.claim("worker-b","x86_64")
        invalid={"vm_id":"vm-recovered-bad","source_vm_id":"vm-source-bad","blob_id":"blob-bad",
                 "worker_architecture":"aarch64","guest_architecture":"x86_64",
                 "disk_bytes":1048576,"sha256":"d"*64,"verified":False,"guest_boot_verified":False,
                 "state":"running","network":"none"}
        with self.assertRaises(VmCommandError):
            self.queue.finish(queued["command_id"],"worker-b",lease["lease_token"],invalid)
        self.assertEqual(self.queue.get(queued["command_id"])["state"],"leased")

    def test_expired_side_effect_remains_quarantined_after_controller_restart(self):
        queued=self.queue.enqueue_create("restart-expired-create","ubuntu-minimal","x86_64",
                                         target_worker="worker-a")
        self.queue.claim("worker-a","x86_64")
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET lease_until=? WHERE command_id=?",
                       (time.time()-1,queued["command_id"]))

        # A fresh queue object models controller process restart against the same durable DB.
        restarted=VmCommandQueue(self.queue.database,lease_seconds=5,max_attempts=2)
        self.assertIsNone(restarted.claim("worker-a","x86_64"))
        after_restart=restarted.get(queued["command_id"])
        self.assertEqual(after_restart["state"],"uncertain")
        self.assertEqual(after_restart["attempts"],1)

        # Reopening the controller again must not replay the side effect.
        second_restart=VmCommandQueue(self.queue.database,lease_seconds=5,max_attempts=2)
        self.assertIsNone(second_restart.claim("worker-a","x86_64"))
        self.assertEqual(second_restart.get(queued["command_id"])["state"],"uncertain")


    def _uncertain_restore_with_checkpoint(self,request_suffix="reconcile"):
        source_id="vm-source-"+request_suffix
        create=self.queue.enqueue_create("restore-reconcile-create-"+request_suffix,"ubuntu-minimal",
                                         "x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":source_id,"state":"running","disk_bytes":1048576})
        stop=self.queue.enqueue_stop("restore-reconcile-stop-"+request_suffix,source_id,"worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":source_id,"state":"stopped"})
        checkpoint=self.queue.enqueue_checkpoint("restore-reconcile-checkpoint-"+request_suffix,
                                                 source_id,"worker-a",65536)
        lease=self.queue.claim("worker-a","x86_64")
        digest="e"*64
        self.queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],
            {"vm_id":source_id,"blob_id":"checkpoint-"+request_suffix,"sha256":digest,
             "size_bytes":1048576,"guest_architecture":"x86_64","verified":True})
        restore=self.queue.enqueue_restore("restore-reconcile-request-"+request_suffix,source_id,
            "checkpoint-"+request_suffix,"ubuntu-minimal","x86_64","worker-b")
        lease=self.queue.claim("worker-b","x86_64")
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET state='uncertain',lease_token=NULL,lease_until=NULL WHERE command_id=?",
                       (restore["command_id"],))
        return restore,digest,source_id

    def _leased_restore_from_checkpoint(self,request_suffix):
        restore,digest,source_id=self._uncertain_restore_with_checkpoint(request_suffix)
        token="normal-restore-lease-token"
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET state='leased',lease_token=?,lease_until=? WHERE command_id=?",
                       (token,time.time()+30,restore["command_id"]))
        vm_id="vm-"+restore["command_id"].removeprefix("vmcmd-")
        result={"vm_id":vm_id,"source_vm_id":source_id,"blob_id":"checkpoint-"+request_suffix,
            "worker_architecture":"x86_64","guest_architecture":"x86_64","disk_bytes":1048576,
            "sha256":digest,"verified":True,"guest_boot_verified":True,"state":"running","network":"none"}
        return restore,token,result,digest

    def test_normal_restore_completion_is_bound_to_checkpoint_and_command_identity(self):
        restore,token,result,digest=self._leased_restore_from_checkpoint("normal-valid")
        done=self.queue.finish(restore["command_id"],"worker-b",token,result)
        self.assertEqual(done["state"],"completed")
        instances={item["vm_id"]:item for item in self.queue.list_instances()}
        self.assertEqual(instances[result["vm_id"]]["state"],"running")
        self.assertEqual(instances[result["vm_id"]]["worker_id"],"worker-b")

        restore,token,result,digest=self._leased_restore_from_checkpoint("normal-bad-digest")
        result["sha256"]="f"*64
        with self.assertRaises(VmCommandError):
            self.queue.finish(restore["command_id"],"worker-b",token,result)
        self.assertEqual(self.queue.get(restore["command_id"])["state"],"leased")

        restore,token,result,digest=self._leased_restore_from_checkpoint("normal-wrong-id")
        result["vm_id"]="vm-not-derived-from-command"
        with self.assertRaises(VmCommandError):
            self.queue.finish(restore["command_id"],"worker-b",token,result)
        self.assertEqual(self.queue.get(restore["command_id"])["state"],"leased")

        restore,token,result,digest=self._leased_restore_from_checkpoint("normal-wrong-size")
        result["disk_bytes"]+=4096
        with self.assertRaises(VmCommandError):
            self.queue.finish(restore["command_id"],"worker-b",token,result)
        self.assertEqual(self.queue.get(restore["command_id"])["state"],"leased")

    def test_uncertain_restore_completed_evidence_requires_checkpoint_digest(self):
        restore,digest,source_id=self._uncertain_restore_with_checkpoint("valid")
        vm_id="vm-"+restore["command_id"].removeprefix("vmcmd-")
        result={"vm_id":vm_id,"source_vm_id":source_id,"blob_id":"checkpoint-valid",
            "worker_architecture":"x86_64","guest_architecture":"x86_64","disk_bytes":1048576,
            "sha256":digest,"verified":True,"guest_boot_verified":True,"state":"running","network":"none"}
        done=self.queue.resolve_uncertain(restore["command_id"],"worker-b",
                                          {"outcome":"completed","result":result})
        self.assertEqual(done["state"],"completed")
        instances={item["vm_id"]:item for item in self.queue.list_instances()}
        self.assertEqual(instances[source_id]["state"],"stopped")
        self.assertEqual(instances[vm_id]["worker_id"],"worker-b")
        self.assertEqual(instances[vm_id]["state"],"running")

    def test_uncertain_restore_is_never_requeued_from_absence_claim(self):
        restore,digest,source_id=self._uncertain_restore_with_checkpoint("absence")
        with self.assertRaises(VmCommandError):
            self.queue.resolve_uncertain(restore["command_id"],"worker-b",
                {"outcome":"not_executed","reason":"manager record and disk absent"})
        self.assertEqual(self.queue.get(restore["command_id"])["state"],"uncertain")
        self.assertIsNone(self.queue.claim("worker-b","x86_64"))

    def test_uncertain_restore_rejects_digest_not_in_checkpoint_record(self):
        restore,digest,source_id=self._uncertain_restore_with_checkpoint("bad-digest")
        vm_id="vm-"+restore["command_id"].removeprefix("vmcmd-")
        result={"vm_id":vm_id,"source_vm_id":source_id,"blob_id":"checkpoint-bad-digest",
            "worker_architecture":"x86_64","guest_architecture":"x86_64","disk_bytes":1048576,
            "sha256":"f"*64,"verified":True,"guest_boot_verified":True,"state":"running","network":"none"}
        with self.assertRaises(VmCommandError):
            self.queue.resolve_uncertain(restore["command_id"],"worker-b",
                                         {"outcome":"completed","result":result})
        self.assertEqual(self.queue.get(restore["command_id"])["state"],"uncertain")

    def test_uncertain_restore_stays_quarantined_after_controller_restart(self):
        create=self.queue.enqueue_create("restore-restart-source","ubuntu-minimal","x86_64",
                                         target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-restore-restart-source","state":"running","disk_bytes":1048576})
        stop=self.queue.enqueue_stop("restore-restart-stop","vm-restore-restart-source","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-restore-restart-source","state":"stopped"})
        restore=self.queue.enqueue_restore("restore-restart-request","vm-restore-restart-source",
            "checkpoint-restart","ubuntu-minimal","x86_64","worker-b")
        lease=self.queue.claim("worker-b","x86_64")
        with self.queue._connect() as db:
            db.execute("UPDATE vm_commands SET lease_until=? WHERE command_id=?",
                       (time.time()-1,restore["command_id"]))

        restarted=VmCommandQueue(self.queue.database,lease_seconds=5,max_attempts=2)
        self.assertIsNone(restarted.claim("worker-b","x86_64"))
        uncertain=restarted.get(restore["command_id"])
        self.assertEqual(uncertain["state"],"uncertain")
        with self.assertRaises(VmCommandError):
            restarted.resolve_uncertain(restore["command_id"],"worker-b",
                {"outcome":"completed","result":{}})
        self.assertEqual(restarted.get(restore["command_id"])["state"],"uncertain")
        reopened=VmCommandQueue(self.queue.database,lease_seconds=5,max_attempts=2)
        self.assertIsNone(reopened.claim("worker-b","x86_64"))
        self.assertEqual(reopened.get(restore["command_id"])["state"],"uncertain")

if __name__=="__main__": unittest.main(verbosity=2)
