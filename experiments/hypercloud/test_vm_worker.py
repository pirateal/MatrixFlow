#!/usr/bin/env python3
import tempfile, unittest, os
from pathlib import Path
from unittest.mock import patch
from vm_worker import VmWorkerExecutor
from microvm_manager import MicroVmManager
from blob_store import BlobStore
from storage_service import STORAGE_OPEN, StorageClient, StorageNode
from vm_disk_checkpoint import CHECKPOINT_KIND
from vm_replica_restore import GUEST_READY_MARKER
import hashlib, socket, threading

class FakeManager:
    def __init__(self,*args,**kwargs): self.started=[]; self.stopped=[]; self.status_records={}
    def start(self,spec):
        self.started.append(spec)
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        self.log_path.write_text(GUEST_READY_MARKER)
        return {"vm_id":spec["vm_id"],"state":"running","running":True,"log_path":str(self.log_path)}
    def stop(self,vm_id):
        self.stopped.append(vm_id)
        return {"vm_id":vm_id,"state":"stopped"}
    def list(self):
        return [{"vm_id":"vm-live","running":True,"spec":{"disk_path":str(self.disk_path)}}]
    def status(self,vm_id):
        if vm_id not in self.status_records: raise KeyError(vm_id)
        return self.status_records[vm_id]

class VmWorkerExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        image=self.root/"images"/"test-image"; image.mkdir(parents=True)
        (image/"kernel").write_bytes(b"kernel")
        (image/"initramfs").write_bytes(b"initramfs")
        (image/"disk.raw").write_bytes(b"x"*(1024*1024))
        self.fake=FakeManager(); self.fake.disk_path=self.root/"state"/"vm-live.raw"
        self.fake.log_path=self.root/"logs"/"vm.serial.log"
        (self.root/"state").mkdir(exist_ok=True)
        self.fake.disk_path.write_bytes(b"x"*4096)
        self.patch=patch("vm_worker.MicroVmManager",return_value=self.fake); self.patch.start()
        self.executor=VmWorkerExecutor(self.root/"images",self.root/"state",
            self.root/"db.sqlite",self.root/"logs")
    def tearDown(self): self.patch.stop(); self.temp.cleanup()
    def test_native_vmm_worker_runs_fixed_guest_and_destroys_vm(self):
        class FakeNative:
            def __init__(self):
                self.calls=[]
            def create_vm(self):
                self.calls.append(("create",))
                return 77
            def run_demo_guest(self,vm_id):
                self.calls.append(("run",vm_id))
                return {"value":42,"exits":2}
            def destroy_vm(self,vm_id):
                self.calls.append(("destroy",vm_id))
        fake=FakeNative()
        self.executor.native_vmm_client=fake
        result=self.executor.native_vmm_run_demo_guest()
        self.assertEqual(result,{"value":42,"exits":2})
        self.assertEqual(fake.calls,[("create",),("run",77),("destroy",77)])

    def test_native_vmm_worker_cleans_up_vm_when_guest_run_fails(self):
        class FakeNative:
            def __init__(self):
                self.destroyed=[]
            def create_vm(self):
                return 88
            def run_demo_guest(self,vm_id):
                raise RuntimeError("simulated guest failure")
            def destroy_vm(self,vm_id):
                self.destroyed.append(vm_id)
        fake=FakeNative()
        self.executor.native_vmm_client=fake
        with self.assertRaisesRegex(RuntimeError,"simulated guest failure"):
            self.executor.native_vmm_run_demo_guest()
        self.assertEqual(fake.destroyed,[88])

    def test_lease_stop_path_terminates_real_managed_qemu_process_group(self):
        root=self.root/"real-lease-stop"
        root.mkdir()
        kernel=root/"kernel"; kernel.write_bytes(b"kernel")
        initrd=root/"initrd"; initrd.write_bytes(b"initrd")
        disk=root/"disk.raw"; disk.write_bytes(b"x"*(1024*1024))
        fake_qemu=root/("qemu-system-"+self._arch())
        fake_qemu.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n")
        fake_qemu.chmod(0o755)
        with patch("vm_worker.MicroVmManager",side_effect=lambda database,log_root,**kw:
                   MicroVmManager(database,log_root,qemu_binary=str(fake_qemu),
                                  host_architecture=self._arch(),stop_grace_seconds=1,**kw)):
            executor=VmWorkerExecutor(self.root/"images",root/"state",root/"worker.sqlite3",root/"worker-logs")
        manager=executor.manager
        spec={"vm_id":"lease-watchdog-real","architecture":self._arch(),"vcpus":1,"memory_mb":128,
              "kernel_path":str(kernel),"initramfs_path":str(initrd),"disk_path":str(disk),
              "acceleration":"tcg","timeout_seconds":90,"network":"none"}
        manager.start(spec)
        self.assertTrue(manager.status(spec["vm_id"])["running"])
        stopped=executor.stop_all_for_lease_expiry()
        self.assertTrue(stopped["complete"],stopped)
        self.assertFalse(manager.status(spec["vm_id"])["running"])

    def test_lease_expiry_stops_all_running_guests_and_reports_failures(self):
        result=self.executor.stop_all_for_lease_expiry()
        self.assertEqual(result["stopped"],["vm-live"])
        self.assertTrue(result["complete"])
        self.assertEqual(self.fake.stopped,["vm-live"])

        self.fake.stopped.clear()
        self.fake.stop=lambda vm_id: (_ for _ in ()).throw(RuntimeError("stop failed"))
        failed=self.executor.stop_all_for_lease_expiry()
        self.assertFalse(failed["complete"])
        self.assertEqual(failed["failures"][0]["vm_id"],"vm-live")

    def test_reconcile_create_requires_running_guest_and_serial_proof(self):
        command={"command_id":"vmcmd-0123456789abcdef","operation":"create",
            "payload":{"image_id":"test-image","architecture":self._arch(),"vcpus":1,
                       "memory_mb":256,"acceleration":"tcg","timeout_seconds":120}}
        vm_id="vm-0123456789abcdef"; disk=self.root/"state"/(vm_id+".raw")
        disk.write_bytes(b"x"*4096)
        log=self.root/"logs"/"vm.serial.log"; log.parent.mkdir(exist_ok=True)
        log.write_text(GUEST_READY_MARKER)
        self.fake.status_records[vm_id]={"vm_id":vm_id,"state":"running","running":True,
            "log_path":str(log),"spec":{"architecture":self._arch(),"vcpus":1,"memory_mb":256,
            "acceleration":"tcg","network":"none","disk_path":str(disk)}}
        result=self.executor.reconcile(command)
        self.assertEqual(result["outcome"],"completed")
        self.assertTrue(result["result"]["guest_boot_verified"])
        self.fake.status_records[vm_id]["running"]=False
        self.fake.status_records[vm_id]["state"]="stopped"
        self.assertEqual(self.executor.reconcile(command)["outcome"],"ambiguous")

    def test_reconcile_missing_vm_with_partial_disk_is_ambiguous(self):
        command={"command_id":"vmcmd-0123456789abcdef","operation":"create",
            "payload":{"image_id":"test-image","architecture":self._arch(),"vcpus":1,
                       "memory_mb":256,"acceleration":"tcg","timeout_seconds":120}}
        (self.root/"state"/"vm-0123456789abcdef.raw").write_bytes(b"partial")
        self.assertEqual(self.executor.reconcile(command)["outcome"],"ambiguous")

    def test_reconcile_missing_vm_and_disk_proves_not_executed(self):
        command={"command_id":"vmcmd-0123456789abcdef","operation":"create",
            "payload":{"image_id":"test-image","architecture":self._arch(),"vcpus":1,
                       "memory_mb":256,"acceleration":"tcg","timeout_seconds":120}}
        self.assertEqual(self.executor.reconcile(command)["outcome"],"not_executed")

    def test_reconcile_stop_requires_explicit_stopped_manager_record(self):
        command={"command_id":"vmcmd-0123456789abcdef","operation":"stop",
                 "payload":{"vm_id":"vm-existing"}}
        self.fake.status_records["vm-existing"]={"vm_id":"vm-existing","state":"stopped","running":False}
        self.assertEqual(self.executor.reconcile(command)["outcome"],"completed")
        self.fake.status_records["vm-existing"]["state"]="running"
        self.fake.status_records["vm-existing"]["running"]=True
        self.assertEqual(self.executor.reconcile(command)["outcome"],"ambiguous")

    def test_reconcile_restore_verifies_checkpoint_disk_and_guest(self):
        data=b"r"*(1024*1024)
        digest=hashlib.sha256(data).hexdigest()
        vm_id="vm-0123456789abcdef"
        disk=self.root/"state"/(vm_id+".raw")
        disk.write_bytes(data)
        log=self.root/"logs"/"restored.serial.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(GUEST_READY_MARKER)
        arch=self._arch()
        payload={"source_vm_id":"vm-source","blob_id":"checkpoint-a","image_id":"test-image",
                 "architecture":arch,"vcpus":1,"memory_mb":256,"acceleration":"tcg","timeout_seconds":120}
        self.fake.status_records[vm_id]={"vm_id":vm_id,"state":"running","running":True,
            "log_path":str(log),"spec":{"architecture":arch,"vcpus":1,"memory_mb":256,
            "acceleration":"tcg","timeout_seconds":120,"network":"none","disk_path":str(disk),
            "kernel_path":str(self.root/"images"/"test-image"/"kernel"),
            "initramfs_path":str(self.root/"images"/"test-image"/"initramfs")}}
        class VerifiedStorage:
            def manifest(inner,self_blob):
                return {"complete":True,"total_size":len(data),"metadata":{
                    "kind":CHECKPOINT_KIND,"source_vm_id":"vm-source","guest_architecture":arch,
                    "size_bytes":len(data),"disk_sha256":digest}}
            def verify(inner,self_blob):
                return {"verified":True,"sha256":digest,"size_bytes":len(data)}
        self.executor.set_storage_client(VerifiedStorage())
        result=self.executor.reconcile({"command_id":"vmcmd-0123456789abcdef",
                                        "operation":"restore","payload":payload})
        self.assertEqual(result["outcome"],"completed")
        self.assertEqual(result["result"]["sha256"],digest)
        self.assertTrue(result["result"]["guest_boot_verified"])
        record=self.fake.status_records[vm_id]
        record["spec"]["vcpus"]=2
        self.assertEqual(self.executor.reconcile({"command_id":"vmcmd-0123456789abcdef",
            "operation":"restore","payload":payload})["outcome"],"ambiguous")
        record["spec"]["vcpus"]=1
        disk.write_bytes(b"x"*len(data))
        self.assertEqual(self.executor.reconcile({"command_id":"vmcmd-0123456789abcdef",
            "operation":"restore","payload":payload})["outcome"],"ambiguous")
        disk.unlink()
        external=self.root/"external-disk.raw"
        external.write_bytes(data)
        disk.symlink_to(external)
        self.assertEqual(self.executor.reconcile({"command_id":"vmcmd-0123456789abcdef",
            "operation":"restore","payload":payload})["outcome"],"ambiguous")

    def test_reconcile_restore_stays_ambiguous_without_verified_storage(self):
        vm_id="vm-0123456789abcdef"
        payload={"source_vm_id":"vm-source","blob_id":"checkpoint-a","image_id":"test-image",
                 "architecture":self._arch(),"vcpus":1,"memory_mb":256,"acceleration":"tcg","timeout_seconds":120}
        self.fake.status_records[vm_id]={"vm_id":vm_id,"state":"running","running":True,"spec":{}}
        self.assertEqual(self.executor.reconcile({"command_id":"vmcmd-0123456789abcdef",
            "operation":"restore","payload":payload})["outcome"],"ambiguous")

    def test_create_resolves_local_image_and_clones_disk(self):
        result=self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"create",
            "payload":{"image_id":"test-image","architecture":self._arch(),"vcpus":1,"memory_mb":256,
                       "acceleration":"tcg","timeout_seconds":120}})
        self.assertEqual(result["state"],"running")
        self.assertEqual(len(self.fake.started),1)
        spec=self.fake.started[0]
        self.assertTrue(Path(spec["disk_path"]).is_file())
        self.assertNotEqual(spec["disk_path"],str(self.root/"images"/"test-image"/"disk.raw"))
        self.assertEqual(spec["network"],"none")
    def test_inventory_reports_only_safe_vm_state(self):
        result=self.executor.inventory()
        self.assertEqual(result,[{"vm_id":"vm-live","state":"running","disk_bytes":4096}])
        self.assertNotIn("disk_path",result[0])
    def test_create_does_not_accept_host_paths(self):
        with self.assertRaises(ValueError):
            self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"create",
                "payload":{"image_id":"test-image","architecture":self._arch(),"kernel_path":"/etc/passwd"}})
    def test_unknown_image_is_rejected(self):
        with self.assertRaises(ValueError):
            self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"create",
                "payload":{"image_id":"missing","architecture":self._arch(),"vcpus":1,"memory_mb":256,
                           "acceleration":"tcg","timeout_seconds":120}})
    def test_image_symlink_is_rejected(self):
        image=self.root/"images"/"linked"; image.mkdir()
        (image/"kernel").symlink_to(self.root/"images"/"test-image"/"kernel")
        (image/"initramfs").write_bytes(b"i"); (image/"disk.raw").write_bytes(b"x"*(1024*1024))
        with self.assertRaises(ValueError): self.executor._image_files("linked")
    def test_stop_is_worker_local(self):
        result=self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"stop",
                                      "payload":{"vm_id":"vm-existing"}})
        self.assertEqual(result["state"],"stopped")
        self.assertEqual(self.fake.stopped,["vm-existing"])
    def test_checkpoint_command_stores_verified_stopped_vm_in_worker_blobstore(self):
        disk=self.root/"state"/"vm-checkpoint.raw"
        disk.write_bytes(bytes((i*17)%256 for i in range(1024*1024)))
        self.fake.status_records["vm-checkpoint"]={"vm_id":"vm-checkpoint","state":"stopped",
            "running":False,"spec":{"architecture":self._arch(),"disk_path":str(disk)}}
        result=self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"checkpoint",
            "payload":{"vm_id":"vm-checkpoint","chunk_size":65536}})
        self.assertTrue(result["verified"])
        self.assertEqual(result["size_bytes"],1024*1024)
        store=BlobStore(self.root/"storage")
        verified=store.verify_blob(result["blob_id"])
        self.assertEqual(verified["sha256"],result["sha256"])

    def test_checkpoint_command_rejects_running_vm(self):
        disk=self.root/"state"/"vm-running.raw"
        disk.write_bytes(b"x"*(1024*1024))
        self.fake.status_records["vm-running"]={"vm_id":"vm-running","state":"running",
            "running":True,"spec":{"architecture":self._arch(),"disk_path":str(disk)}}
        with self.assertRaises(Exception):
            self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"checkpoint",
                "payload":{"vm_id":"vm-running","chunk_size":65536}})
    @staticmethod
    def _arch():
        import vm_worker
        return vm_worker.host_arch()

    def test_restore_uses_storage_client_from_authenticated_session(self):
        arch=self._arch()
        data=bytes((i*13+5)%256 for i in range(1024*1024+9))
        digest=hashlib.sha256(data).hexdigest()
        store=BlobStore(self.root/"replica-store",chunk_size=65536)
        node=StorageNode("replica-worker",store)
        def opener():
            return node.route_open(STORAGE_OPEN)
        client=StorageClient("replica-worker",opener,timeout=5)
        source=self.root/"source.raw"; source.write_bytes(data)
        blob_id="restore-"+digest[:16]
        metadata={"kind":CHECKPOINT_KIND,"source_vm_id":"vm-source",
                  "guest_architecture":arch,"size_bytes":len(data),"disk_sha256":digest}
        client.upload_file(source,blob_id,metadata=metadata,chunk_size=65536)
        self.executor.set_storage_client(client)
        result=self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"restore",
            "payload":{"source_vm_id":"vm-source","blob_id":blob_id,"image_id":"test-image",
                       "architecture":arch,"vcpus":1,"memory_mb":256,
                       "acceleration":"tcg","timeout_seconds":120}})
        self.assertTrue(result["verified"])
        self.assertTrue(result["guest_boot_verified"])
        self.assertEqual(result["state"],"running")
        self.assertEqual(result["source_vm_id"],"vm-source")
        self.assertEqual(Path(self.fake.started[-1]["disk_path"]).read_bytes(),data)
        self.assertEqual(self.fake.started[-1]["network"],"none")

    def test_restore_requires_authenticated_storage_client(self):
        with self.assertRaises(ValueError):
            self.executor.execute({"command_id":"vmcmd-0123456789abcdef","operation":"restore",
                "payload":{"source_vm_id":"vm-source","blob_id":"blob","image_id":"test-image",
                           "architecture":self._arch(),"vcpus":1,"memory_mb":256,
                           "acceleration":"tcg","timeout_seconds":120}})

if __name__=="__main__": unittest.main(verbosity=2)
