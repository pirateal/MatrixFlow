#!/usr/bin/env python3
import hashlib, socket, tempfile, threading, unittest
from pathlib import Path
from blob_store import BlobStore
from storage_service import StorageClient, StorageNode
from vm_checkpoint_replication import VmCheckpointReplicator, VmCheckpointReplicationError
from vm_disk_checkpoint import CHECKPOINT_KIND
from vm_replica_restore import restore_and_start, GUEST_READY_MARKER

class VmCheckpointReplicationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.stores={name:BlobStore(self.root/name,chunk_size=65536) for name in ("source","replica-a","replica-b")}
        self.clients={}
        for name,store in self.stores.items():
            node=StorageNode(name,store)
            def opener(node=node):
                local,remote=socket.socketpair()
                threading.Thread(target=node._serve,args=(remote,),daemon=True).start()
                return local
            self.clients[name]=StorageClient(name,opener,timeout=5)
        self.database=self.root/"pool.sqlite3"
        self.disk=self.root/"vm.raw"
        self.data=bytes((i*29+7)%256 for i in range(1024*1024+73))
        self.disk.write_bytes(self.data)
        digest=hashlib.sha256(self.data).hexdigest()
        self.metadata={"kind":CHECKPOINT_KIND,"source_vm_id":"vm-source",
                       "guest_architecture":"x86_64","size_bytes":len(self.data),
                       "disk_sha256":digest}
        self.blob_id="vm-checkpoint-source-"+digest[:16]
        self.clients["source"].upload_file(self.disk,self.blob_id,metadata=self.metadata,chunk_size=65536)
        self.digest=digest
        self.replicator=VmCheckpointReplicator(self.database,self.clients,required_replicas=2)
    def tearDown(self): self.temp.cleanup()
    def test_replicates_to_two_storage_nodes_and_verifies_each_copy(self):
        receipt=self.replicator.replicate("command-1","source",self.blob_id,self.digest,
            len(self.data),"x86_64",["replica-a","replica-b"])
        self.assertEqual(receipt["state"],"complete")
        self.assertEqual(len(receipt["replica_acknowledgements"]),2)
        for node_id in ("replica-a","replica-b"):
            self.assertEqual(self.clients[node_id].verify(self.blob_id)["sha256"],self.digest)
            target=self.root/(node_id+"-restored.raw")
            result=self.clients[node_id].download_file(self.blob_id,target)
            self.assertTrue(result["verified"])
            self.assertEqual(target.read_bytes(),self.data)
    def test_completed_replication_is_idempotent(self):
        first=self.replicator.replicate("command-idempotent","source",self.blob_id,self.digest,
            len(self.data),"x86_64",["replica-a","replica-b"])
        second=self.replicator.replicate("command-idempotent","source",self.blob_id,self.digest,
            len(self.data),"x86_64",["replica-a","replica-b"])
        self.assertEqual(first["blob_id"],second["blob_id"])
        self.assertEqual(second["state"],"complete")
    def test_digest_mismatch_is_not_marked_complete(self):
        with self.assertRaises(VmCheckpointReplicationError):
            self.replicator.replicate("command-bad-digest","source",self.blob_id,"0"*64,
                len(self.data),"x86_64",["replica-a","replica-b"])
        self.assertEqual(self.replicator.get("command-bad-digest")["state"],"failed")
    def test_command_id_cannot_be_reused_for_different_checkpoint(self):
        self.replicator.replicate("command-immutable","source",self.blob_id,self.digest,
            len(self.data),"x86_64",["replica-a","replica-b"])
        with self.assertRaises(VmCheckpointReplicationError):
            self.replicator.replicate("command-immutable","source",self.blob_id,"0"*64,
                len(self.data),"x86_64",["replica-a","replica-b"])
    def test_replica_selection_must_be_distinct_and_exclude_source(self):
        with self.assertRaises(ValueError):
            self.replicator.replicate("command-bad-placement","source",self.blob_id,self.digest,
                len(self.data),"x86_64",["source","replica-a"])
    def test_non_vm_blob_is_rejected(self):
        ordinary=self.root/"ordinary.bin"; ordinary.write_bytes(b"x"*(1024*1024))
        self.clients["source"].upload_file(ordinary,"ordinary-blob",metadata={"kind":"ordinary"},chunk_size=65536)
        with self.assertRaises(VmCheckpointReplicationError):
            self.replicator.replicate("command-ordinary","source","ordinary-blob",
                hashlib.sha256(ordinary.read_bytes()).hexdigest(),ordinary.stat().st_size,
                "x86_64",["replica-a","replica-b"])


    def test_recovers_from_healthy_replica_when_source_and_other_replica_fail(self):
        receipt=self.replicator.replicate("command-degraded-replicas","source",self.blob_id,self.digest,
            len(self.data),"x86_64",["replica-a","replica-b"])
        self.assertEqual(receipt["state"],"complete")

        # Simulate a storage-node outage and independent on-disk corruption.
        source=self.clients["source"]
        source._open_stream=lambda: (_ for _ in ()).throw(ConnectionError("source offline"))
        with self.assertRaises(Exception):
            source.manifest(self.blob_id)
        manifest=self.clients["replica-a"].manifest(self.blob_id)
        first_chunk=manifest["chunks"][0]
        chunk_path=self.stores["replica-a"]._path(first_chunk["sha256"])
        chunk_path.write_bytes(b"corrupt replica payload")
        with self.assertRaises(Exception):
            self.clients["replica-a"].verify(self.blob_id)

        # The second copy remains independently verifiable and can restore the VM.
        self.assertEqual(self.clients["replica-b"].verify(self.blob_id)["sha256"],self.digest)
        image_root=self.root/"images"/"busybox-x86"
        image_root.mkdir(parents=True)
        (image_root/"kernel").write_bytes(b"kernel")
        (image_root/"initramfs").write_bytes(b"initramfs")
        class BootingManager:
            def __init__(self):
                self.specs=[]
                self.log_path=self.root/"restore.serial.log"
            def start(inner,self_spec):
                inner.specs.append(self_spec)
                inner.log_path.parent.mkdir(parents=True,exist_ok=True)
                inner.log_path.write_text(GUEST_READY_MARKER)
                return {"state":"running","running":True,"log_path":str(inner.log_path)}
            def status(inner,vm_id):
                return {"vm_id":vm_id,"state":"running","running":True}
            def stop(inner,vm_id):
                return {"vm_id":vm_id,"state":"stopped","running":False}
        manager=BootingManager()
        manager.root=self.root
        manager.log_path=self.root/"restore.serial.log"
        result=restore_and_start(storage_client=self.clients["replica-b"],manager=manager,
            image_root=self.root/"images",state_root=self.root/"recovered-state",
            blob_id=self.blob_id,source_vm_id="vm-source",new_vm_id="vm-recovered-degraded",
            image_id="busybox-x86",host_architecture="x86_64")
        self.assertTrue(result["verified"])
        self.assertTrue(result["guest_boot_verified"])
        self.assertEqual(result["sha256"],self.digest)
        self.assertEqual((self.root/"recovered-state"/"vm-recovered-degraded.raw").read_bytes(),self.data)
        self.assertEqual(manager.specs[0]["network"],"none")

if __name__=="__main__": unittest.main(verbosity=2)
