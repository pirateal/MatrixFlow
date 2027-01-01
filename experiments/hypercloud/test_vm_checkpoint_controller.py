#!/usr/bin/env python3
import hashlib, socket, tempfile, threading, unittest
from pathlib import Path

from blob_store import BlobStore
from storage_service import STORAGE_OPEN, StorageNode, StorageClient
from vm_control import VmCommandQueue
from pool_fabric import replicate_ready_vm_checkpoints
from vm_disk_checkpoint import CHECKPOINT_KIND


class FakeMux:
    def __init__(self,node):
        self.node=node
        self._closed=threading.Event()
    def open_stream(self,metadata,timeout=25):
        if metadata!=STORAGE_OPEN:
            raise PermissionError("unexpected storage stream metadata")
        local,remote=socket.socketpair()
        threading.Thread(target=self.node._serve,args=(remote,),daemon=True).start()
        return local


class FakePool:
    def __init__(self,workers):
        self.workers=workers
    def snapshot(self):
        return {"workers":self.workers}


class FakeController:
    def __init__(self,muxes):
        self.muxes=muxes


class VmCheckpointControllerReplicationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.names=("worker-a","worker-b","worker-c")
        self.stores={name:BlobStore(self.root/name,chunk_size=65536) for name in self.names}
        self.nodes={name:StorageNode(name,self.stores[name]) for name in self.names}
        self.controller=FakeController({name:FakeMux(self.nodes[name]) for name in self.names})
        self.pool=FakePool([
            {"worker_id":"worker-a","status":"online","role":"active"},
            {"worker_id":"worker-b","status":"online","role":"standby"},
            {"worker_id":"worker-c","status":"online","role":"standby"},
        ])
        self.queue=VmCommandQueue(self.root/"pool.sqlite3")
        create=self.queue.enqueue_create("create-vm","minimal-image","x86_64",target_worker="worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(create["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-checkpointed","state":"running","disk_bytes":1048576})
        stop=self.queue.enqueue_stop("stop-vm","vm-checkpointed","worker-a")
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(stop["command_id"],"worker-a",lease["lease_token"],
                          {"vm_id":"vm-checkpointed","state":"stopped"})
        self.disk=self.root/"source.raw"
        self.data=bytes((i*23+9)%256 for i in range(1024*1024))
        self.disk.write_bytes(self.data)
        self.digest=hashlib.sha256(self.data).hexdigest()
        self.blob_id="vm-checkpoint-"+self.digest[:16]
        metadata={"kind":CHECKPOINT_KIND,"source_vm_id":"vm-checkpointed",
                  "guest_architecture":"x86_64","size_bytes":len(self.data),
                  "disk_sha256":self.digest}
        self.source_client=StorageClient("worker-a",self.controller.muxes["worker-a"].open_stream,timeout=5)
        self.source_client.upload_file(self.disk,self.blob_id,metadata=metadata,chunk_size=65536)
        checkpoint=self.queue.enqueue_checkpoint("checkpoint-vm","vm-checkpointed","worker-a",65536)
        lease=self.queue.claim("worker-a","x86_64")
        self.queue.finish(checkpoint["command_id"],"worker-a",lease["lease_token"],
            {"vm_id":"vm-checkpointed","blob_id":self.blob_id,"sha256":self.digest,
             "size_bytes":len(self.data),"guest_architecture":"x86_64","verified":True})
        self.command_id=checkpoint["command_id"]

    def tearDown(self):
        self.temp.cleanup()

    def test_controller_reconciler_replicates_to_two_standby_workers(self):
        receipts=replicate_ready_vm_checkpoints(self.controller,self.pool,self.queue)
        self.assertEqual(len(receipts),1)
        self.assertEqual(receipts[0]["replica_workers"],["worker-b","worker-c"])
        for name in ("worker-b","worker-c"):
            verified=self.stores[name].verify_blob(self.blob_id)
            self.assertEqual(verified["sha256"],self.digest)
        self.assertEqual(replicate_ready_vm_checkpoints(self.controller,self.pool,self.queue),[])

    def test_controller_defers_until_two_replica_nodes_are_online(self):
        pool=FakePool([{"worker_id":"worker-a","status":"online","role":"active"},
                       {"worker_id":"worker-b","status":"online","role":"standby"}])
        controller=FakeController({"worker-a":self.controller.muxes["worker-a"],
                                   "worker-b":self.controller.muxes["worker-b"]})
        self.assertEqual(replicate_ready_vm_checkpoints(controller,pool,self.queue),[])
        self.assertIsNone(self.stores["worker-b"].manifest(self.blob_id) if
                          self.stores["worker-b"].manifest(self.blob_id) else None)


if __name__=="__main__":
    unittest.main(verbosity=2)
