#!/usr/bin/env python3
import hashlib
import tempfile
import unittest
from pathlib import Path

from blob_store import BlobStore
from vm_disk_checkpoint import (
    CHECKPOINT_KIND, VmDiskCheckpointError, checkpoint_stopped_vm, restore_vm_disk,
)


class FakeManager:
    def __init__(self, record):
        self.record = record
    def status(self, vm_id):
        if self.record is None:
            raise KeyError(vm_id)
        return self.record


class VmDiskCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.state = self.root / "worker-a" / "state"
        self.state.mkdir(parents=True)
        self.storage = self.root / "distributed-storage"
        self.disk = self.state / "vm-source.raw"
        self.data = bytes((i * 31) % 256 for i in range(1024 * 1024 + 123))
        self.disk.write_bytes(self.data)
        self.spec = {"architecture": "x86_64", "disk_path": str(self.disk)}
        self.manager = FakeManager({"vm_id": "vm-source", "state": "stopped",
                                    "running": False, "spec": self.spec})

    def tearDown(self):
        self.temp.cleanup()

    def test_checkpoint_and_restore_to_different_worker(self):
        exported = checkpoint_stopped_vm(self.manager, "vm-source", self.state,
                                          self.storage, chunk_size=65536)
        self.assertTrue(exported["complete"])
        self.assertTrue(exported["verified"])
        target_state = self.root / "worker-b" / "state"
        restored = restore_vm_disk(self.storage, exported["blob_id"], target_state, "vm-restored")
        self.assertTrue(restored["verified"])
        self.assertEqual(Path(restored["disk_path"]).read_bytes(), self.data)
        self.assertEqual(restored["sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(restored["guest_architecture"], "x86_64")

    def test_running_vm_cannot_be_checkpointed(self):
        self.manager.record["state"] = "running"
        self.manager.record["running"] = True
        with self.assertRaises(VmDiskCheckpointError):
            checkpoint_stopped_vm(self.manager, "vm-source", self.state, self.storage)

    def test_disk_outside_worker_state_root_is_rejected(self):
        outside = self.root / "outside.raw"
        outside.write_bytes(self.data)
        self.manager.record["spec"]["disk_path"] = str(outside)
        with self.assertRaises(VmDiskCheckpointError):
            checkpoint_stopped_vm(self.manager, "vm-source", self.state, self.storage)

    def test_symlink_disk_is_rejected(self):
        link = self.state / "linked.raw"
        link.symlink_to(self.disk)
        self.manager.record["spec"]["disk_path"] = str(link)
        with self.assertRaises(VmDiskCheckpointError):
            checkpoint_stopped_vm(self.manager, "vm-source", self.state, self.storage)

    def test_restore_refuses_to_overwrite_existing_disk(self):
        exported = checkpoint_stopped_vm(self.manager, "vm-source", self.state,
                                          self.storage, chunk_size=65536)
        target = self.root / "worker-b" / "state"
        target.mkdir(parents=True)
        existing = target / "vm-restored.raw"
        existing.write_bytes(b"keep-existing")
        with self.assertRaises(VmDiskCheckpointError):
            restore_vm_disk(self.storage, exported["blob_id"], target, "vm-restored")
        self.assertEqual(existing.read_bytes(), b"keep-existing")

    def test_restore_rejects_non_vm_blob(self):
        store = BlobStore(self.storage, chunk_size=65536)
        payload = b"x" * (1024 * 1024)
        store.begin_blob("ordinary-blob", "ordinary.bin", len(payload), 65536,
                         hashlib.sha256(payload).hexdigest(), {"kind": "ordinary"})
        for index in range(0, len(payload), 65536):
            store.put_chunk("ordinary-blob", index // 65536, payload[index:index + 65536])
        store.finalize("ordinary-blob")
        with self.assertRaises(VmDiskCheckpointError):
            restore_vm_disk(self.storage, "ordinary-blob", self.root / "restore", "vm-target")

    def test_restore_detects_corrupt_checkpoint_chunks(self):
        exported = checkpoint_stopped_vm(self.manager, "vm-source", self.state,
                                          self.storage, chunk_size=65536)
        store = BlobStore(self.storage, chunk_size=65536)
        chunk = store.manifest(exported["blob_id"])["chunks"][0]
        store._path(chunk["sha256"]).write_bytes(b"tampered")
        with self.assertRaises(VmDiskCheckpointError):
            restore_vm_disk(self.storage, exported["blob_id"], self.root / "worker-b", "vm-restored")


if __name__ == "__main__":
    unittest.main(verbosity=2)
