#!/usr/bin/env python3
import hashlib
import tempfile
import unittest
from pathlib import Path

from blob_store import BlobStore
from storage_service import StorageClient, StorageNode
from vm_disk_checkpoint import CHECKPOINT_KIND
from vm_replica_restore import restore_and_start, VmReplicaRestoreError, GUEST_READY_MARKER
import socket
import threading


class FakeManager:
    def __init__(self, fail=False, ready=True):
        self.specs = []
        self.fail = fail
        self.ready = ready
        self.stopped = []
    def start(self, spec):
        self.specs.append(spec)
        if self.fail:
            raise RuntimeError("synthetic QEMU launch failure")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.ready:
            self.log_path.write_text(GUEST_READY_MARKER)
        return {"state": "running", "running": True, "log_path": str(self.log_path)}
    def status(self, vm_id):
        return {"vm_id": vm_id, "running": True, "state": "running"}
    def stop(self, vm_id):
        self.stopped.append(vm_id)
        return {"vm_id": vm_id, "running": False, "state": "stopped"}


class VmReplicaRestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = BlobStore(self.root / "replica", chunk_size=65536)
        node = StorageNode("replica-a", self.store)
        def opener():
            local, remote = socket.socketpair()
            threading.Thread(target=node._serve, args=(remote,), daemon=True).start()
            return local
        self.client = StorageClient("replica-a", opener, timeout=5)
        self.image = self.root / "images" / "busybox-x86"
        self.image.mkdir(parents=True)
        (self.image / "kernel").write_bytes(b"kernel")
        (self.image / "initramfs").write_bytes(b"initramfs")
        self.data = bytes((i * 31 + 9) % 256 for i in range(1024 * 1024 + 17))
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.blob_id = "vm-replica-" + self.digest[:16]
        self.metadata = {
            "kind": CHECKPOINT_KIND, "source_vm_id": "vm-source",
            "guest_architecture": "x86_64", "size_bytes": len(self.data),
            "disk_sha256": self.digest,
        }
        source = self.root / "source.raw"
        source.write_bytes(self.data)
        self.client.upload_file(source, self.blob_id, metadata=self.metadata, chunk_size=65536)
        self.state = self.root / "state"
        self.manager = FakeManager()
        self.manager.log_path = self.root / "logs" / "restore.serial.log"

    def tearDown(self):
        self.temp.cleanup()

    def run_restore(self, manager=None, **kwargs):
        args = dict(storage_client=self.client, manager=manager or self.manager,
                    image_root=self.root / "images", state_root=self.state,
                    blob_id=self.blob_id, source_vm_id="vm-source",
                    new_vm_id="vm-recovered", image_id="busybox-x86",
                    host_architecture="x86_64")
        args.update(kwargs)
        return restore_and_start(**args)

    def test_restores_verified_replica_to_new_vm_and_starts(self):
        result = self.run_restore()
        self.assertTrue(result["verified"])
        self.assertTrue(result["guest_boot_verified"])
        self.assertEqual(result["state"], "running")
        self.assertEqual(result["sha256"], self.digest)
        self.assertEqual((self.state / "vm-recovered.raw").read_bytes(), self.data)
        self.assertEqual(self.manager.specs[0]["network"], "none")

    def test_rejects_architecture_mismatch_before_download(self):
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(host_architecture="aarch64")
        self.assertFalse(self.state.exists() and list(self.state.iterdir()))

    def test_rejects_wrong_source_identity(self):
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(source_vm_id="vm-other")

    def test_rejects_uninstalled_image(self):
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(image_id="not-installed")

    def test_never_overwrites_existing_destination_disk(self):
        self.state.mkdir()
        destination = self.state / "vm-recovered.raw"
        destination.write_bytes(b"keep")
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore()
        self.assertEqual(destination.read_bytes(), b"keep")

    def test_removes_new_disk_if_qemu_launch_fails(self):
        with self.assertRaises(RuntimeError):
            self.run_restore(manager=FakeManager(fail=True))
        self.assertFalse((self.state / "vm-recovered.raw").exists())

    def test_rejects_modified_replica_metadata(self):
        bad_id = "vm-bad-meta"
        bad_meta = dict(self.metadata, source_vm_id="vm-else")
        self.store.begin_blob(bad_id, "bad.raw", len(self.data), 65536,
                              self.digest, bad_meta)
        for index in range((len(self.data) + 65535) // 65536):
            self.store.put_chunk(bad_id, index, self.data[index*65536:(index+1)*65536])
        self.store.finalize(bad_id)
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(blob_id=bad_id)

    def test_does_not_report_success_until_guest_boot_marker_and_stops_failed_guest(self):
        manager = FakeManager(ready=False)
        manager.log_path = self.root / "logs" / "missing-marker.serial.log"
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(manager=manager, boot_timeout_seconds=0.15, new_vm_id="vm-no-marker")
        self.assertEqual(manager.stopped, ["vm-no-marker"])
        self.assertFalse((self.state / "vm-no-marker.raw").exists())
    def test_rejects_corrupted_replica_chunk_before_starting_guest(self):
        manifest = self.client.manifest(self.blob_id)
        chunk = manifest["chunks"][0]
        self.store._path(chunk["sha256"]).write_bytes(b"corrupted-replica-chunk")
        with self.assertRaises(Exception):
            self.run_restore(new_vm_id="vm-corrupt-replica")
        self.assertEqual(self.manager.specs, [])
        self.assertFalse((self.state / "vm-corrupt-replica.raw").exists())

    def test_rejects_incomplete_replica_before_starting_guest(self):
        incomplete_id = "vm-incomplete-replica"
        self.store.begin_blob(
            incomplete_id, "incomplete.raw", len(self.data), 65536,
            self.digest, self.metadata,
        )
        with self.assertRaises(VmReplicaRestoreError):
            self.run_restore(blob_id=incomplete_id, new_vm_id="vm-incomplete")
        self.assertEqual(self.manager.specs, [])
        self.assertFalse((self.state / "vm-incomplete.raw").exists())

if __name__ == "__main__":
    unittest.main(verbosity=2)
