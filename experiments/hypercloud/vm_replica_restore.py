#!/usr/bin/env python3
"""Restore a HyperCloud VM from a verified remote replica and boot it safely.

This is a worker-local primitive. The caller must obtain the StorageClient from
an already-authenticated MatrixFlow Mux session and authorize the restore
command in the controller before invoking it. No network listener is created.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from pathlib import Path

from vm_disk_checkpoint import CHECKPOINT_KIND, MAX_DISK_BYTES, MIN_DISK_BYTES

VM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ARCHES = {"x86_64", "aarch64"}
GUEST_READY_MARKER = "MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING"


class VmReplicaRestoreError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore_and_start(
    storage_client,
    manager,
    image_root,
    state_root,
    *,
    blob_id: str,
    source_vm_id: str,
    new_vm_id: str,
    image_id: str,
    host_architecture: str,
    vcpus: int = 1,
    memory_mb: int = 256,
    acceleration: str = "tcg",
    timeout_seconds: int = 300,
    boot_timeout_seconds: float = 30.0,
) -> dict:
    """Fetch one immutable checkpoint, verify it, then start a new VM identity.

    The source replica is never modified. The restored disk is created with an
    exclusive temporary file and atomically linked into the private state root.
    On any launch failure the new disk is removed. Guest networking is disabled.
    """
    if not isinstance(new_vm_id, str) or not VM_RE.fullmatch(new_vm_id):
        raise VmReplicaRestoreError("invalid destination VM identity")
    if not isinstance(source_vm_id, str) or not VM_RE.fullmatch(source_vm_id):
        raise VmReplicaRestoreError("invalid source VM identity")
    if not isinstance(blob_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", blob_id):
        raise VmReplicaRestoreError("invalid checkpoint blob identity")
    if not isinstance(image_id, str) or not IMAGE_RE.fullmatch(image_id):
        raise VmReplicaRestoreError("invalid installed image identity")
    if host_architecture not in ARCHES:
        raise VmReplicaRestoreError("unsupported worker architecture")
    if type(vcpus) is not int or not 1 <= vcpus <= 2:
        raise VmReplicaRestoreError("vcpus must be 1..2")
    if type(memory_mb) is not int or not 128 <= memory_mb <= 1024:
        raise VmReplicaRestoreError("memory_mb must be 128..1024")
    if acceleration not in {"tcg", "kvm"}:
        raise VmReplicaRestoreError("unsupported acceleration policy")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300:
        raise VmReplicaRestoreError("timeout_seconds must be 1..300")
    if isinstance(boot_timeout_seconds, bool) or not isinstance(boot_timeout_seconds, (int, float)) or not 0 < boot_timeout_seconds <= 120:
        raise VmReplicaRestoreError("boot_timeout_seconds must be >0 and <=120")

    images = Path(image_root).expanduser().resolve()
    image = images / image_id
    if image.is_symlink() or not image.is_dir():
        raise VmReplicaRestoreError("allowlisted guest image is not installed")
    image_files = {}
    for key in ("kernel", "initramfs"):
        candidate = image / key
        if candidate.is_symlink() or not candidate.is_file():
            raise VmReplicaRestoreError("installed image is incomplete")
        resolved = candidate.resolve(strict=True)
        if image not in resolved.parents:
            raise VmReplicaRestoreError("installed image path escapes image root")
        image_files[key] = resolved

    state = Path(state_root).expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True)
    destination = state / (new_vm_id + ".raw")
    if destination.exists() or destination.is_symlink():
        raise VmReplicaRestoreError("destination VM disk already exists")

    try:
        manifest = storage_client.manifest(blob_id)
        metadata = manifest.get("metadata") or {}
        if not manifest.get("complete") or metadata.get("kind") != CHECKPOINT_KIND:
            raise VmReplicaRestoreError("source is not a completed HyperCloud VM checkpoint")
        if metadata.get("source_vm_id") != source_vm_id:
            raise VmReplicaRestoreError("checkpoint source VM identity mismatch")
        guest_arch = metadata.get("guest_architecture")
        size = manifest.get("total_size")
        expected_digest = metadata.get("disk_sha256")
        if guest_arch != host_architecture:
            raise VmReplicaRestoreError("checkpoint guest architecture does not match destination worker")
        if metadata.get("size_bytes") != size or type(size) is not int or not MIN_DISK_BYTES <= size <= MAX_DISK_BYTES:
            raise VmReplicaRestoreError("checkpoint disk size metadata is invalid")
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            raise VmReplicaRestoreError("checkpoint digest metadata is invalid")
        verified = storage_client.verify(blob_id)
        if not verified.get("verified") or verified.get("sha256") != expected_digest or verified.get("size_bytes") != size:
            raise VmReplicaRestoreError("remote checkpoint replica failed integrity verification")
    except VmReplicaRestoreError:
        raise
    except Exception as exc:
        raise VmReplicaRestoreError("could not validate remote checkpoint replica") from exc

    fd, temporary_name = tempfile.mkstemp(prefix=".vm-replica-restore-", suffix=".raw", dir=state)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        downloaded = storage_client.download_file(blob_id, temporary)
        if (not downloaded.get("verified") or downloaded.get("sha256") != expected_digest
                or downloaded.get("size_bytes") != size or temporary.stat().st_size != size
                or _sha256(temporary) != expected_digest):
            raise VmReplicaRestoreError("downloaded checkpoint failed end-to-end verification")
        os.link(temporary, destination)
        spec = {
            "vm_id": new_vm_id,
            "architecture": guest_arch,
            "vcpus": vcpus,
            "memory_mb": memory_mb,
            "kernel_path": str(image_files["kernel"]),
            "initramfs_path": str(image_files["initramfs"]),
            "disk_path": str(destination),
            "acceleration": acceleration,
            "timeout_seconds": timeout_seconds,
            "network": "none",
        }
        try:
            started = manager.start(spec)
            if started.get("state") != "running" or started.get("running") is False:
                raise VmReplicaRestoreError("restored VM did not reach running state")
            log_path = started.get("log_path")
            if not isinstance(log_path, str) or not log_path:
                raise VmReplicaRestoreError("VM manager did not expose a guest serial log for boot verification")
            deadline = time.monotonic() + float(boot_timeout_seconds)
            while time.monotonic() < deadline:
                try:
                    if GUEST_READY_MARKER in Path(log_path).read_text(errors="replace"):
                        break
                except OSError:
                    pass
                status = manager.status(new_vm_id)
                if not status.get("running"):
                    raise VmReplicaRestoreError("restored guest exited before its boot marker")
                time.sleep(0.1)
            else:
                raise VmReplicaRestoreError("restored guest did not emit its boot marker")
        except Exception:
            try:
                manager.stop(new_vm_id)
            except Exception:
                pass
            try:
                destination.unlink()
            except FileNotFoundError:
                pass
            raise
        return {
            "vm_id": new_vm_id,
            "source_vm_id": source_vm_id,
            "blob_id": blob_id,
            "worker_architecture": host_architecture,
            "guest_architecture": guest_arch,
            "disk_bytes": size,
            "sha256": expected_digest,
            "verified": True,
            "guest_boot_verified": True,
            "state": "running",
            "network": "none",
        }
    except FileExistsError as exc:
        raise VmReplicaRestoreError("destination VM disk already exists") from exc
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
