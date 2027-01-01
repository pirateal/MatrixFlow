#!/usr/bin/env python3
"""Verified export/restore of stopped HyperCloud VM disks via BlobStore."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from blob_store import BlobStore, BlobStoreError, IntegrityError

VM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
ARCHES = {"x86_64", "aarch64"}
MIN_DISK_BYTES = 1024 * 1024
MAX_DISK_BYTES = 2 * 1024 * 1024 * 1024
CHECKPOINT_KIND = "matrixflow-hypercloud-vm-disk-v1"


class VmDiskCheckpointError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _disk_path(manager, vm_id: str, state_root: Path) -> tuple[dict, Path]:
    if not isinstance(vm_id, str) or not VM_ID_RE.fullmatch(vm_id):
        raise VmDiskCheckpointError("invalid VM identity")
    try:
        record = manager.status(vm_id)
    except Exception as exc:
        raise VmDiskCheckpointError("VM is not registered with the local manager") from exc
    if record.get("state") != "stopped" or record.get("running") is not False:
        raise VmDiskCheckpointError("VM must be confirmed stopped before disk checkpoint")
    spec = record.get("spec")
    if not isinstance(spec, dict):
        raise VmDiskCheckpointError("VM manager record has no typed spec")
    raw = spec.get("disk_path")
    if not isinstance(raw, str) or not raw:
        raise VmDiskCheckpointError("VM disk path is unavailable")
    root = state_root.expanduser().resolve()
    candidate = Path(raw)
    if candidate.is_symlink():
        raise VmDiskCheckpointError("VM disk symlinks are not accepted")
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise VmDiskCheckpointError("VM disk must be inside the worker state root") from exc
    if not resolved.is_file():
        raise VmDiskCheckpointError("VM disk is not a regular file")
    size = resolved.stat().st_size
    if not MIN_DISK_BYTES <= size <= MAX_DISK_BYTES:
        raise VmDiskCheckpointError("VM disk size outside supported range")
    architecture = spec.get("architecture")
    if architecture not in ARCHES:
        raise VmDiskCheckpointError("unsupported VM architecture in manager record")
    return spec, resolved


def checkpoint_stopped_vm(manager, vm_id: str, state_root, storage_root,
                          *, blob_id: str | None = None, chunk_size: int = 16 * 1024 * 1024):
    """Export a closed disk image; completed BlobStore objects are immutable."""
    root = Path(state_root)
    spec, disk = _disk_path(manager, vm_id, root)
    size = disk.stat().st_size
    digest = _sha256_file(disk)
    bid = blob_id or f"vm-disk-{vm_id}-{digest[:16]}"
    metadata = {
        "kind": CHECKPOINT_KIND,
        "source_vm_id": vm_id,
        "guest_architecture": spec["architecture"],
        "size_bytes": size,
        "disk_sha256": digest,
    }
    store = BlobStore(storage_root, chunk_size=chunk_size)
    store.begin_blob(bid, f"{vm_id}.raw", size, chunk_size, digest, metadata)
    with disk.open("rb") as stream:
        index = 0
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            store.put_chunk(bid, index, block)
            index += 1
    manifest = store.finalize(bid)
    verified = store.verify_blob(bid)
    if not verified["verified"] or verified["sha256"] != digest:
        raise VmDiskCheckpointError("checkpoint verification did not match source disk")
    return {"blob_id": bid, "sha256": digest, "size_bytes": size,
            "guest_architecture": spec["architecture"], "complete": manifest["complete"],
            "verified": verified["verified"]}


def restore_vm_disk(storage_root, blob_id: str, state_root, vm_id: str):
    """Restore a verified immutable checkpoint without overwriting a local disk."""
    if not isinstance(vm_id, str) or not VM_ID_RE.fullmatch(vm_id):
        raise VmDiskCheckpointError("invalid destination VM identity")
    root = Path(state_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{vm_id}.raw"
    if destination.exists() or destination.is_symlink():
        raise VmDiskCheckpointError("destination VM disk already exists")
    store = BlobStore(storage_root)
    try:
        manifest = store.manifest(blob_id)
        metadata = manifest["metadata"]
        if not manifest["complete"]:
            raise VmDiskCheckpointError("checkpoint blob is incomplete")
        if metadata.get("kind") != CHECKPOINT_KIND:
            raise VmDiskCheckpointError("blob is not a HyperCloud VM disk checkpoint")
        if metadata.get("guest_architecture") not in ARCHES:
            raise VmDiskCheckpointError("checkpoint architecture is invalid")
        if metadata.get("size_bytes") != manifest["total_size"]:
            raise VmDiskCheckpointError("checkpoint size metadata mismatch")
        if not MIN_DISK_BYTES <= manifest["total_size"] <= MAX_DISK_BYTES:
            raise VmDiskCheckpointError("checkpoint disk size outside supported range")
        verified = store.verify_blob(blob_id)
        if verified["sha256"] != metadata.get("disk_sha256"):
            raise VmDiskCheckpointError("checkpoint metadata digest mismatch")
    except (BlobStoreError, KeyError, ValueError) as exc:
        if isinstance(exc, VmDiskCheckpointError):
            raise
        raise VmDiskCheckpointError("checkpoint failed integrity or metadata validation") from exc

    fd, temp_name = tempfile.mkstemp(prefix=".vm-restore-", suffix=".raw", dir=root)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        store.assemble(blob_id, temporary)
        if temporary.stat().st_size != manifest["total_size"] or _sha256_file(temporary) != verified["sha256"]:
            raise VmDiskCheckpointError("restored disk failed post-assembly verification")
        # A hard link is atomic and fails if another process created destination.
        os.link(temporary, destination)
        return {"vm_id": vm_id, "disk_path": str(destination),
                "size_bytes": destination.stat().st_size, "sha256": verified["sha256"],
                "guest_architecture": metadata["guest_architecture"], "verified": True}
    except FileExistsError as exc:
        raise VmDiskCheckpointError("destination VM disk already exists") from exc
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
