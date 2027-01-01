#!/usr/bin/env python3
"""Authenticated, bounded storage RPC over an existing MatrixFlow MuxTunnel.

The worker owns its local BlobStore. The controller opens the named storage
stream on an already-authenticated worker session; no new listener is exposed.
This is a SAN-style distributed file volume, not an iSCSI block device.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import tempfile
import threading
from pathlib import Path
from typing import Callable, Mapping
import sys

_STORAGE_DIR = str(Path(__file__).resolve().parent)
if _STORAGE_DIR not in sys.path:
    sys.path.insert(0, _STORAGE_DIR)

from blob_store import BlobStore, BlobStoreError, IncompleteBlobError, IntegrityError

STORAGE_OPEN = {"kind": "storage-node", "protocol": "matrixflow-storage-v1"}
MAX_CONTROL_FRAME = 64 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
DEFAULT_TIMEOUT = 120.0


class StorageProtocolError(RuntimeError):
    """Invalid or failed storage protocol operation."""


class StorageRemoteError(StorageProtocolError):
    """The remote storage node rejected an operation."""


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    if type(size) is not int or size < 0 or size > MAX_CHUNK_BYTES:
        raise ValueError("invalid storage payload length")
    parts = []
    while size:
        part = sock.recv(min(size, 64 * 1024))
        if not part:
            raise ConnectionError("storage stream closed during payload")
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def _send_frame(sock: socket.socket, value: dict) -> None:
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if not raw or len(raw) > MAX_CONTROL_FRAME:
        raise ValueError("storage control frame exceeds 64 KiB")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_frame(sock: socket.socket) -> dict:
    size = struct.unpack("!I", _recv_exact(sock, 4))[0]
    if size < 2 or size > MAX_CONTROL_FRAME:
        raise ValueError("invalid storage control frame length")
    value = json.loads(_recv_exact(sock, size))
    if not isinstance(value, dict):
        raise ValueError("storage control frame must be an object")
    return value


def _ok(sock: socket.socket, data=None) -> None:
    _send_frame(sock, {"ok": True, "data": data})


def _error(sock: socket.socket, exc: Exception) -> None:
    _send_frame(sock, {
        "ok": False,
        "error": type(exc).__name__,
        "message": str(exc)[:512],
    })


class StorageNode:
    """Named storage endpoint backed by one worker's local content store."""

    def __init__(self, node_id: str, store: BlobStore):
        if not isinstance(node_id, str) or not node_id or len(node_id) > 128:
            raise ValueError("node_id must contain 1..128 characters")
        self.node_id = node_id
        self.store = store

    def route_open(self, metadata: dict) -> socket.socket:
        """MuxTunnel on_open callback; accept only the exact storage service."""
        if metadata != STORAGE_OPEN:
            raise PermissionError("storage node accepts only the named storage stream")
        local, remote = socket.socketpair()
        thread = threading.Thread(
            target=self._serve, args=(remote,), name=f"storage-{self.node_id}",
            daemon=True,
        )
        thread.start()
        return local

    def _serve(self, sock: socket.socket) -> None:
        try:
            sock.settimeout(DEFAULT_TIMEOUT)
            request = _recv_frame(sock)
            op = request.get("op")
            try:
                if op == "ping":
                    _ok(sock, {"node_id": self.node_id, "protocol": "matrixflow-storage-v1"})
                elif op == "begin_blob":
                    data = self.store.begin_blob(
                        request.get("blob_id"), request.get("filename"),
                        request.get("total_size"), request.get("chunk_size"),
                        request.get("whole_sha256"), request.get("metadata"),
                    )
                    _ok(sock, data)
                elif op == "manifest":
                    _ok(sock, self.store.manifest(request.get("blob_id")))
                elif op == "put_chunk":
                    size = request.get("data_size")
                    if type(size) is not int or not 0 < size <= MAX_CHUNK_BYTES:
                        raise ValueError("chunk payload exceeds the 16 MiB limit")
                    data = _recv_exact(sock, size)
                    result = self.store.put_chunk(
                        request.get("blob_id"), request.get("index"), data,
                        request.get("sha256"),
                    )
                    _ok(sock, result)
                elif op == "get_chunk":
                    data = self.store.read_chunk(request.get("blob_id"), request.get("index"))
                    _send_frame(sock, {
                        "ok": True, "data": {
                            "data_size": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(),
                        },
                    })
                    sock.sendall(data)
                elif op == "finalize":
                    _ok(sock, self.store.finalize(request.get("blob_id")))
                elif op == "verify":
                    _ok(sock, self.store.verify_blob(request.get("blob_id")))
                else:
                    raise PermissionError("storage operation is not allowlisted")
            except Exception as exc:
                _error(sock, exc)
        except (OSError, ValueError, ConnectionError):
            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass


class StorageClient:
    """Controller-side client for one worker's authenticated storage stream."""

    def __init__(
        self,
        node_id: str,
        open_stream: Callable[[], socket.socket],
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.node_id = node_id
        self._open_stream = open_stream
        self.timeout = float(timeout)

    def _request(self, request: dict, payload: bytes | None = None):
        if payload is not None and (
            not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_CHUNK_BYTES
        ):
            raise ValueError("chunk payload must be 1..16 MiB")
        sock = self._open_stream()
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, request)
            if payload is not None:
                if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_CHUNK_BYTES:
                    raise ValueError("chunk payload must be 1..16 MiB")
                sock.sendall(payload)
            response = _recv_frame(sock)
            if not response.get("ok"):
                raise StorageRemoteError(
                    f"{response.get('error', 'StorageError')}: "
                    f"{response.get('message', 'remote storage operation failed')}"
                )
            return response.get("data")
        finally:
            sock.close()

    def ping(self) -> dict:
        data = self._request({"op": "ping"})
        if data.get("node_id") != self.node_id:
            raise StorageProtocolError("storage node identity mismatch")
        return data

    def begin_blob(
        self, blob_id: str, filename: str, total_size: int, chunk_size: int,
        whole_sha256: str, metadata: dict | None = None,
    ) -> dict:
        return self._request({
            "op": "begin_blob", "blob_id": blob_id, "filename": filename,
            "total_size": total_size, "chunk_size": chunk_size,
            "whole_sha256": whole_sha256, "metadata": metadata or {},
        })

    def manifest(self, blob_id: str) -> dict:
        return self._request({"op": "manifest", "blob_id": blob_id})

    def put_chunk(self, blob_id: str, index: int, data: bytes) -> dict:
        if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CHUNK_BYTES:
            raise ValueError("chunk payload must be 1..16 MiB")
        return self._request({
            "op": "put_chunk", "blob_id": blob_id, "index": index,
            "data_size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }, data)

    def get_chunk(self, blob_id: str, index: int) -> bytes:
        sock = self._open_stream()
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, {"op": "get_chunk", "blob_id": blob_id, "index": index})
            response = _recv_frame(sock)
            if not response.get("ok"):
                raise StorageRemoteError(
                    f"{response.get('error', 'StorageError')}: "
                    f"{response.get('message', 'remote read failed')}"
                )
            data_info = response.get("data") or {}
            size = data_info.get("data_size")
            if type(size) is not int or not 0 < size <= MAX_CHUNK_BYTES:
                raise StorageProtocolError("remote node returned an invalid chunk length")
            data = _recv_exact(sock, size)
            digest = hashlib.sha256(data).hexdigest()
            if digest != data_info.get("sha256"):
                raise IntegrityError("chunk digest changed during remote read")
            return data
        finally:
            sock.close()

    def finalize(self, blob_id: str) -> dict:
        return self._request({"op": "finalize", "blob_id": blob_id})

    def verify(self, blob_id: str) -> dict:
        return self._request({"op": "verify", "blob_id": blob_id})

    def upload_file(
        self, source: str | Path, blob_id: str, filename: str | None = None,
        metadata: dict | None = None, chunk_size: int = 4 * 1024 * 1024,
    ) -> dict:
        path = Path(source)
        total_size = path.stat().st_size
        if total_size <= 0:
            raise ValueError("empty files are not supported")
        if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES:
            raise ValueError("chunk_size must be between 1 byte and 16 MiB")
        whole = hashlib.sha256()
        with path.open("rb") as handle:
            for part in iter(lambda: handle.read(1024 * 1024), b""):
                whole.update(part)
        digest = whole.hexdigest()
        self.begin_blob(
            blob_id, filename or path.name, total_size, chunk_size, digest, metadata,
        )
        current = self.manifest(blob_id)
        missing = set(current["missing_chunks"])
        with path.open("rb") as handle:
            for index in range(current["total_chunks"]):
                expected_size = min(chunk_size, total_size - index * chunk_size)
                if index in missing:
                    handle.seek(index * chunk_size)
                    data = handle.read(expected_size)
                    if len(data) != expected_size:
                        raise OSError("source file changed during upload")
                    self.put_chunk(blob_id, index, data)
        finalized = self.finalize(blob_id)
        verified = self.verify(blob_id)
        if verified.get("sha256") != digest:
            raise IntegrityError("remote upload verification digest mismatch")
        return {"manifest": finalized, "verification": verified}

    def download_file(self, blob_id: str, destination: str | Path) -> dict:
        manifest = self.manifest(blob_id)
        if not manifest.get("complete"):
            raise IncompleteBlobError("remote blob is not complete")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".matrixflow-download-", dir=dest.parent)
        whole = hashlib.sha256()
        total = 0
        try:
            with os.fdopen(fd, "wb") as output:
                for chunk in manifest["chunks"]:
                    data = self.get_chunk(blob_id, chunk["index"])
                    if len(data) != chunk["size_bytes"] or hashlib.sha256(data).hexdigest() != chunk["sha256"]:
                        raise IntegrityError(f"downloaded chunk {chunk['index']} failed verification")
                    output.write(data)
                    whole.update(data)
                    total += len(data)
                output.flush()
                os.fsync(output.fileno())
            if total != manifest["total_size"] or whole.hexdigest() != manifest["whole_sha256"]:
                raise IntegrityError("downloaded file failed whole-file verification")
            os.replace(temporary, dest)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {
            "blob_id": blob_id, "path": str(dest), "size_bytes": total,
            "sha256": whole.hexdigest(), "verified": True, "source_node": self.node_id,
        }


def replicate_blob(source: StorageClient, target: StorageClient, blob_id: str) -> dict:
    """Copy missing chunks and return only after the replica verifies end-to-end."""
    manifest = source.manifest(blob_id)
    if not manifest.get("complete"):
        raise IncompleteBlobError("only completed blobs may be replicated")
    target.begin_blob(
        blob_id, manifest["filename"], manifest["total_size"],
        manifest["chunk_size"], manifest["whole_sha256"], manifest["metadata"],
    )
    target_manifest = target.manifest(blob_id)
    missing = set(target_manifest["missing_chunks"])
    for chunk in manifest["chunks"]:
        index = chunk["index"]
        if index in missing:
            data = source.get_chunk(blob_id, index)
            if hashlib.sha256(data).hexdigest() != chunk["sha256"]:
                raise IntegrityError(f"source chunk {index} failed verification")
            target.put_chunk(blob_id, index, data)
    target.finalize(blob_id)
    verified = target.verify(blob_id)
    if verified.get("sha256") != manifest["whole_sha256"]:
        raise IntegrityError("replica digest does not match primary")
    return {
        "source_node": source.node_id, "replica_node": target.node_id,
        "blob_id": blob_id, "size_bytes": manifest["total_size"],
        "sha256": verified["sha256"], "verified": True,
        "replicated_chunks": manifest["total_chunks"],
    }


class DistributedStorageVolume:
    """Small SAN-style file volume with explicit replica placement and failover reads."""

    def __init__(self, nodes: Mapping[str, StorageClient], replica_count: int = 2):
        self.nodes = dict(nodes)
        if not self.nodes:
            raise ValueError("at least one storage node is required")
        if type(replica_count) is not int or not 1 <= replica_count <= len(self.nodes):
            raise ValueError("replica_count must fit the available storage nodes")
        self.replica_count = replica_count

    def upload_file(
        self, source: str | Path, blob_id: str, primary_node: str,
        replica_nodes: list[str] | None = None, metadata: dict | None = None,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> dict:
        if primary_node not in self.nodes:
            raise KeyError(primary_node)
        if replica_nodes is None:
            replica_nodes = [node for node in self.nodes if node != primary_node]
            replica_nodes = replica_nodes[: self.replica_count - 1]
        if len(replica_nodes) != self.replica_count - 1:
            raise ValueError("replica_nodes must contain replica_count - 1 nodes")
        if primary_node in replica_nodes or len(set(replica_nodes)) != len(replica_nodes):
            raise ValueError("replica nodes must be unique and different from the primary")
        if any(node not in self.nodes for node in replica_nodes):
            raise KeyError("unknown replica node")
        source_client = self.nodes[primary_node]
        uploaded = source_client.upload_file(
            source, blob_id, metadata=metadata, chunk_size=chunk_size,
        )
        acknowledgements = [
            replicate_blob(source_client, self.nodes[node], blob_id)
            for node in replica_nodes
        ]
        return {
            "blob_id": blob_id, "primary_node": primary_node,
            "replica_nodes": replica_nodes, "replica_count": 1 + len(acknowledgements),
            "size_bytes": uploaded["verification"]["size_bytes"],
            "sha256": uploaded["verification"]["sha256"],
            "primary_verified": True, "replica_acknowledgements": acknowledgements,
        }

    def download_file(
        self, blob_id: str, destination: str | Path,
        node_order: list[str] | None = None,
    ) -> dict:
        order = list(node_order) if node_order is not None else list(self.nodes)
        errors = []
        for node_id in order:
            client = self.nodes.get(node_id)
            if client is None:
                errors.append(f"{node_id}: unknown node")
                continue
            try:
                return client.download_file(blob_id, destination)
            except (OSError, KeyError, StorageProtocolError, BlobStoreError) as exc:
                errors.append(f"{node_id}: {type(exc).__name__}: {str(exc)[:160]}")
        raise StorageProtocolError("no verified replica available: " + "; ".join(errors))

