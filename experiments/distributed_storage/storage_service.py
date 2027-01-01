#!/usr/bin/env python3
"""Authenticated, bounded storage RPC over an existing MatrixFlow MuxTunnel.

The worker owns its local BlobStore. The controller opens the named storage
stream on an already-authenticated worker session; no new listener is exposed.
This is a SAN-style distributed file volume, not an iSCSI block device.
"""
from __future__ import annotations

import base64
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


class RangeNotSupported(StorageProtocolError):
    """The upstream server did not honour a requested byte range."""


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


def _reader_read_exact(reader, size: int) -> bytes:
    """Read exactly one bounded file chunk from a possibly short-reading stream."""
    if type(size) is not int or size < 0 or size > MAX_CHUNK_BYTES:
        raise ValueError("invalid reader payload length")
    parts = []
    remaining = size
    while remaining:
        part = reader.read(remaining)
        if not part:
            break
        if not isinstance(part, (bytes, bytearray, memoryview)):
            raise TypeError("storage source stream must return bytes")
        part = bytes(part)
        if len(part) > remaining:
            raise ValueError("storage source stream returned more bytes than requested")
        parts.append(part)
        remaining -= len(part)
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


def _blob_summary(manifest: dict) -> dict:
    """Small bounded metadata record; chunk lists are paginated separately."""
    return {key: manifest.get(key) for key in (
        "blob_id", "filename", "total_size", "chunk_size", "total_chunks",
        "whole_sha256", "metadata", "complete", "verified_at",
    )}


def _raise_remote(response: dict, fallback: str) -> dict:
    if not response.get("ok"):
        raise StorageRemoteError(
            f"{response.get('error', 'StorageError')}: "
            f"{response.get('message', fallback)}"
        )
    return response.get("data") or {}


class StorageNode:
    """Named storage endpoint backed by one worker's local content store."""

    def __init__(self, node_id: str, store: BlobStore):
        if not isinstance(node_id, str) or not node_id or len(node_id) > 128:
            raise ValueError("node_id must contain 1..128 characters")
        self.node_id = node_id
        self.store = store
        self.materialized_root = store.root / "materialized"

    def _materialized_path(self, relative_path: str) -> Path:
        if (not isinstance(relative_path, str) or not relative_path
                or len(relative_path) > 1024 or relative_path.startswith("/")
                or "\\" in relative_path or "\x00" in relative_path):
            raise ValueError("materialized path must be a safe relative POSIX path")
        parts = relative_path.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("materialized path contains an unsafe component")
        root = self.materialized_root.resolve()
        destination = root.joinpath(*parts).resolve()
        try:
            destination.relative_to(root)
        except ValueError as exc:
            raise ValueError("materialized path escapes the worker cache root") from exc
        return destination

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
                elif op == "statfs":
                    _ok(sock, {"node_id": self.node_id, **self.store.disk_usage()})
                elif op == "delete_blob":
                    result = self.store.delete_blob(request.get("blob_id"))
                    _ok(sock, {"node_id": self.node_id, **result})
                elif op == "begin_blob":
                    data = self.store.begin_blob(
                        request.get("blob_id"), request.get("filename"),
                        request.get("total_size"), request.get("chunk_size"),
                        request.get("whole_sha256"), request.get("metadata"),
                    )
                    _ok(sock, _blob_summary(data))
                elif op == "manifest":
                    manifest = self.store.manifest(request.get("blob_id"))
                    offset = request.get("offset", 0)
                    limit = request.get("limit", 256)
                    if type(offset) is not int or offset < 0:
                        raise ValueError("manifest offset must be a non-negative integer")
                    if type(limit) is not int or not 1 <= limit <= 512:
                        raise ValueError("manifest page size must be between 1 and 512")
                    data = _blob_summary(manifest)
                    data["chunks"] = manifest["chunks"][offset:offset + limit]
                    next_offset = offset + len(data["chunks"])
                    data["next_offset"] = next_offset if next_offset < manifest["total_chunks"] else None
                    _ok(sock, data)
                elif op == "put_blob_stream":
                    blob_id = request.get("blob_id")
                    total_size = request.get("total_size")
                    chunk_size = request.get("chunk_size")
                    manifest = self.store.begin_blob(
                        blob_id, request.get("filename"), total_size, chunk_size,
                        request.get("whole_sha256"), request.get("metadata"),
                    )
                    if manifest["complete"]:
                        _ok(sock, {
                            "complete": True,
                            "verification": self.store.verify_blob(blob_id),
                        })
                    else:
                        missing = manifest["missing_chunks"]
                        total_chunks = manifest["total_chunks"]
                        if len(missing) == total_chunks:
                            mode, bitmap_text = "all", ""
                        elif not missing:
                            mode, bitmap_text = "none", ""
                        else:
                            bitmap = bytearray((total_chunks + 7) // 8)
                            for index in missing:
                                bitmap[index // 8] |= 1 << (index % 8)
                            bitmap_text = base64.b64encode(bitmap).decode("ascii")
                            if len(bitmap_text) > 48 * 1024:
                                mode, bitmap_text = "all", ""
                            else:
                                mode = "bitmap"
                        _ok(sock, {
                            "complete": False, "missing_mode": mode,
                            "missing_bitmap_b64": bitmap_text,
                            "total_chunks": total_chunks,
                        })
                        missing_set = set(missing)
                        for index in range(total_chunks):
                            should_receive = mode == "all" or (
                                mode == "bitmap" and index in missing_set
                            )
                            if should_receive:
                                expected_size = min(
                                    chunk_size, total_size - index * chunk_size
                                )
                                chunk = _recv_exact(sock, expected_size)
                                self.store.put_chunk(blob_id, index, chunk)
                        self.store.finalize(blob_id)
                        verification = self.store.verify_blob(blob_id)
                        _ok(sock, {
                            "complete": True,
                            "summary": _blob_summary(self.store.manifest(blob_id)),
                            "verification": verification,
                        })
                elif op == "put_missing_chunks":
                    blob_id = request.get("blob_id")
                    manifest = self.store.manifest(blob_id)
                    if manifest["complete"]:
                        _ok(sock, {
                            "complete": True,
                            "verification": self.store.verify_blob(blob_id),
                        })
                    else:
                        missing = manifest["missing_chunks"]
                        total_chunks = manifest["total_chunks"]
                        if len(missing) == total_chunks:
                            mode, bitmap_text = "all", ""
                        elif not missing:
                            mode, bitmap_text = "none", ""
                        else:
                            bitmap = bytearray((total_chunks + 7) // 8)
                            for index in missing:
                                bitmap[index // 8] |= 1 << (index % 8)
                            bitmap_text = base64.b64encode(bitmap).decode("ascii")
                            if len(bitmap_text) > 48 * 1024:
                                mode, bitmap_text = "all", ""
                            else:
                                mode = "bitmap"
                        _ok(sock, {
                            "complete": False, "missing_mode": mode,
                            "missing_bitmap_b64": bitmap_text,
                            "total_chunks": total_chunks,
                        })
                        for index in missing:
                            expected_size = min(
                                manifest["chunk_size"],
                                manifest["total_size"] - index * manifest["chunk_size"],
                            )
                            chunk = _recv_exact(sock, expected_size)
                            self.store.put_chunk(blob_id, index, chunk)
                        self.store.finalize(blob_id)
                        verification = self.store.verify_blob(blob_id)
                        _ok(sock, {
                            "complete": True,
                            "summary": _blob_summary(self.store.manifest(blob_id)),
                            "verification": verification,
                        })
                elif op == "export_blob":
                    blob_id = request.get("blob_id")
                    manifest = self.store.manifest(blob_id)
                    if not manifest["complete"]:
                        raise IncompleteBlobError("only completed blobs may be exported")
                    _ok(sock, {
                        "node_id": self.node_id,
                        "summary": _blob_summary(manifest),
                    })
                    for chunk in manifest["chunks"]:
                        data = self.store.read_chunk(blob_id, chunk["index"])
                        _send_frame(sock, {
                            "index": chunk["index"], "size_bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(),
                        })
                        sock.sendall(data)
                    _ok(sock, {
                        "exported": manifest["total_chunks"],
                        "sha256": manifest["whole_sha256"],
                    })
                elif op == "import_blob":
                    incoming = request.get("manifest")
                    if not isinstance(incoming, dict):
                        raise ValueError("import manifest must be an object")
                    blob_id = incoming.get("blob_id")
                    manifest = self.store.begin_blob(
                        blob_id, incoming.get("filename"), incoming.get("total_size"),
                        incoming.get("chunk_size"), incoming.get("whole_sha256"),
                        incoming.get("metadata"),
                    )
                    if manifest["complete"]:
                        _ok(sock, {
                            "already_complete": True,
                            "verification": self.store.verify_blob(blob_id),
                        })
                    else:
                        _ok(sock, {"ready": True, "total_chunks": manifest["total_chunks"]})
                        for index in range(manifest["total_chunks"]):
                            chunk_info = _recv_frame(sock)
                            if chunk_info.get("index") != index:
                                raise ValueError("replica chunk sequence is out of order")
                            expected_size = min(
                                manifest["chunk_size"],
                                manifest["total_size"] - index * manifest["chunk_size"],
                            )
                            size = chunk_info.get("size_bytes")
                            digest = chunk_info.get("sha256")
                            if type(size) is not int or size != expected_size:
                                raise ValueError("replica chunk size does not match manifest")
                            if not isinstance(digest, str) or len(digest) != 64:
                                raise ValueError("replica chunk digest is invalid")
                            chunk = _recv_exact(sock, size)
                            self.store.put_chunk(blob_id, index, chunk, digest)
                        self.store.finalize(blob_id)
                        verification = self.store.verify_blob(blob_id)
                        _ok(sock, {
                            "already_complete": False,
                            "summary": _blob_summary(self.store.manifest(blob_id)),
                            "verification": verification,
                            "node_id": self.node_id,
                        })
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
                elif op == "materialize":
                    blob_id = request.get("blob_id")
                    relative_path = request.get("relative_path")
                    destination = self._materialized_path(relative_path)
                    assembled = self.store.assemble(blob_id, destination)
                    verification = self.store.verify_blob(blob_id)
                    _ok(sock, {
                        "node_id": self.node_id,
                        "blob_id": blob_id,
                        "relative_path": relative_path,
                        "path": str(assembled),
                        "size_bytes": verification["size_bytes"],
                        "sha256": verification["sha256"],
                        "verified": True,
                    })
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

    def disk_usage(self) -> dict:
        """Read measured filesystem capacity from the authenticated worker."""
        result = self._request({"op": "statfs"})
        if result.get("node_id") != self.node_id:
            raise StorageProtocolError("storage node identity mismatch")
        fields = ("total_bytes", "used_bytes", "free_bytes")
        if any(type(result.get(key)) is not int or result[key] < 0 for key in fields):
            raise StorageProtocolError("worker returned invalid filesystem capacity")
        if result["used_bytes"] + result["free_bytes"] > result["total_bytes"]:
            raise StorageProtocolError("worker filesystem capacity values are inconsistent")
        return result

    def delete_blob(self, blob_id: str) -> dict:
        """Delete one blob through this worker's authenticated storage stream."""
        result = self._request({"op": "delete_blob", "blob_id": blob_id})
        if result.get("node_id") != self.node_id or result.get("blob_id") != blob_id or not result.get("deleted"):
            raise StorageProtocolError("worker did not confirm the requested blob deletion")
        return result

    def begin_blob(
        self, blob_id: str, filename: str, total_size: int, chunk_size: int,
        whole_sha256: str, metadata: dict | None = None,
    ) -> dict:
        return self._request({
            "op": "begin_blob", "blob_id": blob_id, "filename": filename,
            "total_size": total_size, "chunk_size": chunk_size,
            "whole_sha256": whole_sha256, "metadata": metadata or {},
        })

    def head(self, blob_id: str) -> dict:
        """Fetch bounded blob metadata without transferring its chunk list."""
        page = self._request({
            "op": "manifest", "blob_id": blob_id, "offset": 0, "limit": 1,
        })
        return {key: value for key, value in page.items()
                if key not in {"chunks", "next_offset"}}

    def manifest(self, blob_id: str) -> dict:
        offset = 0
        combined = None
        chunks = []
        while True:
            page = self._request({
                "op": "manifest", "blob_id": blob_id,
                "offset": offset, "limit": 256,
            })
            if combined is None:
                combined = {key: value for key, value in page.items()
                            if key not in {"chunks", "next_offset"}}
            chunks.extend(page.get("chunks", []))
            next_offset = page.get("next_offset")
            if next_offset is None:
                combined["chunks"] = chunks
                return combined
            if type(next_offset) is not int or next_offset <= offset:
                raise StorageProtocolError("remote manifest pagination did not advance")
            offset = next_offset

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

    def materialize(self, blob_id: str, relative_path: str) -> dict:
        """Reconstruct one verified blob into the worker's local model-cache tree."""
        result = self._request({
            "op": "materialize", "blob_id": blob_id,
            "relative_path": relative_path,
        })
        if result.get("node_id") != self.node_id or not result.get("verified"):
            raise StorageProtocolError("worker did not verify the materialized file")
        return result

    def finalize(self, blob_id: str) -> dict:
        return self._request({"op": "finalize", "blob_id": blob_id})

    def verify(self, blob_id: str) -> dict:
        return self._request({"op": "verify", "blob_id": blob_id})

    def upload_stream(
        self, reader, blob_id: str, filename: str, total_size: int,
        metadata: dict | None = None, chunk_size: int = 4 * 1024 * 1024,
        expected_sha256: str | None = None,
    ) -> dict:
        """Stream a large file into the node without staging it on the controller disk.

        A resumable bitmap tells the client which chunks the node still needs.
        The reader is consumed in order; already-present chunks are hashed but
        not sent over MuxTunnel again.
        """
        if type(total_size) is not int or total_size <= 0:
            raise ValueError("total_size must be a positive integer")
        if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES:
            raise ValueError("chunk_size must be between 1 byte and 16 MiB")
        if expected_sha256 is not None and (
            not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_sha256)
        ):
            raise ValueError("expected_sha256 must be lowercase SHA-256 hex")
        sock = self._open_stream()
        whole = hashlib.sha256()
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, {
                "op": "put_blob_stream", "blob_id": blob_id,
                "filename": filename, "total_size": total_size,
                "chunk_size": chunk_size, "whole_sha256": expected_sha256,
                "metadata": metadata or {},
            })
            ready = _raise_remote(_recv_frame(sock), "remote upload was rejected")
            total_chunks = (total_size + chunk_size - 1) // chunk_size
            if ready.get("complete"):
                verification = ready.get("verification") or {}
                remaining = total_size
                while remaining:
                    data = _reader_read_exact(reader, min(chunk_size, remaining))
                    if not data:
                        raise OSError("source stream ended before the declared size")
                    whole.update(data)
                    remaining -= len(data)
                if reader.read(1):
                    raise ValueError("source stream exceeds its declared size")
                digest = whole.hexdigest()
                if digest != verification.get("sha256"):
                    raise IntegrityError("existing cached blob differs from the supplied stream")
                return {
                    "manifest": {"blob_id": blob_id, "complete": True},
                    "verification": verification, "uploaded_chunks": 0,
                    "already_cached": True,
                }
            if ready.get("total_chunks") != total_chunks:
                raise StorageProtocolError("remote node prepared a different chunk count")
            mode = ready.get("missing_mode")
            if mode not in {"all", "none", "bitmap"}:
                raise StorageProtocolError("remote node returned an invalid missing-chunk mode")
            missing_bits = b""
            if mode == "bitmap":
                try:
                    missing_bits = base64.b64decode(
                        ready.get("missing_bitmap_b64", ""), validate=True
                    )
                except (ValueError, TypeError) as exc:
                    raise StorageProtocolError("remote missing-chunk bitmap is invalid") from exc
                if len(missing_bits) != (total_chunks + 7) // 8:
                    raise StorageProtocolError("remote missing-chunk bitmap has an invalid size")
            uploaded_chunks = 0
            for index in range(total_chunks):
                expected_size = min(chunk_size, total_size - index * chunk_size)
                data = _reader_read_exact(reader, expected_size)
                if len(data) != expected_size:
                    raise OSError(f"source stream ended at chunk {index}")
                whole.update(data)
                should_send = mode == "all" or (
                    mode == "bitmap" and
                    bool(missing_bits[index // 8] & (1 << (index % 8)))
                )
                if should_send:
                    sock.sendall(data)
                    uploaded_chunks += 1
            if reader.read(1):
                raise ValueError("source stream exceeds its declared size")
            digest = whole.hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise IntegrityError("source stream does not match the expected SHA-256")
            result = _raise_remote(_recv_frame(sock), "remote upload finalization failed")
            verification = result.get("verification") or {}
            if verification.get("sha256") != digest:
                raise IntegrityError("remote upload verification digest mismatch")
            return {
                "manifest": result.get("summary", {}),
                "verification": verification,
                "uploaded_chunks": uploaded_chunks,
                "already_cached": False,
            }
        finally:
            sock.close()

    def upload_missing_chunks(
        self, blob_id: str, fetch_range: Callable[[int, int], object],
        timeout: float | None = None,
    ) -> dict:
        """Fetch only missing byte ranges and stream them through one MuxTunnel.

        fetch_range(start, end) must return a context-manageable HTTP response
        with status 206 and a matching Content-Range header. The storage node
        verifies the reconstructed whole file against the digest fixed in
        begin_blob before it marks the blob complete.
        """
        if not callable(fetch_range):
            raise TypeError("fetch_range must be callable")
        sock = self._open_stream()
        try:
            sock.settimeout(self.timeout if timeout is None else float(timeout))
            _send_frame(sock, {"op": "put_missing_chunks", "blob_id": blob_id})
            ready = _raise_remote(_recv_frame(sock), "remote chunk upload was rejected")
            if ready.get("complete"):
                verification = ready.get("verification") or {}
                return {
                    "blob_id": blob_id, "uploaded_chunks": 0,
                    "verification": verification, "already_complete": True,
                }
            total_chunks = ready.get("total_chunks")
            if type(total_chunks) is not int or total_chunks <= 0:
                raise StorageProtocolError("remote node returned an invalid chunk count")
            mode = ready.get("missing_mode")
            if mode == "all":
                missing = list(range(total_chunks))
            elif mode == "none":
                missing = []
            elif mode == "bitmap":
                try:
                    bitmap = base64.b64decode(
                        ready.get("missing_bitmap_b64", ""), validate=True,
                    )
                except (ValueError, TypeError) as exc:
                    raise StorageProtocolError("remote missing-chunk bitmap is invalid") from exc
                if len(bitmap) != (total_chunks + 7) // 8:
                    raise StorageProtocolError("remote missing-chunk bitmap has an invalid size")
                missing = [
                    index for index in range(total_chunks)
                    if bitmap[index // 8] & (1 << (index % 8))
                ]
            else:
                raise StorageProtocolError("remote node returned an invalid missing-chunk mode")

            manifest = self.head(blob_id)
            total_size = manifest.get("total_size")
            chunk_size = manifest.get("chunk_size")
            if (type(total_size) is not int or total_size <= 0
                    or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                    or (total_size + chunk_size - 1) // chunk_size != total_chunks):
                raise StorageProtocolError("remote blob metadata is invalid")
            uploaded = 0
            cursor = 0
            while cursor < len(missing):
                first = missing[cursor]
                last = first
                cursor += 1
                while cursor < len(missing) and missing[cursor] == last + 1:
                    last = missing[cursor]
                    cursor += 1
                start = first * chunk_size
                end = min(total_size, (last + 1) * chunk_size) - 1
                response = fetch_range(start, end)
                try:
                    if getattr(response, "status", None) != 206:
                        raise RangeNotSupported("upstream server did not return HTTP 206")
                    headers = getattr(response, "headers", {})
                    content_range = headers.get("Content-Range") if headers is not None else None
                    expected_header = f"bytes {start}-{end}/{total_size}"
                    if content_range != expected_header:
                        raise StorageProtocolError("upstream Content-Range does not match requested bytes")
                    expected_total = end - start + 1
                    content_length = headers.get("Content-Length") if headers is not None else None
                    if content_length is not None and str(content_length) != str(expected_total):
                        raise StorageProtocolError("upstream range Content-Length is incorrect")
                    for index in range(first, last + 1):
                        expected_size = min(chunk_size, total_size - index * chunk_size)
                        data = _reader_read_exact(response, expected_size)
                        if len(data) != expected_size:
                            raise OSError(f"upstream range ended inside chunk {index}")
                        sock.sendall(data)
                        uploaded += 1
                    if response.read(1):
                        raise StorageProtocolError("upstream range returned more bytes than requested")
                finally:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
            result = _raise_remote(_recv_frame(sock), "remote ranged upload did not finalize")
            verification = result.get("verification") or {}
            if (not result.get("complete")
                    or verification.get("sha256") != manifest.get("whole_sha256")
                    or verification.get("size_bytes") != total_size):
                raise IntegrityError("ranged upload failed whole-file verification")
            return {
                "blob_id": blob_id, "uploaded_chunks": uploaded,
                "verification": verification, "already_complete": False,
            }
        finally:
            sock.close()

    def upload_file(
        self, source: str | Path, blob_id: str, filename: str | None = None,
        metadata: dict | None = None, chunk_size: int = 4 * 1024 * 1024,
    ) -> dict:
        path = Path(source)
        total_size = path.stat().st_size
        if total_size <= 0:
            raise ValueError("empty files are not supported")
        whole = hashlib.sha256()
        with path.open("rb") as handle:
            for part in iter(lambda: handle.read(1024 * 1024), b""):
                whole.update(part)
        expected = whole.hexdigest()
        with path.open("rb") as handle:
            return self.upload_stream(
                handle, blob_id, filename or path.name, total_size,
                metadata=metadata, chunk_size=chunk_size,
                expected_sha256=expected,
            )

    def export_blob(self, blob_id: str, on_chunk: Callable[[dict, bytes], None]) -> dict:
        """Stream a verified blob to a sink one bounded chunk at a time."""
        if not callable(on_chunk):
            raise TypeError("on_chunk must be callable")
        sock = self._open_stream()
        whole = hashlib.sha256()
        total = 0
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, {"op": "export_blob", "blob_id": blob_id})
            response = _raise_remote(_recv_frame(sock), "remote export failed")
            summary = response.get("summary") or {}
            if response.get("node_id") != self.node_id or not summary.get("complete"):
                raise StorageProtocolError("remote export identity or completion state is invalid")
            total_size = summary.get("total_size")
            chunk_size = summary.get("chunk_size")
            total_chunks = summary.get("total_chunks")
            expected_sha = summary.get("whole_sha256")
            if (type(total_size) is not int or total_size <= 0
                    or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                    or type(total_chunks) is not int
                    or total_chunks != (total_size + chunk_size - 1) // chunk_size):
                raise StorageProtocolError("remote export manifest is invalid")
            for index in range(total_chunks):
                info = _recv_frame(sock)
                if info.get("ok") is False:
                    _raise_remote(info, "remote chunk export failed")
                expected_size = min(chunk_size, total_size - index * chunk_size)
                if info.get("index") != index or info.get("size_bytes") != expected_size:
                    raise StorageProtocolError("remote export chunk index or size is invalid")
                data = _recv_exact(sock, expected_size)
                digest = hashlib.sha256(data).hexdigest()
                if digest != info.get("sha256"):
                    raise IntegrityError(f"remote export chunk {index} failed SHA-256")
                on_chunk(info, data)
                whole.update(data)
                total += len(data)
            final = _raise_remote(_recv_frame(sock), "remote export did not finish cleanly")
            digest = whole.hexdigest()
            if (total != total_size or digest != expected_sha
                    or final.get("sha256") != expected_sha
                    or final.get("exported") != total_chunks):
                raise IntegrityError("remote export failed whole-file verification")
            return summary
        finally:
            sock.close()

    def import_blob(
        self, manifest: dict, chunk_reader: Callable[[dict], bytes],
    ) -> dict:
        """Import a manifest plus chunk reader over one target stream."""
        if not isinstance(manifest, dict) or not callable(chunk_reader):
            raise TypeError("manifest and chunk_reader are required")
        summary = {
            key: manifest.get(key) for key in (
                "blob_id", "filename", "total_size", "chunk_size",
                "total_chunks", "whole_sha256", "metadata", "complete",
                "verified_at",
            )
        }
        total_size = summary.get("total_size")
        chunk_size = summary.get("chunk_size")
        total_chunks = summary.get("total_chunks")
        chunks = manifest.get("chunks")
        if (not summary.get("complete") or not isinstance(chunks, list)
                or type(total_size) is not int or total_size <= 0
                or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                or type(total_chunks) is not int
                or total_chunks != (total_size + chunk_size - 1) // chunk_size
                or len(chunks) != total_chunks):
            raise StorageProtocolError("import manifest is invalid or incomplete")
        sock = self._open_stream()
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, {"op": "import_blob", "manifest": summary})
            ready = _raise_remote(_recv_frame(sock), "remote import was rejected")
            if ready.get("already_complete"):
                verification = ready.get("verification") or {}
            else:
                if ready.get("total_chunks") != total_chunks:
                    raise StorageProtocolError("remote import prepared a different chunk count")
                whole = hashlib.sha256()
                for index, expected in enumerate(chunks):
                    if expected.get("index") != index:
                        raise StorageProtocolError("import manifest chunk order is invalid")
                    data = chunk_reader(expected)
                    if not isinstance(data, bytes):
                        raise TypeError("chunk_reader must return bytes")
                    if (len(data) != expected.get("size_bytes")
                            or hashlib.sha256(data).hexdigest() != expected.get("sha256")):
                        raise IntegrityError(f"durable chunk {index} failed verification")
                    _send_frame(sock, {
                        "index": index, "size_bytes": len(data),
                        "sha256": expected["sha256"],
                    })
                    sock.sendall(data)
                    whole.update(data)
                if whole.hexdigest() != summary.get("whole_sha256"):
                    raise IntegrityError("import source chunks do not match whole-file SHA-256")
                imported = _raise_remote(_recv_frame(sock), "remote import finalization failed")
                if imported.get("node_id") != self.node_id:
                    raise StorageProtocolError("import target identity mismatch")
                verification = imported.get("verification") or {}
            if (verification.get("sha256") != summary.get("whole_sha256")
                    or verification.get("size_bytes") != summary.get("total_size")):
                raise IntegrityError("restored object failed target verification")
            return {
                "node_id": self.node_id, "blob_id": summary["blob_id"],
                "sha256": verification["sha256"], "size_bytes": verification["size_bytes"],
                "verified": True, "already_complete": bool(ready.get("already_complete")),
            }
        finally:
            sock.close()

    def download_file(self, blob_id: str, destination: str | Path) -> dict:
        """Stream a large blob through one authenticated storage tunnel."""
        sock = self._open_stream()
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".matrixflow-download-", dir=dest.parent)
        whole = hashlib.sha256()
        total = 0
        try:
            sock.settimeout(self.timeout)
            _send_frame(sock, {"op": "export_blob", "blob_id": blob_id})
            response = _raise_remote(_recv_frame(sock), "remote export failed")
            summary = response.get("summary") or {}
            if response.get("node_id") != self.node_id:
                raise StorageProtocolError("export node identity mismatch")
            if not summary.get("complete"):
                raise IncompleteBlobError("remote blob is not complete")
            total_size = summary.get("total_size")
            chunk_size = summary.get("chunk_size")
            total_chunks = summary.get("total_chunks")
            expected_whole = summary.get("whole_sha256")
            if (type(total_size) is not int or total_size <= 0
                    or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                    or type(total_chunks) is not int or total_chunks != (total_size + chunk_size - 1) // chunk_size):
                raise StorageProtocolError("remote export manifest is invalid")
            with os.fdopen(fd, "wb") as output:
                for index in range(total_chunks):
                    chunk_info = _recv_frame(sock)
                    if chunk_info.get("ok") is False:
                        _raise_remote(chunk_info, "remote chunk export failed")
                    if chunk_info.get("index") != index:
                        raise StorageProtocolError("remote chunk sequence is out of order")
                    expected_size = min(chunk_size, total_size - index * chunk_size)
                    size = chunk_info.get("size_bytes")
                    if type(size) is not int or size != expected_size:
                        raise StorageProtocolError("remote chunk size differs from manifest")
                    data = _recv_exact(sock, size)
                    digest = hashlib.sha256(data).hexdigest()
                    if digest != chunk_info.get("sha256"):
                        raise IntegrityError(f"exported chunk {index} failed verification")
                    output.write(data)
                    whole.update(data)
                    total += size
                final = _raise_remote(_recv_frame(sock), "remote export did not finish cleanly")
                output.flush()
                os.fsync(output.fileno())
            digest = whole.hexdigest()
            if (total != total_size or digest != expected_whole
                    or final.get("sha256") != expected_whole
                    or final.get("exported") != total_chunks):
                raise IntegrityError("downloaded file failed whole-file verification")
            os.replace(temporary, dest)
        finally:
            sock.close()
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {
            "blob_id": blob_id, "path": str(dest), "size_bytes": total,
            "sha256": digest, "verified": True, "source_node": self.node_id,
        }


def replicate_blob(source: StorageClient, target: StorageClient, blob_id: str) -> dict:
    """Copy a blob through one source and one target MuxTunnel stream.

    Data is piped in bounded chunks; the controller never stages the full model.
    The target acknowledges only after final whole-file verification.
    """
    try:
        existing = target.head(blob_id)
    except StorageRemoteError as exc:
        if "KeyError" not in str(exc):
            raise
        existing = None
    if existing and existing.get("complete"):
        source_verified = source.verify(blob_id)
        target_verified = target.verify(blob_id)
        if (source_verified.get("sha256") != target_verified.get("sha256")
                or source_verified.get("size_bytes") != target_verified.get("size_bytes")
                or existing.get("metadata") != source.head(blob_id).get("metadata")):
            raise IntegrityError("existing replica does not match the source blob")
        return {
            "source_node": source.node_id, "replica_node": target.node_id,
            "blob_id": blob_id, "size_bytes": target_verified["size_bytes"],
            "sha256": target_verified["sha256"], "verified": True,
            "replicated_chunks": existing["total_chunks"],
            "already_replicated": True,
        }

    src = source._open_stream()
    dst = target._open_stream()
    try:
        src.settimeout(source.timeout)
        dst.settimeout(target.timeout)
        _send_frame(src, {"op": "export_blob", "blob_id": blob_id})
        exported = _raise_remote(_recv_frame(src), "source export failed")
        if exported.get("node_id") != source.node_id:
            raise StorageProtocolError("source storage identity mismatch")
        manifest = exported.get("summary") or {}
        if not manifest.get("complete"):
            raise IncompleteBlobError("only completed blobs may be replicated")
        _send_frame(dst, {"op": "import_blob", "manifest": manifest})
        ready = _raise_remote(_recv_frame(dst), "target import was rejected")
        if ready.get("already_complete"):
            verified = ready.get("verification") or {}
        else:
            total_chunks = manifest.get("total_chunks")
            total_size = manifest.get("total_size")
            chunk_size = manifest.get("chunk_size")
            if (type(total_chunks) is not int or total_chunks <= 0
                    or type(total_size) is not int or total_size <= 0
                    or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                    or total_chunks != (total_size + chunk_size - 1) // chunk_size):
                raise StorageProtocolError("source replication manifest is invalid")
            if ready.get("total_chunks") != total_chunks:
                raise StorageProtocolError("replica prepared a different chunk count")
            for index in range(total_chunks):
                chunk_info = _recv_frame(src)
                if chunk_info.get("ok") is False:
                    _raise_remote(chunk_info, "source chunk export failed")
                if chunk_info.get("index") != index:
                    raise StorageProtocolError("source chunk sequence is out of order")
                expected_size = min(chunk_size, total_size - index * chunk_size)
                size = chunk_info.get("size_bytes")
                if type(size) is not int or size != expected_size:
                    raise StorageProtocolError("source chunk size differs from manifest")
                data = _recv_exact(src, size)
                if hashlib.sha256(data).hexdigest() != chunk_info.get("sha256"):
                    raise IntegrityError(f"source chunk {index} failed verification")
                _send_frame(dst, chunk_info)
                dst.sendall(data)
            exported_done = _raise_remote(_recv_frame(src), "source export did not finish")
            if exported_done.get("sha256") != manifest.get("whole_sha256"):
                raise IntegrityError("source stream whole-file digest changed")
            imported = _raise_remote(_recv_frame(dst), "target import finalization failed")
            if imported.get("node_id") != target.node_id:
                raise StorageProtocolError("replica storage identity mismatch")
            verified = imported.get("verification") or {}
        if verified.get("sha256") != manifest.get("whole_sha256"):
            raise IntegrityError("replica digest does not match primary")
        if verified.get("size_bytes") != manifest.get("total_size"):
            raise IntegrityError("replica size does not match primary")
        return {
            "source_node": source.node_id, "replica_node": target.node_id,
            "blob_id": blob_id, "size_bytes": manifest["total_size"],
            "sha256": verified["sha256"], "verified": True,
            "replicated_chunks": manifest["total_chunks"],
        }
    finally:
        src.close()
        dst.close()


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

