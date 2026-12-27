"""Bounded content-addressed logical memory for the ODC prototype.

Objects are immutable and identified by their SHA-256 digest. This is a
coordinator-owned object cache, not shared physical RAM or a distributed
filesystem. The store refuses to exceed its configured capacity.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path


class MemoryCapacityError(RuntimeError):
    """Raised when a new object cannot fit in the configured memory budget."""


class MemoryIntegrityError(ValueError):
    """Raised when an object's bytes do not match its content address."""


@dataclass(frozen=True)
class MemoryStats:
    object_count: int
    used_bytes: int
    capacity_bytes: int
    puts: int
    gets: int
    misses: int
    deduplicated_puts: int


class ContentAddressedMemory:
    """Thread-safe, bounded, immutable object store with digest verification."""

    def __init__(self, capacity_bytes: int = 128 * 1024 * 1024) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.capacity_bytes = int(capacity_bytes)
        self._objects: dict[str, bytes] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._used_bytes = 0
        self._puts = 0
        self._gets = 0
        self._misses = 0
        self._deduplicated_puts = 0
        self._lock = threading.RLock()

    @staticmethod
    def digest(data: bytes | bytearray | memoryview) -> str:
        return hashlib.sha256(bytes(data)).hexdigest()

    def put(self, data: bytes | bytearray | memoryview, expected_digest: str | None = None) -> str:
        payload = bytes(data)
        digest = self.digest(payload)
        if expected_digest is not None and digest != expected_digest.lower():
            raise MemoryIntegrityError("object digest does not match supplied content address")
        with self._lock:
            self._puts += 1
            existing = self._objects.get(digest)
            if existing is not None:
                self._deduplicated_puts += 1
                self._lru.move_to_end(digest)
                return digest
            if len(payload) > self.capacity_bytes - self._used_bytes:
                raise MemoryCapacityError(
                    "logical memory capacity exceeded: need %d bytes, have %d"
                    % (len(payload), self.capacity_bytes - self._used_bytes)
                )
            self._objects[digest] = payload
            self._lru[digest] = None
            self._used_bytes += len(payload)
            return digest

    def get(self, digest: str) -> bytes:
        key = str(digest).lower()
        if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError("content address must be a 64-character SHA-256 hex digest")
        with self._lock:
            self._gets += 1
            payload = self._objects.get(key)
            if payload is None:
                self._misses += 1
                raise KeyError(key)
            if self.digest(payload) != key:
                raise MemoryIntegrityError("stored object failed SHA-256 verification")
            self._lru.move_to_end(key)
            return payload

    def contains(self, digest: str) -> bool:
        with self._lock:
            return str(digest).lower() in self._objects

    def delete(self, digest: str) -> bool:
        key = str(digest).lower()
        with self._lock:
            payload = self._objects.pop(key, None)
            if payload is None:
                return False
            self._lru.pop(key, None)
            self._used_bytes -= len(payload)
            return True

    def stats(self) -> MemoryStats:
        with self._lock:
            return MemoryStats(
                object_count=len(self._objects),
                used_bytes=self._used_bytes,
                capacity_bytes=self.capacity_bytes,
                puts=self._puts,
                gets=self._gets,
                misses=self._misses,
                deduplicated_puts=self._deduplicated_puts,
            )


@dataclass(frozen=True)
class WorkerCacheStats:
    object_count: int
    used_bytes: int
    capacity_bytes: int
    hits: int
    misses: int
    evictions: int
    bytes_fetched: int


class WorkerObjectCache:
    """Bounded worker-local LRU cache for immutable content-addressed objects."""

    def __init__(self, capacity_bytes: int = 64 * 1024 * 1024) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.capacity_bytes = int(capacity_bytes)
        self._objects: OrderedDict[str, bytes] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_fetched = 0
        self._lock = threading.RLock()

    def get(self, digest: str) -> bytes:
        key = str(digest).lower()
        if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError("content address must be a 64-character SHA-256 hex digest")
        with self._lock:
            payload = self._objects.get(key)
            if payload is None:
                self._misses += 1
                raise KeyError(key)
            if hashlib.sha256(payload).hexdigest() != key:
                raise MemoryIntegrityError("worker cache object failed SHA-256 verification")
            self._objects.move_to_end(key)
            self._hits += 1
            return payload

    def put(self, digest: str, data: bytes | bytearray | memoryview) -> bool:
        key = str(digest).lower()
        payload = bytes(data)
        if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError("content address must be a 64-character SHA-256 hex digest")
        if hashlib.sha256(payload).hexdigest() != key:
            raise MemoryIntegrityError("worker cache object does not match content address")
        if len(payload) > self.capacity_bytes:
            return False
        with self._lock:
            existing = self._objects.get(key)
            if existing is not None:
                self._objects.move_to_end(key)
                return True
            while self._used_bytes + len(payload) > self.capacity_bytes and self._objects:
                _old_key, old_payload = self._objects.popitem(last=False)
                self._used_bytes -= len(old_payload)
                self._evictions += 1
            self._objects[key] = payload
            self._used_bytes += len(payload)
            self._bytes_fetched += len(payload)
            return True

    def contains(self, digest: str) -> bool:
        with self._lock:
            return str(digest).lower() in self._objects

    def stats(self) -> WorkerCacheStats:
        with self._lock:
            return WorkerCacheStats(
                object_count=len(self._objects),
                used_bytes=self._used_bytes,
                capacity_bytes=self.capacity_bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                bytes_fetched=self._bytes_fetched,
            )


class PersistentContentAddressedStore:
    """Disk-backed immutable object store with atomic writes and restart recovery.

    The store is local to one coordinator host. It is persistent across process
    restarts when the directory is on persistent storage; it is not replicated.
    """

    def __init__(self, directory: str | Path, capacity_bytes: int = 4 * 1024 * 1024 * 1024) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.capacity_bytes = int(capacity_bytes)
        self._sizes: dict[str, int] = {}
        self._used_bytes = 0
        self._puts = 0
        self._gets = 0
        self._misses = 0
        self._deduplicated_puts = 0
        self._lock = threading.RLock()
        self._scan_existing_objects()

    @staticmethod
    def digest(data: bytes | bytearray | memoryview) -> str:
        return hashlib.sha256(bytes(data)).hexdigest()

    @staticmethod
    def _valid_digest(digest: str) -> bool:
        key = str(digest).lower()
        return len(key) == 64 and all(ch in "0123456789abcdef" for ch in key)

    def _scan_existing_objects(self) -> None:
        for entry in self.directory.iterdir():
            if entry.name.startswith(".odc-tmp-"):
                try:
                    entry.unlink()
                except OSError:
                    pass
                continue
            if not self._valid_digest(entry.name) or entry.is_symlink() or not entry.is_file():
                continue
            payload = entry.read_bytes()
            if self.digest(payload) != entry.name:
                raise MemoryIntegrityError("persistent object failed SHA-256 verification: %s" % entry.name)
            self._sizes[entry.name] = len(payload)
            self._used_bytes += len(payload)
        if self._used_bytes > self.capacity_bytes:
            raise MemoryCapacityError(
                "existing persistent objects use %d bytes, above configured capacity %d"
                % (self._used_bytes, self.capacity_bytes)
            )

    def put(self, data: bytes | bytearray | memoryview, expected_digest: str | None = None) -> str:
        payload = bytes(data)
        digest = self.digest(payload)
        if expected_digest is not None and digest != expected_digest.lower():
            raise MemoryIntegrityError("object digest does not match supplied content address")
        destination = self.directory / digest
        with self._lock:
            self._puts += 1
            if digest in self._sizes or destination.exists():
                existing = destination.read_bytes()
                if self.digest(existing) != digest:
                    raise MemoryIntegrityError("existing persistent object failed SHA-256 verification")
                self._sizes[digest] = len(existing)
                self._deduplicated_puts += 1
                return digest
            if len(payload) > self.capacity_bytes - self._used_bytes:
                raise MemoryCapacityError(
                    "persistent store capacity exceeded: need %d bytes, have %d"
                    % (len(payload), self.capacity_bytes - self._used_bytes)
                )
            fd, temporary_name = tempfile.mkstemp(prefix=".odc-tmp-", dir=self.directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_name, destination)
            except Exception:
                try:
                    os.unlink(temporary_name)
                except OSError:
                    pass
                raise
            self._sizes[digest] = len(payload)
            self._used_bytes += len(payload)
            return digest

    def get(self, digest: str) -> bytes:
        key = str(digest).lower()
        if not self._valid_digest(key):
            raise ValueError("content address must be a 64-character SHA-256 hex digest")
        with self._lock:
            self._gets += 1
            path = self.directory / key
            if key not in self._sizes or not path.is_file():
                self._misses += 1
                raise KeyError(key)
            payload = path.read_bytes()
            if self.digest(payload) != key:
                raise MemoryIntegrityError("persistent object failed SHA-256 verification")
            try:
                os.utime(path, None)
            except OSError:
                pass
            return payload

    def contains(self, digest: str) -> bool:
        key = str(digest).lower()
        with self._lock:
            return key in self._sizes and (self.directory / key).is_file()

    def delete(self, digest: str) -> bool:
        key = str(digest).lower()
        with self._lock:
            size = self._sizes.get(key)
            if size is None:
                return False
            path = self.directory / key
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            self._sizes.pop(key, None)
            self._used_bytes -= size
            return True

    def stats(self) -> MemoryStats:
        with self._lock:
            return MemoryStats(
                object_count=len(self._sizes),
                used_bytes=self._used_bytes,
                capacity_bytes=self.capacity_bytes,
                puts=self._puts,
                gets=self._gets,
                misses=self._misses,
                deduplicated_puts=self._deduplicated_puts,
            )
