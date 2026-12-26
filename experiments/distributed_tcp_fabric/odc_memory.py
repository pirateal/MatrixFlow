"""Bounded content-addressed logical memory for the ODC prototype.

Objects are immutable and identified by their SHA-256 digest. This is a
coordinator-owned object cache, not shared physical RAM or a distributed
filesystem. The store refuses to exceed its configured capacity.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass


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
