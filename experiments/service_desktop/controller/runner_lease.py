"""Fenced active/standby controller lease state machine.

The store MUST provide linearizable compare-and-swap. The in-memory adapter
is for tests only; it is not durable and must never back production runners.
"""
from dataclasses import asdict, dataclass
from typing import Protocol

class LeaseError(RuntimeError):
    pass

@dataclass(frozen=True)
class Lease:
    owner: str | None
    generation: int
    expires_at: float

class LeaseStore(Protocol):
    def read(self) -> Lease | None: ...
    def compare_and_swap(self, expected: Lease | None, replacement: Lease) -> bool: ...

class InMemoryLeaseStore:
    """Thread-safe test adapter. Not suitable for cross-runner production use."""
    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._value = None
    def read(self):
        with self._lock:
            return self._value
    def compare_and_swap(self, expected, replacement):
        with self._lock:
            if self._value != expected:
                return False
            self._value = replacement
            return True

class ControllerLeaseManager:
    def __init__(self, store: LeaseStore, ttl_seconds: float = 45.0):
        if ttl_seconds < 5:
            raise ValueError("lease TTL must be at least five seconds")
        self.store = store
        self.ttl_seconds = float(ttl_seconds)
    @staticmethod
    def _validate_identity(owner: str):
        if not isinstance(owner, str) or not owner or len(owner) > 128:
            raise ValueError("owner must be a non-empty identifier of at most 128 characters")
    def acquire(self, owner: str, now: float) -> Lease | None:
        self._validate_identity(owner)
        for _ in range(16):
            current = self.store.read()
            if current and current.owner and current.expires_at > now:
                if current.owner == owner:
                    return current
                return None
            generation = (current.generation if current else 0) + 1
            candidate = Lease(owner, generation, now + self.ttl_seconds)
            if self.store.compare_and_swap(current, candidate):
                return candidate
        raise LeaseError("lease contention exceeded retry budget")
    def renew(self, owner: str, generation: int, now: float) -> Lease | None:
        self._validate_identity(owner)
        for _ in range(16):
            current = self.store.read()
            if current is None or current.owner != owner or current.generation != generation or current.expires_at <= now:
                return None
            candidate = Lease(owner, generation, now + self.ttl_seconds)
            if self.store.compare_and_swap(current, candidate):
                return candidate
        raise LeaseError("lease renewal contention exceeded retry budget")
    def is_current(self, owner: str, generation: int, now: float) -> bool:
        current = self.store.read()
        return bool(current and current.owner == owner and current.generation == generation and current.expires_at > now)
    def release(self, owner: str, generation: int, now: float) -> bool:
        self._validate_identity(owner)
        for _ in range(16):
            current = self.store.read()
            if current is None or current.owner != owner or current.generation != generation:
                return False
            if self.store.compare_and_swap(current, Lease(None, generation, now)):
                return True
        raise LeaseError("lease release contention exceeded retry budget")

def lease_to_dict(lease: Lease) -> dict:
    """Credential-free serializable lease view for diagnostics."""
    return asdict(lease)
