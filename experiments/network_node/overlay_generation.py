#!/usr/bin/env python3
"""Small, thread-safe generation fence for MatrixFlow overlay sessions.

This module owns no sockets. It provides the state/identity boundary used by
controller and worker supervisors: every accepted session must present the
current generation and epoch, and a degraded generation can never be reused.
"""
from dataclasses import dataclass
import secrets
import threading
from typing import Iterable


STATES = ("FORMING", "READY", "DEGRADED", "DRAINING")


@dataclass(frozen=True)
class GenerationSnapshot:
    generation: int
    epoch: str
    state: str
    expected_workers: tuple
    admitted_workers: tuple
    failure: str | None


class OverlayGenerationFence:
    """Reject stale sessions and coordinate whole-overlay generation changes."""

    def __init__(self, expected_workers: Iterable[str], epoch_factory=None):
        workers = tuple(sorted(set(expected_workers)))
        if not workers or any(not isinstance(w, str) or not w for w in workers):
            raise ValueError("expected_workers must contain unique non-empty IDs")
        self.expected_workers = workers
        self._epoch_factory = epoch_factory or (lambda: secrets.token_hex(16))
        self._lock = threading.RLock()
        self.generation = 1
        self.epoch = self._new_epoch()
        self.state = "FORMING"
        self.admitted = set()
        self.failure = None

    def _new_epoch(self):
        epoch = self._epoch_factory()
        if not isinstance(epoch, str) or len(epoch) != 32:
            raise ValueError("epoch factory must return 128-bit hex text")
        try:
            bytes.fromhex(epoch)
        except ValueError as exc:
            raise ValueError("epoch must be hexadecimal") from exc
        return epoch.lower()

    def snapshot(self):
        with self._lock:
            return GenerationSnapshot(
                self.generation, self.epoch, self.state,
                self.expected_workers, tuple(sorted(self.admitted)), self.failure,
            )

    def admit(self, worker_id, generation, epoch):
        """Admit exactly one expected worker to the currently forming epoch."""
        with self._lock:
            if self.state != "FORMING":
                return False
            if generation != self.generation or not secrets.compare_digest(
                str(epoch), self.epoch
            ):
                return False
            if worker_id not in self.expected_workers or worker_id in self.admitted:
                return False
            self.admitted.add(worker_id)
            return True

    def release(self, worker_id, generation, epoch):
        """Release a failed pre-READY admission so that worker may retry."""
        with self._lock:
            if (self.state != "FORMING" or generation != self.generation or
                    not secrets.compare_digest(str(epoch), self.epoch)):
                return False
            if worker_id not in self.admitted:
                return False
            self.admitted.remove(worker_id)
            return True

    def mark_ready(self, generation, epoch):
        with self._lock:
            if generation != self.generation or not secrets.compare_digest(
                str(epoch), self.epoch
            ):
                return False
            if self.state != "FORMING" or self.admitted != set(self.expected_workers):
                return False
            self.state = "READY"
            return True

    def degrade(self, generation, epoch, reason):
        """Fence the whole generation after any established-session failure."""
        with self._lock:
            if generation != self.generation or not secrets.compare_digest(
                str(epoch), self.epoch
            ):
                return False
            if self.state != "READY":
                return False
            self.state = "DEGRADED"
            self.failure = str(reason)[:240]
            return True

    def begin_drain(self, generation, epoch):
        with self._lock:
            if generation != self.generation or not secrets.compare_digest(
                str(epoch), self.epoch
            ):
                return False
            if self.state != "DEGRADED":
                return False
            self.state = "DRAINING"
            return True

    def reform(self):
        """Start a clean generation; callers must close old sockets before this."""
        with self._lock:
            if self.state != "DRAINING":
                raise RuntimeError("generation can reform only after DRAINING")
            old_epoch = self.epoch
            self.generation += 1
            self.epoch = self._new_epoch()
            if secrets.compare_digest(old_epoch, self.epoch):
                raise RuntimeError("epoch factory repeated an old epoch")
            self.admitted.clear()
            self.failure = None
            self.state = "FORMING"
            return self.snapshot()
