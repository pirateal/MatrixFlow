"""Fail-closed controller lease gate for BBS mutating requests.

This gate is an API ingress check, not a substitute for storage-level fencing.
For strict split-brain protection, all writes must ultimately pass through a
storage/replication authority that atomically enforces the controller epoch.
"""
from __future__ import annotations


class ControllerLeaseGuard:
    def __init__(self, witness_client, owner_id: str, epoch: int, lease_token: str):
        if not owner_id or int(epoch) < 1 or not lease_token:
            raise ValueError("INVALID_CONTROLLER_LEASE")
        self.witness = witness_client
        self.owner_id = owner_id
        self.epoch = int(epoch)
        self.lease_token = lease_token

    def require(self) -> None:
        # RuntimeError from the client is deliberately not swallowed:
        # an unreachable witness means the controller must stop mutating.
        if not self.witness.validate(self.owner_id, self.epoch, self.lease_token):
            raise PermissionError("CONTROLLER_LEASE_FENCED")


class ControllerLeaseRenewer:
    """Keep the active controller lease alive; stale credentials cannot renew."""
    def __init__(self, guard: ControllerLeaseGuard, lease_seconds: int = 30,
                 renew_interval: float = 8.0):
        import threading
        if renew_interval <= 0 or renew_interval >= lease_seconds:
            raise ValueError("INVALID_RENEW_INTERVAL")
        self.guard = guard
        self.lease_seconds = int(lease_seconds)
        self.renew_interval = float(renew_interval)
        self._stop = threading.Event()
        self._thread = None
        self.last_error = None

    def renew_once(self) -> None:
        try:
            self.guard.witness.renew(
                self.guard.owner_id, self.guard.epoch, self.guard.lease_token,
                self.lease_seconds,
            )
            self.last_error = None
        except Exception as exc:
            self.last_error = exc
            raise

    def start(self) -> None:
        import threading
        if self._thread and self._thread.is_alive():
            return
        self.renew_once()
        self._stop.clear()

        def run():
            while not self._stop.wait(self.renew_interval):
                try:
                    self.renew_once()
                except Exception:
                    # Keep retrying. The API ingress guard independently
                    # validates each mutation and therefore remains fail-closed.
                    continue

        self._thread = threading.Thread(target=run, name="matrixflow-lease-renewer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=max(1.0, self.renew_interval + 1.0))
