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
