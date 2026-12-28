"""Coordinator-side TLS accept and worker authentication for MFNF sessions."""
from __future__ import annotations

import hmac
import ssl
from typing import Mapping

from mfnf_worker_session import (
    PROTOCOL_VERSION, SessionError, recv_record, registration_proof, send_record,
)


def accept_worker(listener, tls_context: ssl.SSLContext,
                  worker_secrets: Mapping[str, bytes]):
    """Accept one outbound worker connection and authenticate its registration.

    Returns (TLS socket, worker_id). The caller owns the returned socket.
    """
    raw, _address = listener.accept()
    try:
        conn = tls_context.wrap_socket(raw, server_side=True)
        hello = recv_record(conn)
        worker_id = hello.get("worker_id")
        if hello.get("kind") != "register" or hello.get("version") != PROTOCOL_VERSION:
            raise SessionError("invalid worker registration")
        if not isinstance(worker_id, str) or worker_id not in worker_secrets:
            raise SessionError("unknown worker identity")
        expected = registration_proof(worker_secrets[worker_id], worker_id)
        if not hmac.compare_digest(str(hello.get("auth", "")), expected):
            raise SessionError("worker authentication failed")
        send_record(conn, {"kind": "registered", "version": PROTOCOL_VERSION,
                           "worker_id": worker_id})
        return conn, worker_id
    except Exception:
        raw.close()
        raise



def dispatch_one_queued_tile(conn, queue, worker_id: str, *,
                             queue_name: str | None = None,
                             lease_seconds: float = 60.0,
                             now: float | None = None):
    """Claim one tile for this authenticated worker, send it, and commit its result.

    The lease token remains coordinator-local. If transport fails, the lease is
    intentionally left to expire and be recovered by the durable queue.
    """
    from mfnf_durable_session import (
        commit_worker_session_result, task_record_from_lease,
    )

    target_queue = worker_id if queue_name is None else queue_name
    lease = queue.claim(
        worker_id, queue_name=target_queue,
        lease_seconds=lease_seconds, now=now,
    )
    if lease is None:
        return None
    task_record = task_record_from_lease(lease, worker_id)
    send_record(conn, task_record)
    result_record = recv_record(conn)
    return commit_worker_session_result(
        queue, lease, worker_id, result_record, now=now,
    )
