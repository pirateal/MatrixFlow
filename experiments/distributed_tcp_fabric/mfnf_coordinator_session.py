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
