"""TLS context policy for MFNF streams.

TLS protects confidentiality and authenticates the relay endpoint. Worker
authorization remains an application-layer responsibility implemented by
short-lived MFNF tickets; this module deliberately does not enable anonymous
or implicit client-certificate authentication.
"""
from __future__ import annotations

import ssl

from mfnf_protocol import ProtocolError


def create_client_context(cafile: str) -> ssl.SSLContext:
    """Create a TLS client context that requires CA and hostname validation."""
    if not isinstance(cafile, str) or not cafile:
        raise ProtocolError("a non-empty CA file path is required")
    try:
        context = ssl.create_default_context(
            purpose=ssl.Purpose.SERVER_AUTH, cafile=cafile
        )
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.check_hostname = True
        context.verify_mode = ssl.CERT_REQUIRED
        context.options |= ssl.OP_NO_COMPRESSION
        return context
    except (OSError, ssl.SSLError, ValueError) as exc:
        raise ProtocolError("unable to configure trusted TLS client") from exc


def create_server_context(certfile: str, keyfile: str) -> ssl.SSLContext:
    """Create a TLS 1.2+ server context with an explicitly supplied identity.

    This server context does not request client certificates. The coordinator
    must authenticate each worker using its short-lived run-scoped ticket.
    """
    if (not isinstance(certfile, str) or not certfile
            or not isinstance(keyfile, str) or not keyfile):
        raise ProtocolError("certificate and private-key paths are required")
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.options |= ssl.OP_NO_COMPRESSION
        context.load_cert_chain(certfile=certfile, keyfile=keyfile)
        return context
    except (OSError, ssl.SSLError, ValueError) as exc:
        raise ProtocolError("unable to load TLS server identity") from exc
