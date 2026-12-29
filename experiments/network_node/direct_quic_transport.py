#!/usr/bin/env python3
"""Pinned-certificate QUIC stream smoke test over an already-punched UDP socket.

This deliberately accepts a caller-owned, already-bound datagram socket so the
STUN mapping and simultaneous UDP punch are not lost by rebinding. The server
certificate is signed by a run-scoped private CA; that CA is carried inside the
pairwise X25519/HKDF + AES-GCM rendezvous record and loaded by the client as its
only trust anchor. This is an experiment, not yet a general peer transport.
"""
import asyncio
import hashlib
import hmac
import os
import socket
import ssl
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ALPN = "matrixflow-quic/1"
STREAM_COUNT = 4
BYTES_PER_STREAM = 256 * 1024
CONNECTION_TIMEOUT = 18
STREAM_TIMEOUT = 25


def create_server_identity(worker_name, output_dir):
    """Create an ephemeral CA and DNS-bound QUIC server certificate."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    not_before = now - timedelta(minutes=5)
    not_after = now + timedelta(days=1)

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f"MatrixFlow QUIC run CA {worker_name}")
    ])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False,
                key_encipherment=False, data_encipherment=False,
                key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=None, decipher_only=None,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf_name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, worker_name)
    ])
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(worker_name)]),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False,
                key_encipherment=False, data_encipherment=False,
                key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=None, decipher_only=None,
            ),
            critical=True,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    ca_pem = ca_cert.public_bytes(serialization.Encoding.PEM)
    leaf_pem = leaf_cert.public_bytes(serialization.Encoding.PEM)
    key_pem = leaf_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    certfile = directory / "quic-server-chain.pem"
    keyfile = directory / "quic-server.key"
    certfile.write_bytes(leaf_pem + ca_pem)
    keyfile.write_bytes(key_pem)
    os.chmod(keyfile, 0o600)

    return {
        "worker": worker_name,
        "ca_pem": ca_pem.decode("ascii"),
        "certfile": str(certfile),
        "keyfile": str(keyfile),
        "leaf_sha256": leaf_cert.fingerprint(hashes.SHA256()).hex(),
    }


def _payload(session, stream_index, size=BYTES_PER_STREAM):
    seed = hashlib.sha256(
        f"MatrixFlow/{session}/QUIC-stream/{stream_index}".encode("utf-8")
    ).digest()
    return (seed * ((size + len(seed) - 1) // len(seed)))[:size]


QUIC_AUTH_MAGIC = b"MFQAUTH1"


def quic_stream_auth_tag(auth_key, session, stream_id):
    if not isinstance(auth_key, bytes) or len(auth_key) != 32:
        raise ValueError("QUIC stream authentication key must be 256 bits")
    message = f"MatrixFlow/QUIC/1/{session}/{stream_id}".encode("utf-8")
    return hmac.new(auth_key, message, hashlib.sha256).digest()


def make_quic_stream_auth_frame(auth_key, session, stream_id):
    return QUIC_AUTH_MAGIC + quic_stream_auth_tag(auth_key, session, stream_id)


def verify_quic_stream_auth_frame(frame, auth_key, session, stream_id):
    if not isinstance(frame, bytes) or len(frame) != 8 + 32:
        return False
    if frame[:8] != QUIC_AUTH_MAGIC:
        return False
    expected = quic_stream_auth_tag(auth_key, session, stream_id)
    return hmac.compare_digest(frame[8:], expected)


def _quic_config(*, is_client, server_name=None, ca_pem=None):
    from aioquic.quic.configuration import QuicConfiguration

    config = QuicConfiguration(
        is_client=is_client,
        alpn_protocols=[ALPN],
        max_data=4 * 1024 * 1024,
        max_stream_data=2 * 1024 * 1024,
        idle_timeout=45,
        max_datagram_size=1200,
    )
    if is_client:
        if not server_name or not ca_pem:
            raise ValueError("QUIC client requires the pinned server name and CA")
        config.server_name = server_name
        config.load_verify_locations(cadata=ca_pem.encode("ascii") if isinstance(ca_pem, str) else ca_pem)
    return config


async def _run_server(sock, *, worker_name, certfile, keyfile, session, auth_key):
    from aioquic.asyncio.protocol import QuicConnectionProtocol
    from aioquic.asyncio.server import QuicServer

    config = _quic_config(is_client=False)
    config.load_cert_chain(certfile=certfile, keyfile=keyfile)
    completed = asyncio.Event()
    stream_results = []
    stream_errors = []
    loop = asyncio.get_running_loop()

    async def echo_stream(reader, writer):
        try:
            stream_id = writer.get_extra_info("stream_id")
            auth_frame = await asyncio.wait_for(
                reader.readexactly(8 + 32), timeout=STREAM_TIMEOUT
            )
            if not verify_quic_stream_auth_frame(
                auth_frame, auth_key, session, stream_id
            ):
                raise PermissionError("QUIC stream peer authentication failed")
            payload = await asyncio.wait_for(
                reader.readexactly(BYTES_PER_STREAM), timeout=STREAM_TIMEOUT
            )
            digest = hashlib.sha256(payload).hexdigest()
            writer.write(payload)
            await writer.drain()
            writer.write_eof()
            await writer.drain()
            # Stream drain / wait_closed only means local data was queued.
            # Wait for an application ACK from the client before shutting down
            # the QUIC connection, so its final echo cannot be discarded.
            ack = await asyncio.wait_for(reader.readexactly(8), timeout=STREAM_TIMEOUT)
            if ack != b"MFQACK1!":
                raise ValueError("invalid QUIC stream acknowledgement")
            stream_results.append({"bytes": len(payload), "sha256": digest})
            if len(stream_results) == STREAM_COUNT:
                completed.set()
        except Exception as exc:
            stream_errors.append(f"{type(exc).__name__}: {exc}")
            completed.set()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, ConnectionError):
                pass

    def stream_handler(reader, writer):
        asyncio.create_task(echo_stream(reader, writer))

    sock.setblocking(False)
    server = QuicServer(
        configuration=config,
        create_protocol=QuicConnectionProtocol,
        retry=True,
        stream_handler=stream_handler,
    )
    transport, _ = await loop.create_datagram_endpoint(lambda: server, sock=sock)
    started = time.perf_counter()
    try:
        await asyncio.wait_for(completed.wait(), timeout=CONNECTION_TIMEOUT + STREAM_TIMEOUT)
    finally:
        server.close()
        if not transport.is_closing():
            transport.close()

    if stream_errors:
        raise RuntimeError("QUIC server stream failed: " + "; ".join(stream_errors))
    if len(stream_results) != STREAM_COUNT:
        raise TimeoutError(
            f"QUIC server received {len(stream_results)}/{STREAM_COUNT} streams"
        )
    total_bytes = sum(item["bytes"] for item in stream_results)
    return {
        "role": "server",
        "worker": worker_name,
        "session": session,
        "alpn": ALPN,
        "streams": len(stream_results),
        "bytes_received": total_bytes,
        "stream_sha256": [item["sha256"] for item in stream_results],
        "elapsed_seconds": round(time.perf_counter() - started, 4),
    }


async def _run_client(sock, *, peer_endpoint, server_name, ca_pem, session, auth_key):
    from aioquic.asyncio.protocol import QuicConnectionProtocol
    from aioquic.quic.connection import QuicConnection

    config = _quic_config(
        is_client=True, server_name=server_name, ca_pem=ca_pem
    )
    config.migrate_to_preferred_address = False
    connection = QuicConnection(configuration=config)
    loop = asyncio.get_running_loop()
    sock.setblocking(False)
    transport, protocol = await loop.create_datagram_endpoint(
        lambda: QuicConnectionProtocol(connection),
        sock=sock,
    )

    try:
        # Let the remote peer finish switching the already-punched socket
        # from diagnostic probe handling to its QUIC listener. Keep this
        # orchestration delay outside the measured TLS/QUIC handshake time.
        await asyncio.sleep(2.0)
        handshake_started = time.perf_counter()
        protocol.connect(peer_endpoint)
        await asyncio.wait_for(protocol.wait_connected(), timeout=CONNECTION_TIMEOUT)
        handshake_ms = round((time.perf_counter() - handshake_started) * 1000.0, 3)

        ping_rtts = []
        for _ in range(5):
            ping_started = time.perf_counter()
            await asyncio.wait_for(protocol.ping(), timeout=5)
            ping_rtts.append((time.perf_counter() - ping_started) * 1000.0)

        started = time.perf_counter()

        async def transfer(index):
            payload = _payload(session, index)
            reader, writer = await protocol.create_stream()
            stream_id = writer.get_extra_info("stream_id")
            writer.write(make_quic_stream_auth_frame(auth_key, session, stream_id))
            writer.write(payload)
            await writer.drain()
            echoed = await asyncio.wait_for(
                reader.readexactly(len(payload)), timeout=STREAM_TIMEOUT
            )
            if echoed != payload:
                raise ValueError(f"QUIC stream {index} echo mismatch")
            # This ACK is sent on the reverse direction of the same stream.
            # The server retains the connection until all four ACKs arrive.
            writer.write(b"MFQACK1!")
            await writer.drain()
            writer.write_eof()
            await writer.drain()
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, ConnectionError):
                pass
            return {
                "stream": index,
                "bytes": len(echoed),
                "sha256": hashlib.sha256(echoed).hexdigest(),
            }

        stream_results = await asyncio.wait_for(
            asyncio.gather(*(transfer(i) for i in range(STREAM_COUNT))),
            timeout=STREAM_TIMEOUT + 5,
        )
        elapsed = time.perf_counter() - started
        total_bytes = sum(item["bytes"] for item in stream_results)
        return {
            "role": "client",
            "peer": server_name,
            "session": session,
            "alpn": ALPN,
            "tls": "TLS 1.3 (aioquic)",
            "certificate_validation": "run-scoped private CA + DNS SAN",
            "handshake_ms": handshake_ms,
            "ping_rtt_ms_p50": round(sorted(ping_rtts)[len(ping_rtts) // 2], 3),
            "ping_rtt_ms_p95": round(sorted(ping_rtts)[-1], 3),
            "streams": len(stream_results),
            "bytes_echoed": total_bytes,
            "elapsed_seconds": round(elapsed, 4),
            "throughput_mbps": round(total_bytes * 8 / max(elapsed, 1e-9) / 1_000_000, 3),
            "stream_sha256": [item["sha256"] for item in stream_results],
            "sha256_verified": True,
        }
    finally:
        protocol.close()
        transport.close()


def run_quic_transport(sock, *, role, session, auth_key, peer_endpoint=None,
                       server_name=None, ca_pem=None, certfile=None, keyfile=None):
    """Run a QUIC echo test over the caller's existing UDP socket.

    Server role is the listener; client role opens four independent bidirectional
    streams. The same socket used for STUN and UDP punching is retained.
    """
    if role == "server":
        if not certfile or not keyfile:
            raise ValueError("QUIC server requires its run-scoped certificate and key")
        return asyncio.run(_run_server(
            sock, worker_name=server_name or "matrixflow-server",
            certfile=certfile, keyfile=keyfile, session=session, auth_key=auth_key,
        ))
    if role == "client":
        if not peer_endpoint or not server_name or not ca_pem:
            raise ValueError("QUIC client requires endpoint, server name, and CA")
        return asyncio.run(_run_client(
            sock, peer_endpoint=peer_endpoint, server_name=server_name,
            ca_pem=ca_pem, session=session, auth_key=auth_key,
        ))
    raise ValueError("role must be 'client' or 'server'")
