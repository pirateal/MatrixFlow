#!/usr/bin/env python3
"""Pinned TLS 1.3 end-to-end stream layered over a socket-like transport.

The transport may be a raw TCP socket or MatrixFlow's WebSocket byte stream.
For a relayed path, the peer certificate is pinned using a SHA-256 fingerprint
obtained from the authenticated GitHub Actions rendezvous record. The relay
therefore forwards TLS ciphertext and never receives worker credentials or
MatrixFlow packet contents in plaintext.
"""
import hashlib
import hmac
import re
import socket
import ssl
import threading


_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_READ = 64 * 1024


def certificate_sha256(certfile):
    """Return the lowercase SHA-256 fingerprint of a PEM certificate."""
    with open(certfile, "r", encoding="ascii") as handle:
        pem = handle.read()
    der = ssl.PEM_cert_to_DER_cert(pem)
    return hashlib.sha256(der).hexdigest()


class TLSByteStream:
    """Blocking socket-like TLS 1.3 stream using ssl.MemoryBIO.

    The client deliberately performs certificate pinning instead of PKI
    hostname validation: the short-lived controller certificate fingerprint
    is distributed in a run-scoped rendezvous record fetched over GitHub's
    authenticated HTTPS API. The pin is checked immediately after the TLS
    handshake and before the caller can send application data.
    """

    def __init__(self, transport, *, server_side=False, certfile=None,
                 keyfile=None, expected_fingerprint=None,
                 handshake_timeout=20):
        self.transport = transport
        self.server_side = bool(server_side)
        # Serialize SSLObject operations, but never hold that lock while
        # waiting on the transport. A dedicated transport-read lock lets one
        # reader and one writer safely feed MemoryBIO in a full-duplex session.
        self._ssl_lock = threading.RLock()
        self._recv_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._transport_read_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._eof = False
        self._incoming = ssl.MemoryBIO()
        self._outgoing = ssl.MemoryBIO()

        if self.server_side:
            if not certfile or not keyfile:
                raise ValueError("TLS server requires a certificate and private key")
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=certfile, keyfile=keyfile)
        else:
            if not isinstance(expected_fingerprint, str) or not _FINGERPRINT_RE.fullmatch(
                expected_fingerprint.lower()
            ):
                raise ValueError("TLS client requires a 64-character SHA-256 certificate pin")
            self.expected_fingerprint = expected_fingerprint.lower()
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            # No CA/hostname trust is used here. The exact certificate is
            # pinned below before any application frame is sent.
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE

        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.maximum_version = ssl.TLSVersion.TLSv1_3
        context.options |= getattr(ssl, "OP_NO_COMPRESSION", 0)
        self._ssl = context.wrap_bio(
            self._incoming, self._outgoing, server_side=self.server_side
        )

        raw_socket = self._raw_socket()
        if raw_socket is not None:
            # The outer TCP connection carries latency-sensitive TLS records
            # and multiplexed frames. AF_UNIX socketpairs used in local tests
            # do not support TCP options, so only tune IP sockets.
            if raw_socket.family in (socket.AF_INET, socket.AF_INET6):
                raw_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw_socket.settimeout(handshake_timeout)
        try:
            self._handshake()
            peer_cert = self._ssl.getpeercert(binary_form=True)
            if self.server_side:
                # The worker is authenticated at the application layer by
                # validating its short-lived GitHub Actions token over TLS.
                self.peer_fingerprint = None
            else:
                if not peer_cert:
                    raise PermissionError("TLS controller did not present a certificate")
                self.peer_fingerprint = hashlib.sha256(peer_cert).hexdigest()
                if not hmac.compare_digest(
                    self.peer_fingerprint, self.expected_fingerprint
                ):
                    raise PermissionError("TLS controller certificate pin mismatch")
        except Exception:
            self.close()
            raise
        finally:
            if raw_socket is not None:
                try:
                    raw_socket.settimeout(None)
                except OSError:
                    pass

    def _raw_socket(self):
        if isinstance(self.transport, socket.socket):
            return self.transport
        candidate = getattr(self.transport, "sock", None)
        return candidate if isinstance(candidate, socket.socket) else None

    def _flush_locked(self):
        # Drain all currently queued TLS records in order and emit them as one
        # transport write. On WebSocket this becomes one binary message rather
        # than one message per 16 KiB TLS record.
        with self._flush_lock:
            chunks = []
            while True:
                with self._ssl_lock:
                    data = self._outgoing.read()
                if not data:
                    break
                chunks.append(data)
            if chunks:
                self.transport.sendall(b"".join(chunks))

    def _receive_locked(self):
        # Called only while _transport_read_lock is held. A waiting writer can
        # acquire this lock after one transport read even if recv() continues
        # waiting for more application data.
        with self._ssl_lock:
            if self._incoming.pending or self._eof:
                return
        data = self.transport.recv(_MAX_READ)
        with self._ssl_lock:
            if not data:
                if not self._eof:
                    self._eof = True
                    self._incoming.write_eof()
                return
            self._incoming.write(data)

    def _receive_transport(self):
        with self._transport_read_lock:
            self._receive_locked()

    def _handshake(self):
        while True:
            try:
                with self._ssl_lock:
                    self._ssl.do_handshake()
                self._flush_locked()
                return
            except ssl.SSLWantReadError:
                self._flush_locked()
                self._receive_transport()
                with self._ssl_lock:
                    if self._eof:
                        raise ConnectionError("transport closed during TLS handshake")
            except ssl.SSLWantWriteError:
                self._flush_locked()

    def sendall(self, data):
        view = memoryview(data)
        with self._send_lock:
            if self._closed:
                raise ConnectionError("TLS stream is closed")
            pending_plaintext = 0
            while view:
                try:
                    with self._ssl_lock:
                        sent = self._ssl.write(view)
                    if sent <= 0:
                        raise ConnectionError("TLS write made no progress")
                    view = view[sent:]
                    pending_plaintext += sent
                    # Bound BIO buffering while batching several TLS records
                    # into one underlying TCP/WebSocket write.
                    if pending_plaintext >= 64 * 1024 or not view:
                        self._flush_locked()
                        pending_plaintext = 0
                except ssl.SSLWantWriteError:
                    self._flush_locked()
                    pending_plaintext = 0
                except ssl.SSLWantReadError:
                    self._flush_locked()
                    pending_plaintext = 0
                    self._receive_transport()
                    with self._ssl_lock:
                        if self._eof:
                            raise ConnectionError("TLS peer closed during write")

    def recv(self, size):
        if size <= 0:
            return b""
        with self._recv_lock:
            if self._closed:
                return b""
            while True:
                try:
                    with self._ssl_lock:
                        data = self._ssl.read(size)
                    self._flush_locked()
                    return data
                except ssl.SSLWantReadError:
                    self._flush_locked()
                    self._receive_transport()
                    with self._ssl_lock:
                        if self._eof:
                            try:
                                return self._ssl.read(size)
                            except (ssl.SSLEOFError, ssl.SSLZeroReturnError):
                                return b""
                except ssl.SSLWantWriteError:
                    self._flush_locked()
                except ssl.SSLZeroReturnError:
                    return b""
                except ssl.SSLEOFError as exc:
                    raise ConnectionError("TLS transport closed without close_notify") from exc

    def send_websocket_ping(self, payload=b"matrixflow-tls-pending"):
        """Send a WebSocket control ping without bypassing TLS application data."""
        sender = getattr(self.transport, "_send_ws_frame", None)
        if sender is None:
            return False
        sender(bytes(payload[:125]), opcode=9)
        return True

    def settimeout(self, timeout):
        raw_socket = self._raw_socket()
        if raw_socket is None:
            raise OSError("underlying transport does not expose socket timeouts")
        raw_socket.settimeout(timeout)

    def shutdown(self, how=socket.SHUT_RDWR):
        # Do not acquire the TLS I/O lock here. A reader can be blocked in
        # transport.recv() while holding it; shutdown must interrupt that read.
        shutdown = getattr(self.transport, "shutdown", None)
        if shutdown is not None:
            try:
                shutdown(how)
            except OSError:
                pass
        else:
            self.close()

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self.transport, "close", None)
            if close is not None:
                close()
