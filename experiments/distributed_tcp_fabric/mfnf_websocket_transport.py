"""Minimal RFC 6455 binary-message stream adapter for MFNF over HTTPS tunnels.

The adapter exposes socket-like sendall/recv methods so the existing framed
MFNF record protocol can run over a WebSocket connection. It intentionally
supports one binary message per sendall call and bounded frames only.
"""
from __future__ import annotations

import base64
import hashlib
import os
import secrets
import socket
import ssl
import struct
from urllib.parse import urlsplit

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_FRAME = 8 * 1024 * 1024
_PATH = "/mfnf/v1"


def _recv_exact(sock, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise EOFError("WebSocket peer closed")
        data.extend(part)
    return bytes(data)


class WebSocketStream:
    """Socket-like byte stream carried in WebSocket binary messages."""

    def __init__(self, sock, *, client_side: bool):
        self.sock = sock
        self.client_side = client_side
        self._pending = bytearray()
        self.closed = False

    def sendall(self, data: bytes) -> None:
        if self.closed:
            raise OSError("WebSocket stream is closed")
        payload = bytes(data)
        if len(payload) > _MAX_FRAME:
            raise ValueError("WebSocket message exceeds configured maximum")
        first = 0x82  # FIN + binary
        size = len(payload)
        mask_bit = 0x80 if self.client_side else 0
        if size < 126:
            header = bytes((first, mask_bit | size))
        elif size <= 0xFFFF:
            header = bytes((first, mask_bit | 126)) + struct.pack("!H", size)
        else:
            header = bytes((first, mask_bit | 127)) + struct.pack("!Q", size)
        if self.client_side:
            mask = secrets.token_bytes(4)
            masked = bytes(value ^ mask[i & 3] for i, value in enumerate(payload))
            self.sock.sendall(header + mask + masked)
        else:
            self.sock.sendall(header + payload)

    def _next_message(self) -> bytes:
        while True:
            first, second = _recv_exact(self.sock, 2)
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            size = second & 0x7F
            if size == 126:
                size = struct.unpack("!H", _recv_exact(self.sock, 2))[0]
            elif size == 127:
                size = struct.unpack("!Q", _recv_exact(self.sock, 8))[0]
            if size > _MAX_FRAME:
                raise ValueError("WebSocket frame exceeds configured maximum")
            mask = _recv_exact(self.sock, 4) if masked else b""
            payload = _recv_exact(self.sock, size) if size else b""
            if masked:
                payload = bytes(value ^ mask[i & 3] for i, value in enumerate(payload))
            if opcode == 0x8:
                self.closed = True
                return b""
            if opcode == 0x9:
                self._send_control(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode not in (0x2, 0x0):
                raise ValueError("MFNF WebSocket transport accepts binary messages only")
            if not fin:
                raise ValueError("fragmented WebSocket messages are not supported")
            return payload

    def _send_control(self, opcode: int, payload: bytes) -> None:
        if len(payload) > 125:
            raise ValueError("invalid WebSocket control frame")
        header = bytes((0x80 | opcode, len(payload)))
        if self.client_side:
            mask = secrets.token_bytes(4)
            masked = bytes(value ^ mask[i & 3] for i, value in enumerate(payload))
            self.sock.sendall(header[:1] + bytes((0x80 | len(payload),)) + mask + masked)
        else:
            self.sock.sendall(header + payload)

    def recv(self, count: int) -> bytes:
        if count <= 0:
            return b""
        while not self._pending and not self.closed:
            self._pending.extend(self._next_message())
        if not self._pending:
            return b""
        result = bytes(self._pending[:count])
        del self._pending[:count]
        return result

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._send_control(0x8, b"")
        except OSError:
            pass
        self.closed = True
        self.sock.close()


def accept_websocket(sock: socket.socket) -> WebSocketStream:
    """Accept one HTTP WebSocket upgrade on an already accepted socket."""
    request = bytearray()
    while b"\r\n\r\n" not in request:
        part = sock.recv(1024)
        if not part:
            raise EOFError("peer closed during WebSocket handshake")
        request.extend(part)
        if len(request) > 16 * 1024:
            raise ValueError("WebSocket handshake headers too large")
    header_bytes, extra = bytes(request).split(b"\r\n\r\n", 1)
    lines = header_bytes.decode("latin-1").split("\r\n")
    if not lines[0].startswith("GET " + _PATH + " "):
        raise ValueError("unexpected WebSocket request path")
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    if headers.get("upgrade", "").lower() != "websocket":
        raise ValueError("missing WebSocket upgrade")
    if "upgrade" not in headers.get("connection", "").lower():
        raise ValueError("missing Connection: Upgrade")
    key = headers.get("sec-websocket-key")
    if not key or headers.get("sec-websocket-version") != "13":
        raise ValueError("invalid WebSocket handshake")
    accept = base64.b64encode(
        hashlib.sha1((key + _GUID).encode("ascii")).digest()
    ).decode("ascii")
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ).encode("ascii")
    sock.sendall(response)
    stream = WebSocketStream(sock, client_side=False)
    if extra:
        stream._pending.extend(extra)
    return stream


def connect_websocket(url: str, *, timeout: float = 10.0, ca_file: str | None = None) -> WebSocketStream:
    """Connect to a wss:// endpoint using the system CA store and hostname checks."""
    parsed = urlsplit(url)
    if parsed.scheme != "wss" or not parsed.hostname:
        raise ValueError("worker endpoint must be a wss:// URL")
    if parsed.path not in ("", "/"):
        raise ValueError("endpoint URL must not include a path")
    host = parsed.hostname
    port = parsed.port or 443
    raw = socket.create_connection((host, port), timeout=timeout)
    context = ssl.create_default_context(cafile=ca_file)
    try:
        conn = context.wrap_socket(raw, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {_PATH} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        conn.sendall(request)
        response = bytearray()
        while b"\r\n\r\n" not in response:
            part = conn.recv(1024)
            if not part:
                raise EOFError("peer closed during WebSocket handshake")
            response.extend(part)
            if len(response) > 16 * 1024:
                raise ValueError("WebSocket response headers too large")
        header_bytes, extra = bytes(response).split(b"\r\n\r\n", 1)
        lines = header_bytes.decode("latin-1").split("\r\n")
        if not lines[0].startswith("HTTP/1.1 101 "):
            raise ConnectionError("WebSocket upgrade was rejected")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        expected = base64.b64encode(
            hashlib.sha1((key + _GUID).encode("ascii")).digest()
        ).decode("ascii")
        if headers.get("sec-websocket-accept") != expected:
            raise ConnectionError("invalid WebSocket accept digest")
        stream = WebSocketStream(conn, client_side=True)
        if extra:
            stream._pending.extend(extra)
        return stream
    except Exception:
        raw.close()
        raise
