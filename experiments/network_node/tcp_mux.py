#!/usr/bin/env python3
"""MatrixFlow multiplexed TCP streams over an existing authenticated byte stream.

The caller supplies an already-authenticated TLS socket. This module does not
perform authentication or create network listeners; it multiplexes bounded,
length-prefixed OPEN/OK/ERROR/DATA/CLOSE frames over that socket.
"""
import json
import queue
import select
import socket
import struct
import threading
import itertools
import time

MAX_FRAME = 96 * 1024
CHUNK = 64 * 1024
_BINARY_DATA_MAGIC = b"\x00MF"
_BINARY_DATA_HEADER = struct.Struct("!I")


def _recv_exact(sock, size):
    parts = []
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("multiplexed transport closed")
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


class MuxTunnel:
    """Threaded full-duplex stream multiplexer over one reliable socket."""

    def __init__(self, transport, on_open=None, stream_id_start=1,
                 heartbeat_interval=20.0, on_failure=None):
        self.transport = transport
        self.on_open = on_open
        self.on_failure = on_failure
        self._failure_notified = threading.Event()
        self._send_lock = threading.Lock()
        self._lock = threading.RLock()
        self._streams = {}
        self._open_slots = threading.BoundedSemaphore(64)
        self._ids = itertools.count(stream_id_start, 2)
        self._closed = threading.Event()
        self._closing = threading.Event()
        self._shutdown_ack = threading.Event()
        self._heartbeat_interval = max(0.05, float(heartbeat_interval))
        self._threads_lock = threading.Lock()
        self._threads = set()
        self._reader = self._spawn(self._read_loop)
        self._heartbeat = self._spawn(self._heartbeat_loop)

    def _spawn(self, target, *args):
        """Start and track a transport thread so close() can join it."""
        def run():
            try:
                target(*args)
            finally:
                with self._threads_lock:
                    self._threads.discard(threading.current_thread())

        thread = threading.Thread(target=run, daemon=True)
        with self._threads_lock:
            if self._closed.is_set():
                raise RuntimeError("cannot start a thread on a closed tunnel")
            self._threads.add(thread)
        try:
            thread.start()
        except RuntimeError:
            with self._threads_lock:
                self._threads.discard(thread)
            raise
        return thread

    def _notify_failure(self, exc):
        if self.on_failure is None or self._failure_notified.is_set():
            return
        self._failure_notified.set()
        try:
            self.on_failure(exc)
        except Exception as callback_error:
            print("MUX_FAILURE_CALLBACK_ERROR", type(callback_error).__name__,
                  str(callback_error)[:160], flush=True)

    def _send_packet(self, packet):
        with self._send_lock:
            if self._closed.is_set() or self._closing.is_set():
                raise ConnectionError("tunnel is closing or closed")
            self.transport.sendall(packet)

    def _send(self, message):
        raw = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if not raw or len(raw) > MAX_FRAME:
            raise ValueError("invalid multiplex frame size")
        self._send_packet(struct.pack("!I", len(raw)) + raw)

    def _send_data(self, stream_id, data):
        # Binary DATA avoids base64 expansion and JSON work on the hot path.
        if type(stream_id) is not int or stream_id <= 0:
            raise ValueError("invalid multiplex DATA stream ID")
        if not data or len(data) > CHUNK:
            raise ValueError("invalid multiplex DATA chunk size")
        body = _BINARY_DATA_MAGIC + _BINARY_DATA_HEADER.pack(stream_id) + data
        if len(body) > MAX_FRAME:
            raise ValueError("multiplex DATA frame exceeds limit")
        self._send_packet(struct.pack("!I", len(body)) + body)

    @staticmethod
    def _wake_stream(state):
        try:
            state["wake_write"].send(b"\\x00")
        except (BlockingIOError, OSError):
            # A pending wake byte already makes the pump runnable.
            pass

    @staticmethod
    def _queue_stream_data(state, item):
        state["in"].put(item)
        MuxTunnel._wake_stream(state)

    def _new_stream(self, stream_id):
        inbound = queue.Queue(maxsize=64)
        wake_read, wake_write = socket.socketpair()
        wake_read.setblocking(False)
        wake_write.setblocking(False)
        ready = threading.Event()
        state = {
            "in": inbound, "ready": ready, "error": None,
            "wake_read": wake_read, "wake_write": wake_write,
        }
        with self._lock:
            self._streams[stream_id] = state
        return state

    def open_stream(self, metadata, timeout=10):
        """Open a remote stream; return a socket-like local endpoint."""
        if not isinstance(metadata, dict):
            raise TypeError("stream metadata must be an object")
        stream_id = next(self._ids)
        local, pump_sock = socket.socketpair()
        state = self._new_stream(stream_id)
        self._spawn(self._pump, stream_id, pump_sock, state)
        self._send({"t": "OPEN", "id": stream_id, "meta": metadata})
        if not state["ready"].wait(timeout):
            self._finish(stream_id)
            local.close()
            raise TimeoutError("remote stream open timed out")
        if state["error"]:
            local.close()
            raise ConnectionError(state["error"])
        return local

    def _heartbeat_loop(self):
        # Keep long-lived reverse tunnels alive while workers perform quiet
        # setup tasks (package installation, scheduler startup, etc.).
        while not self._closed.wait(self._heartbeat_interval):
            if self._closing.is_set():
                return
            try:
                self._send({"t": "PING", "id": 0, "ts": time.monotonic_ns()})
            except (OSError, ConnectionError) as exc:
                if not self._closing.is_set():
                    self._notify_failure(exc)
                self._closed.set()
                try:
                    self.transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return

    def _read_loop(self):
        try:
            while not self._closed.is_set():
                size = struct.unpack("!I", _recv_exact(self.transport, 4))[0]
                if size < 2 or size > MAX_FRAME:
                    raise ValueError("invalid multiplex frame length")
                frame = _recv_exact(self.transport, size)
                if frame.startswith(_BINARY_DATA_MAGIC):
                    if len(frame) < len(_BINARY_DATA_MAGIC) + _BINARY_DATA_HEADER.size:
                        raise ValueError("truncated multiplex DATA header")
                    offset = len(_BINARY_DATA_MAGIC)
                    sid = _BINARY_DATA_HEADER.unpack(
                        frame[offset:offset + _BINARY_DATA_HEADER.size]
                    )[0]
                    data = frame[offset + _BINARY_DATA_HEADER.size:]
                    if sid <= 0 or not data or len(data) > CHUNK:
                        raise ValueError("invalid multiplex DATA frame")
                    with self._lock:
                        state = self._streams.get(sid)
                    if state:
                        self._queue_stream_data(state, data)
                    continue
                msg = json.loads(frame)
                typ, sid = msg.get("t"), msg.get("id")
                if typ == "OPEN":
                    if not self._open_slots.acquire(blocking=False):
                        self._send({"t": "ERROR", "id": sid,
                                    "error": "too many concurrent OPEN requests"})
                        continue
                    try:
                        self._spawn(self._dispatch_open, sid, msg.get("meta", {}))
                    except RuntimeError:
                        self._open_slots.release()
                        self._send({"t": "ERROR", "id": sid,
                                    "error": "could not schedule OPEN"})
                        raise
                elif typ in ("OK", "ERROR"):
                    with self._lock:
                        state = self._streams.get(sid)
                    if state:
                        if typ == "ERROR":
                            state["error"] = str(msg.get("error", "remote open failed"))
                        state["ready"].set()
                elif typ == "PING":
                    self._send({"t": "PONG", "id": 0, "ts": msg.get("ts")})
                elif typ == "PONG":
                    continue
                elif typ == "SHUTDOWN":
                    if sid != 0:
                        raise ValueError("invalid transport shutdown frame")
                    # Acknowledge before closing so the sender knows the
                    # orderly shutdown marker was consumed by the peer.
                    self._send({"t": "SHUTDOWN_ACK", "id": 0})
                    print("MUX_SHUTDOWN_ACK_SENT", flush=True)
                    print("MUX_SHUTDOWN_RECEIVED", flush=True)
                    self._closed.set()
                    with self._lock:
                        states = list(self._streams.values())
                    for state in states:
                        try:
                            state["in"].put_nowait(None)
                        except queue.Full:
                            pass
                        self._wake_stream(state)
                        state["ready"].set()
                    return
                elif typ == "SHUTDOWN_ACK":
                    if sid != 0:
                        raise ValueError("invalid transport shutdown acknowledgement")
                    self._shutdown_ack.set()
                    print("MUX_SHUTDOWN_ACK_RECEIVED", flush=True)
                    self._closed.set()
                    return
                elif typ == "CLOSE":
                    with self._lock:
                        state = self._streams.get(sid)
                    if state:
                        self._queue_stream_data(state, None)
                else:
                    raise ValueError("unknown multiplex frame")
        except (OSError, ValueError, ConnectionError, json.JSONDecodeError) as exc:
            if not self._closing.is_set():
                self._notify_failure(exc)
            self._closed.set()
            with self._lock:
                states = list(self._streams.values())
            print("MUX_READ_ERROR", type(exc).__name__, str(exc)[:200], flush=True)
            for state in states:
                try:
                    state["in"].put_nowait(None)
                except queue.Full:
                    pass
                self._wake_stream(state)
                state["ready"].set()
                state["error"] = str(exc)

    def _dispatch_open(self, sid, metadata):
        """Run route establishment away from the reader thread.

        An OPEN handler may itself wait for another stream's OK response.
        Keeping it off the reader thread prevents cross-direction deadlocks.
        """
        try:
            self._accept_open(sid, metadata)
        finally:
            self._open_slots.release()

    def _accept_open(self, sid, metadata):
        if type(sid) is not int or sid <= 0 or not isinstance(metadata, dict):
            self._send({"t": "ERROR", "id": sid, "error": "invalid OPEN"})
            return
        with self._lock:
            if sid in self._streams:
                self._send({"t": "ERROR", "id": sid, "error": "duplicate stream id"})
                return
        state = self._new_stream(sid)
        try:
            if self.on_open is None:
                raise PermissionError("inbound streams are disabled")
            upstream = self.on_open(metadata)
            if not isinstance(upstream, socket.socket):
                raise TypeError("stream handler must return a socket")
            self._send({"t": "OK", "id": sid})
            self._spawn(self._pump, sid, upstream, state)
        except Exception as exc:
            print("MUX_OPEN_ERROR", sid, type(exc).__name__, str(exc)[:200], flush=True)
            state["error"] = str(exc)
            state["ready"].set()
            self._send({"t": "ERROR", "id": sid, "error": str(exc)[:256]})
            with self._lock:
                self._streams.pop(sid, None)

    def _pump(self, sid, endpoint, state):
        wake_read = state["wake_read"]
        try:
            endpoint.setblocking(False)
            local_eof = False
            remote_eof = False
            while not self._closed.is_set() and not (local_eof and remote_eof):
                readers = [wake_read]
                if not local_eof:
                    readers.append(endpoint)
                readable, _, _ = select.select(readers, [], [])
                if wake_read in readable:
                    while True:
                        try:
                            if not wake_read.recv(4096):
                                break
                        except BlockingIOError:
                            break
                if endpoint in readable:
                    data = endpoint.recv(CHUNK)
                    if not data:
                        local_eof = True
                        self._send({"t": "CLOSE", "id": sid})
                    else:
                        self._send_data(sid, data)
                # Drain queued chunks after one wake rather than polling every
                # 20 ms, reducing per-chunk latency without busy-waiting.
                while True:
                    try:
                        incoming = state["in"].get_nowait()
                    except queue.Empty:
                        break
                    if incoming is None:
                        remote_eof = True
                        try:
                            endpoint.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass
                    else:
                        endpoint.setblocking(True)
                        endpoint.sendall(incoming)
                        endpoint.setblocking(False)
        except (OSError, ConnectionError, ValueError) as exc:
            print("MUX_STREAM_ERROR", sid, type(exc).__name__, str(exc)[:200], flush=True)
        finally:
            endpoint.close()
            wake_read.close()
            state["wake_write"].close()
            with self._lock:
                self._streams.pop(sid, None)

    def _finish(self, sid):
        with self._lock:
            state = self._streams.pop(sid, None)
        if state:
            try:
                state["in"].put_nowait(None)
            except queue.Full:
                pass
            self._wake_stream(state)
        try:
            self._send({"t": "CLOSE", "id": sid})
        except (OSError, ConnectionError):
            pass

    def close(self, graceful=False, shutdown_timeout=1.0):
        # Serialize GOAWAY with all other frames so no heartbeat or DATA frame
        # can be written after the shutdown marker. Wait briefly for the peer
        # to acknowledge receipt before closing the underlying transport.
        sent_shutdown = False
        with self._send_lock:
            if not self._closed.is_set():
                if graceful:
                    self._closing.set()
                    raw = json.dumps(
                        {"t": "SHUTDOWN", "id": 0}, separators=(",", ":")
                    ).encode("utf-8")
                    try:
                        self.transport.sendall(struct.pack("!I", len(raw)) + raw)
                        sent_shutdown = True
                        print("MUX_SHUTDOWN_SENT", flush=True)
                    except OSError as exc:
                        print("MUX_SHUTDOWN_SEND_ERROR " + type(exc).__name__ + " " + str(exc)[:160], flush=True)
                else:
                    self._closing.set()
                    self._closed.set()
        if sent_shutdown:
            acknowledged = self._shutdown_ack.wait(max(0.0, float(shutdown_timeout)))
            print("MUX_SHUTDOWN_ACK_WAIT " + ("received" if acknowledged else "timeout"), flush=True)

        self._closed.set()
        try:
            self.transport.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.transport.close()

        # Wake every stream pump before joining it. A daemon reader or pump
        # still writing to stdout during interpreter finalization can abort
        # Python with _enter_buffered_busy; transport shutdown must be joined.
        with self._lock:
            states = list(self._streams.values())
        for state in states:
            try:
                state["in"].put_nowait(None)
            except queue.Full:
                pass
            self._wake_stream(state)

        deadline = time.monotonic() + max(0.25, float(shutdown_timeout))
        current = threading.current_thread()
        with self._threads_lock:
            threads = list(self._threads)
        for thread in threads:
            if thread is current:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
