#!/usr/bin/env python3
"""Bounded CPU Mandelbrot tile RPC over the MatrixFlow private IPv4 overlay."""
import hashlib
import json
import os
import socket
import socketserver
import struct
import threading
import time
import zlib
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

PORT = 24001
MAX_TILE_PIXELS = 262_144
MAX_IMAGE_DIMENSION = 8192
MAX_ITERATIONS = 254
MAX_HEADER_BYTES = 8192


def _png_chunk(kind, payload):
    return (
        struct.pack(">I", len(payload)) + kind + payload +
        struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)
    )


def write_grayscale_png(path, width, height, pixels):
    """Atomically write the assembled byte-per-pixel image as an 8-bit PNG."""
    if not isinstance(path, str) or not path or len(path) > 1024:
        raise ValueError("image output path must be a non-empty string up to 1024 chars")
    if (type(width) is not int or type(height) is not int or
            not 1 <= width <= MAX_IMAGE_DIMENSION or
            not 1 <= height <= MAX_IMAGE_DIMENSION):
        raise ValueError("invalid PNG dimensions")
    if not isinstance(pixels, (bytes, bytearray)) or len(pixels) != width * height:
        raise ValueError("PNG pixel payload length does not match dimensions")
    rows = b"".join(
        b"\x00" + bytes(pixels[y * width:(y + 1) * width])
        for y in range(height)
    )
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n" +
        _png_chunk(b"IHDR", ihdr) +
        _png_chunk(b"IDAT", zlib.compress(rows, level=6)) +
        _png_chunk(b"IEND", b"")
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(png)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return {
        "image_file": str(target),
        "image_file_bytes": len(png),
        "image_file_format": "PNG grayscale 8-bit",
    }


def _validate_task(task):
    if not isinstance(task, dict):
        raise TypeError("tile task must be an object")
    task_id = task.get("task_id")
    if not isinstance(task_id, str) or not task_id or len(task_id) > 96:
        raise ValueError("invalid tile task ID")
    values = {}
    for key in ("x0", "y0", "width", "height", "image_width", "image_height", "max_iter"):
        value = task.get(key)
        if type(value) is not int:
            raise ValueError(key + " must be an integer")
        values[key] = value
    if not (1 <= values["width"] <= MAX_IMAGE_DIMENSION and
            1 <= values["height"] <= MAX_IMAGE_DIMENSION and
            1 <= values["image_width"] <= MAX_IMAGE_DIMENSION and
            1 <= values["image_height"] <= MAX_IMAGE_DIMENSION):
        raise ValueError("tile and image dimensions must be in 1..4096")
    if values["width"] * values["height"] > MAX_TILE_PIXELS:
        raise ValueError("tile exceeds the pixel quota")
    if (values["x0"] < 0 or values["y0"] < 0 or
            values["x0"] + values["width"] > values["image_width"] or
            values["y0"] + values["height"] > values["image_height"]):
        raise ValueError("tile lies outside the image bounds")
    if not 1 <= values["max_iter"] <= MAX_ITERATIONS:
        raise ValueError("max_iter must be in 1..254")
    backend = task.get("backend", "python")
    if backend not in ("python", "native"):
        raise ValueError("backend must be python or native")
    values["backend"] = backend
    return task_id, values


def _compute_reference_image(width, height, max_iter, backend="python"):
    """Compute a full serial reference using the selected backend in bounded chunks."""
    if backend not in ("python", "native"):
        raise ValueError("reference backend must be python or native")
    if (type(width) is not int or type(height) is not int or
            not 1 <= width <= MAX_IMAGE_DIMENSION or
            not 1 <= height <= MAX_IMAGE_DIMENSION):
        raise ValueError("invalid reference image dimensions")
    rows_per_chunk = max(1, MAX_TILE_PIXELS // width)
    pixels = bytearray()
    compute_seconds = 0.0
    for y0 in range(0, height, rows_per_chunk):
        chunk_height = min(rows_per_chunk, height - y0)
        result = compute_tile({
            "task_id": "mandelbrot-reference-%d" % y0,
            "x0": 0,
            "y0": y0,
            "width": width,
            "height": chunk_height,
            "image_width": width,
            "image_height": height,
            "max_iter": max_iter,
            "backend": backend,
        })
        pixels.extend(result["payload"])
        compute_seconds += result["compute_seconds"]
    payload = bytes(pixels)
    return {
        "payload": payload,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "compute_seconds": compute_seconds,
    }


def compute_tile(task):
    """Return one row-major byte-per-pixel Mandelbrot tile and its digest."""
    task_id, p = _validate_task(task)
    started = time.perf_counter()
    if p["backend"] == "native":
        from native_fractal import compute_native_mandelbrot_tile
        payload = compute_native_mandelbrot_tile(p)
    else:
        output = bytearray()
        width, height = p["width"], p["height"]
        image_width, image_height = p["image_width"], p["image_height"]
        max_iter = p["max_iter"]
        for local_y in range(height):
            y = p["y0"] + local_y
            cy = -1.25 + (y / max(1, image_height - 1)) * 2.5
            for local_x in range(width):
                x = p["x0"] + local_x
                cx = -2.25 + (x / max(1, image_width - 1)) * 3.0
                zx = 0.0
                zy = 0.0
                iteration = 0
                while iteration < max_iter and zx * zx + zy * zy <= 4.0:
                    zx_new = zx * zx - zy * zy + cx
                    zy = 2.0 * zx * zy + cy
                    zx = zx_new
                    iteration += 1
                output.append(255 if iteration == max_iter else iteration)
        payload = bytes(output)
    elapsed = time.perf_counter() - started
    return {
        "task_id": task_id,
        "payload": payload,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "compute_seconds": elapsed,
    }




_TILE_RPC_LOCAL = threading.local()
_TILE_RPC_SESSIONS = set()
_TILE_RPC_SESSIONS_LOCK = threading.Lock()


def _tile_rpc_session(address, port, timeout, stream_opener=None):
    """Return this thread's persistent TCP or authenticated Mux stream session."""
    sessions = getattr(_TILE_RPC_LOCAL, "sessions", None)
    if sessions is None:
        sessions = {}
        _TILE_RPC_LOCAL.sessions = sessions
    key = ("stream" if stream_opener is not None else "tcp", address, int(port))
    sock = sessions.get(key)
    if sock is not None and sock.fileno() >= 0:
        return sock, 0.0, True
    if sock is not None:
        sessions.pop(key, None)
    started = time.perf_counter()
    sock = (
        stream_opener(timeout) if stream_opener is not None else
        socket.create_connection((address, port), timeout=timeout)
    )
    if not isinstance(sock, socket.socket):
        raise TypeError("tile stream opener must return a socket")
    sock.settimeout(timeout)
    # MuxTunnel.open_stream returns a local AF_UNIX socketpair endpoint;
    # TCP_NODELAY is only meaningful for AF_INET/AF_INET6 sockets.
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sessions[key] = sock
    with _TILE_RPC_SESSIONS_LOCK:
        _TILE_RPC_SESSIONS.add(sock)
    return sock, time.perf_counter() - started, False


def _close_tile_rpc_session(address, port, stream_opener=None):
    """Drop this thread's persistent tile session after a broken exchange."""
    key = ("stream" if stream_opener is not None else "tcp", address, int(port))
    sessions = getattr(_TILE_RPC_LOCAL, "sessions", {})
    sock = sessions.pop(key, None)
    if sock is not None:
        with _TILE_RPC_SESSIONS_LOCK:
            _TILE_RPC_SESSIONS.discard(sock)
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass


def close_tile_rpc_sessions():
    """Close all persistent tile sockets after a benchmark or test finishes."""
    with _TILE_RPC_SESSIONS_LOCK:
        sockets = list(_TILE_RPC_SESSIONS)
        _TILE_RPC_SESSIONS.clear()
    for sock in sockets:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass
    sessions = getattr(_TILE_RPC_LOCAL, "sessions", None)
    if sessions is not None:
        sessions.clear()


def _recv_line(sock, limit=MAX_HEADER_BYTES):
    data = bytearray()
    while len(data) < limit:
        chunk = sock.recv(1)
        if not chunk:
            raise ConnectionError("peer closed before tile header")
        if chunk == b"\n":
            return bytes(data)
        data.extend(chunk)
    raise ValueError("tile header exceeds size limit")


def _recv_exact(sock, length, max_length=MAX_TILE_PIXELS):
    if (type(length) is not int or length < 0 or
            type(max_length) is not int or length > max_length):
        raise ValueError("invalid tile payload length")
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(min(65536, length - len(data)))
        if not chunk:
            raise ConnectionError("peer closed during tile payload")
        data.extend(chunk)
    return bytes(data)


class _TileHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(120)
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # One authenticated overlay TCP stream can carry many sequential
        # idempotent tile requests. This avoids a fresh TCP connect for every
        # tile while keeping each worker thread's stream independent.
        while True:
            try:
                request_line = _recv_line(self.request)
            except (ConnectionError, OSError, TimeoutError):
                break
            try:
                request = json.loads(request_line.decode("utf-8"))
                if request.get("op") != "mandelbrot_tile":
                    raise PermissionError("unsupported tile operation")
                result = compute_tile(request)
                payload = result.pop("payload")
                compression_started = time.perf_counter()
                wire_payload = zlib.compress(payload, level=1)
                compression_seconds = time.perf_counter() - compression_started
                response = {
                    "status": "ok",
                    "worker_id": self.server.worker_id,
                    "task_id": result["task_id"],
                    "payload_length": len(payload),
                    "wire_payload_length": len(wire_payload),
                    "encoding": "zlib",
                    "sha256": result["sha256"],
                    "compute_seconds": round(result["compute_seconds"], 6),
                    "compression_seconds": round(compression_seconds, 6),
                }
                header = json.dumps(
                    response, sort_keys=True, separators=(",", ":")
                ).encode() + b"\n"
                self.request.sendall(header + wire_payload)
                print("MANDELBROT_TILE_SERVED " + json.dumps({
                    "worker": self.server.worker_id,
                    "task_id": result["task_id"],
                    "pixels": len(payload),
                    "wire_bytes": len(wire_payload),
                    "compression_ratio": round(len(payload) / max(1, len(wire_payload)), 4),
                    "sha256": result["sha256"],
                    "compute_seconds": response["compute_seconds"],
                    "compression_seconds": response["compression_seconds"],
                }, sort_keys=True), flush=True)
            except Exception as exc:
                try:
                    response = {
                        "status": "error",
                        "error": type(exc).__name__,
                        "detail": str(exc)[:240],
                    }
                    self.request.sendall(
                        json.dumps(response, sort_keys=True).encode() + b"\n"
                    )
                except OSError:
                    pass
                break

class MandelbrotTileServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker_id):
        self.worker_id = worker_id
        super().__init__(address, _TileHandler)


def _request_tile_once(worker_id, address, task, port=PORT, timeout=120,
                       stream_opener=None):
    """Request one tile over a reusable TCP or Mux worker stream."""
    started = time.perf_counter()
    sock, connect_seconds, connection_reused = _tile_rpc_session(
        address, port, timeout, stream_opener=stream_opener
    )
    try:
        request = {"op": "mandelbrot_tile", **task}
        send_started = time.perf_counter()
        sock.sendall(
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        )
        sent_at = time.perf_counter()
        response = json.loads(_recv_line(sock).decode("utf-8"))
        header_at = time.perf_counter()
        if response.get("status") != "ok":
            raise RuntimeError("tile worker rejected task: " + str(response))
        if response.get("worker_id") != worker_id:
            raise PermissionError("tile response came from the wrong worker")
        if response.get("task_id") != task["task_id"]:
            raise PermissionError("tile response task ID mismatch")
        expected_length = task["width"] * task["height"]
        if response.get("payload_length") != expected_length:
            raise ValueError("tile worker returned an unexpected payload length")
        wire_length = response.get("wire_payload_length")
        if type(wire_length) is not int or not 1 <= wire_length <= MAX_TILE_PIXELS + 4096:
            raise ValueError("tile worker returned an invalid wire payload length")
        wire_payload = _recv_exact(sock, wire_length)
        payload_at = time.perf_counter()
        if response.get("encoding") != "zlib":
            raise ValueError("tile worker returned an unsupported payload encoding")
        decompression_started = time.perf_counter()
        decompressor = zlib.decompressobj()
        payload = decompressor.decompress(wire_payload, expected_length + 1)
        decompression_seconds = time.perf_counter() - decompression_started
        if (len(payload) != expected_length or not decompressor.eof or
                decompressor.unconsumed_tail or decompressor.unused_data):
            raise ValueError("compressed tile payload has an invalid length or framing")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != response.get("sha256"):
            raise ValueError("tile payload SHA-256 verification failed")
    except Exception:
        _close_tile_rpc_session(address, port, stream_opener=stream_opener)
        raise
    finished_at = time.perf_counter()
    return {
        "worker": worker_id,
        "task_id": task["task_id"],
        "y0": task["y0"],
        "height": task["height"],
        "pixels": len(payload),
        "wire_bytes": wire_length,
        "compression_ratio": round(len(payload) / max(1, wire_length), 4),
        "sha256": digest,
        "compute_seconds": response["compute_seconds"],
        "compression_seconds": response.get("compression_seconds", 0.0),
        "decompression_seconds": round(decompression_seconds, 6),
        "connect_seconds": round(connect_seconds, 6),
        "connection_reused": connection_reused,
        "transport": "mux_stream" if stream_opener is not None else "tcp_tun",
        "request_send_seconds": round(sent_at - send_started, 6),
        "response_header_seconds": round(header_at - sent_at, 6),
        "payload_receive_seconds": round(payload_at - header_at, 6),
        "round_trip_seconds": round(finished_at - started, 6),
        "payload": payload,
    }


def request_tile(worker_id, address, task, port=PORT, timeout=120,
                 stream_opener=None):
    """Retry one idempotent tile RPC after transient stream failures."""
    last_error = None
    for attempt in range(1, 4):
        try:
            result = _request_tile_once(
                worker_id, address, task, port=port, timeout=timeout,
                stream_opener=stream_opener
            )
            if attempt > 1:
                result["retry_count"] = attempt - 1
            result["rpc_call"] = True
            result["batch_tiles"] = 1
            return result
        except (ConnectionError, TimeoutError, OSError) as exc:
            last_error = exc
            _close_tile_rpc_session(address, port, stream_opener=stream_opener)
            print("MANDELBROT_TILE_RETRY " + json.dumps({
                "worker": worker_id,
                "task_id": task["task_id"],
                "attempt": attempt,
                "error": type(exc).__name__,
            }, sort_keys=True), flush=True)
            if attempt < 3:
                time.sleep(0.4 * attempt)
    raise ConnectionError(
        "tile %s on %s failed after 3 attempts: %s" %
        (task["task_id"], worker_id, last_error)
    ) from last_error


def _request_tile_batch_once(worker_id, address, tasks, port=PORT, timeout=120,
                             stream_opener=None):
    """Pipeline several tile requests over one persistent TCP stream.

    The worker's existing line-framed protocol stays unchanged. Sending all
    request lines together removes the client-side request/response pause
    between tiles while preserving an individual SHA-256 check for each tile.
    """
    if not isinstance(tasks, list) or not 2 <= len(tasks) <= 8:
        raise ValueError("tile batch must contain 2..8 tasks")
    for task in tasks:
        _validate_task(task)

    started = time.perf_counter()
    sock, connect_seconds, connection_reused = _tile_rpc_session(
        address, port, timeout, stream_opener=stream_opener
    )
    try:
        request_bytes = b"".join(
            json.dumps(
                {"op": "mandelbrot_tile", **task},
                sort_keys=True, separators=(",", ":")
            ).encode() + b"\n"
            for task in tasks
        )
        send_started = time.perf_counter()
        sock.sendall(request_bytes)
        sent_at = time.perf_counter()
        last_event = sent_at
        response_header_total = 0.0
        payload_receive_total = 0.0
        items = []
        for task in tasks:
            response = json.loads(_recv_line(sock).decode("utf-8"))
            header_at = time.perf_counter()
            response_header_total += header_at - last_event
            if response.get("status") != "ok":
                raise RuntimeError("tile worker rejected batched task: " + str(response))
            if response.get("worker_id") != worker_id:
                raise PermissionError("tile response came from the wrong worker")
            if response.get("task_id") != task["task_id"]:
                raise PermissionError("tile response task ID mismatch")
            expected_length = task["width"] * task["height"]
            if response.get("payload_length") != expected_length:
                raise ValueError("tile worker returned an unexpected payload length")
            wire_length = response.get("wire_payload_length")
            if (type(wire_length) is not int or
                    not 1 <= wire_length <= MAX_TILE_PIXELS + 4096):
                raise ValueError("tile worker returned an invalid wire payload length")
            wire_payload = _recv_exact(sock, wire_length)
            payload_at = time.perf_counter()
            payload_receive_total += payload_at - header_at
            if response.get("encoding") != "zlib":
                raise ValueError("tile worker returned an unsupported payload encoding")
            decompress_started = time.perf_counter()
            decompressor = zlib.decompressobj()
            payload = decompressor.decompress(wire_payload, expected_length + 1)
            decompress_seconds = time.perf_counter() - decompress_started
            if (len(payload) != expected_length or not decompressor.eof or
                    decompressor.unconsumed_tail or decompressor.unused_data):
                raise ValueError("compressed tile payload has invalid length or framing")
            digest = hashlib.sha256(payload).hexdigest()
            if digest != response.get("sha256"):
                raise ValueError("tile payload SHA-256 verification failed")
            items.append({
                "worker": worker_id,
                "task_id": task["task_id"],
                "y0": task["y0"],
                "height": task["height"],
                "pixels": len(payload),
                "wire_bytes": wire_length,
                "compression_ratio": round(len(payload) / max(1, wire_length), 4),
                "sha256": digest,
                "compute_seconds": response["compute_seconds"],
                "compression_seconds": response.get("compression_seconds", 0.0),
                "decompression_seconds": round(decompress_seconds, 6),
                "connect_seconds": 0.0,
                "connection_reused": None,
                "transport": "mux_stream" if stream_opener is not None else "tcp_tun",
                "request_send_seconds": 0.0,
                "response_header_seconds": 0.0,
                "payload_receive_seconds": 0.0,
                "round_trip_seconds": 0.0,
                "rpc_call": False,
                "batch_tiles": 0,
                "payload": payload,
            })
            last_event = payload_at
        finished = time.perf_counter()
        items[0].update({
            "connect_seconds": round(connect_seconds, 6),
            "connection_reused": connection_reused,
            "transport": "mux_stream" if stream_opener is not None else "tcp_tun",
            "request_send_seconds": round(sent_at - send_started, 6),
            "response_header_seconds": round(response_header_total, 6),
            "payload_receive_seconds": round(payload_receive_total, 6),
            "round_trip_seconds": round(finished - started, 6),
            "rpc_call": True,
            "batch_tiles": len(tasks),
        })
        return items
    except Exception:
        _close_tile_rpc_session(address, port, stream_opener=stream_opener)
        raise


def request_tile_batch(worker_id, address, tasks, port=PORT, timeout=120,
                       stream_opener=None):
    """Retry a pipelined, idempotent batch after transient socket failures."""
    if not isinstance(tasks, list) or not 2 <= len(tasks) <= 8:
        raise ValueError("tile batch must contain 2..8 tasks")
    last_error = None
    task_ids = [task.get("task_id", "?") for task in tasks]
    for attempt in range(1, 4):
        try:
            result = _request_tile_batch_once(
                worker_id, address, tasks, port=port, timeout=timeout,
                stream_opener=stream_opener
            )
            if attempt > 1:
                result[0]["retry_count"] = attempt - 1
            return result
        except (ConnectionError, TimeoutError, OSError) as exc:
            last_error = exc
            _close_tile_rpc_session(address, port, stream_opener=stream_opener)
            print("MANDELBROT_TILE_BATCH_RETRY " + json.dumps({
                "worker": worker_id,
                "task_ids": task_ids,
                "attempt": attempt,
                "error": type(exc).__name__,
            }, sort_keys=True), flush=True)
            if attempt < 3:
                time.sleep(0.4 * attempt)
    raise ConnectionError(
        "tile batch on %s failed after 3 attempts: %s" %
        (worker_id, last_error)
    ) from last_error


def run_distributed_mandelbrot(node_ips, image_width=320, image_height=240,
                               max_iter=96, port=PORT, ports=None, timeout=120,
                               image_path=None, scheduler=None,
                               compute_backend="python", local_slots=1, remote_slots=2,
                               batch_size=None, remote_stream_openers=None,
                               remote_transport=None):
    """Render verified Mandelbrot tiles using Python or native C execution."""
    scheduler = scheduler or os.getenv(
        "MATRIXFLOW_MANDELBROT_SCHEDULER", "dynamic"
    ).strip().lower()
    batch_size = (
        int(os.getenv("MATRIXFLOW_MANDELBROT_BATCH_SIZE", "4"))
        if batch_size is None else batch_size
    )
    remote_stream_openers = dict(remote_stream_openers or {})
    unknown_stream_nodes = set(remote_stream_openers) - set(node_ips)
    if unknown_stream_nodes:
        raise ValueError("remote stream openers reference unknown workers")
    if any(not callable(opener) for opener in remote_stream_openers.values()):
        raise TypeError("every remote stream opener must be callable")
    remote_transport = remote_transport or (
        "mux_stream" if remote_stream_openers else "tcp_tun"
    )
    if remote_transport not in ("mux_stream", "tcp_tun", "test_stream"):
        raise ValueError("remote_transport must be mux_stream, tcp_tun or test_stream")
    if remote_transport == "mux_stream" and set(remote_stream_openers) != set(nodes) - {"worker-01"}:
        raise ValueError("Mux transport requires one authenticated opener for each remote worker")
    if remote_transport == "tcp_tun" and remote_stream_openers:
        raise ValueError("tcp_tun transport does not accept custom stream openers")
    nodes = list(node_ips)
    if len(nodes) != 4 or len(set(nodes)) != 4 or "worker-01" not in nodes:
        raise ValueError("the qualification requires four unique nodes including worker-01")
    if image_height % len(nodes):
        raise ValueError("image height must be divisible by worker count")
    if scheduler not in ("static", "dynamic"):
        raise ValueError("scheduler must be 'static' or 'dynamic'")
    if compute_backend not in ("python", "native"):
        raise ValueError("compute_backend must be 'python' or 'native'")
    if type(local_slots) is not int or not 1 <= local_slots <= 8:
        raise ValueError("local_slots must be in 1..8")
    if type(remote_slots) is not int or not 1 <= remote_slots <= 8:
        raise ValueError("remote_slots must be in 1..8")
    if type(batch_size) is not int or not 1 <= batch_size <= 8:
        raise ValueError("batch_size must be in 1..8")
    if not (1 <= image_width <= MAX_IMAGE_DIMENSION and
            1 <= image_height <= MAX_IMAGE_DIMENSION):
        raise ValueError("image dimensions exceed supported limits")
    if type(max_iter) is not int or not 1 <= max_iter <= MAX_ITERATIONS:
        raise ValueError("max_iter must be in 1..254")
    port_map = {node: int((ports or {}).get(node, port)) for node in nodes}
    if any(not 1 <= value <= 65535 for value in port_map.values()):
        raise ValueError("tile worker ports must be in 1..65535")
    if compute_backend == "native":
        from native_fractal import prepare_native_kernel
        prepare_native_kernel()

    rows_per_tile = max(1, min(MAX_IMAGE_DIMENSION, MAX_TILE_PIXELS // image_width))
    worker_rows = image_height // len(nodes)
    tasks = {}
    if scheduler == "static":
        # Interleave equal-height row tiles across workers. Mandelbrot iteration
        # cost varies by vertical region; round-robin placement gives every
        # runner a representative mixture instead of one contiguous band.
        static_tile_rows = max(1, min(rows_per_tile, worker_rows))
        for tile_index, y0 in enumerate(range(0, image_height, static_tile_rows)):
            node = nodes[tile_index % len(nodes)]
            tile_height = min(static_tile_rows, image_height - y0)
            task_id = "mandelbrot-static-%s-y%d" % (node, y0)
            tasks[task_id] = {
                "node": node,
                "task": {
                    "task_id": task_id, "x0": 0, "y0": y0,
                    "width": image_width, "height": tile_height,
                    "image_width": image_width, "image_height": image_height,
                    "max_iter": max_iter, "backend": compute_backend,
                },
            }
    else:
        for y0 in range(0, image_height, rows_per_tile):
            tile_height = min(rows_per_tile, image_height - y0)
            task_id = "mandelbrot-dynamic-y%d" % y0
            tasks[task_id] = {
                "node": None,
                "task": {
                    "task_id": task_id, "x0": 0, "y0": y0,
                    "width": image_width, "height": tile_height,
                    "image_width": image_width, "image_height": image_height,
                    "max_iter": max_iter, "backend": compute_backend,
                },
            }

    distributed_started = time.perf_counter()
    results = {}
    worker_slots = {
        node: (local_slots if node == "worker-01" else remote_slots)
        for node in nodes
    }
    executors = {
        node: ThreadPoolExecutor(max_workers=worker_slots[node])
        for node in nodes
    }
    futures = {}

    def submit_task(node, task_or_batch):
        batch = task_or_batch if isinstance(task_or_batch, list) else [task_or_batch]
        executor = executors[node]
        if node == "worker-01":
            if len(batch) != 1:
                raise ValueError("local compute submissions must contain one tile")
            future = executor.submit(compute_tile, batch[0])
        else:
            stream_opener = remote_stream_openers.get(node)
            if len(batch) == 1:
                future = executor.submit(
                    request_tile, node, node_ips[node], batch[0],
                    port_map[node], timeout, stream_opener
                )
            else:
                future = executor.submit(
                    request_tile_batch, node, node_ips[node], batch,
                    port_map[node], timeout, stream_opener
                )
        futures[future] = (node, batch)

    def record_result(future, node, batch):
        try:
            values = future.result()
        except Exception as exc:
            raise RuntimeError(
                "tile batch %s on %s failed: %s: %s" %
                ([task["task_id"] for task in batch], node, type(exc).__name__, exc)
            ) from exc
        if isinstance(values, dict):
            values = [values]
        if len(values) != len(batch):
            raise ValueError("tile RPC returned a different number of results than requested")
        for task, value in zip(batch, values):
            results[task["task_id"]] = {
                **{k: v for k, v in value.items() if k != "payload"},
                "node": node, "payload": value["payload"],
                "y0": task["y0"], "height": task["height"],
            }

    try:
        if scheduler == "static":
            tasks_by_node = {node: [] for node in nodes}
            for entry in tasks.values():
                tasks_by_node[entry["node"]].append(entry["task"])
            for node in nodes:
                node_tasks = tasks_by_node[node]
                if node == "worker-01":
                    for task in node_tasks:
                        submit_task(node, task)
                else:
                    for offset in range(0, len(node_tasks), batch_size):
                        submit_task(node, node_tasks[offset:offset + batch_size])
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    node, batch = futures.pop(future)
                    record_result(future, node, batch)
        else:
            pending_tasks = iter(tasks.values())
            available_slots = [
                node for node in nodes for _ in range(worker_slots[node])
            ]

            def replenish_slot(node):
                entry = next(pending_tasks, None)
                if entry is not None:
                    submit_task(node, entry["task"])

            for node in available_slots:
                replenish_slot(node)
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    node, batch = futures.pop(future)
                    record_result(future, node, batch)
                    replenish_slot(node)
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
        close_tile_rpc_sessions()
    distributed_seconds = time.perf_counter() - distributed_started

    image = bytearray(image_width * image_height)
    worker_payloads = {node: [] for node in nodes}
    for entry in sorted(results.values(), key=lambda item: item["y0"]):
        payload = entry["payload"]
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise AssertionError("tile digest mismatch for " + entry["task_id"])
        offset = entry["y0"] * image_width
        if offset + len(payload) > len(image):
            raise ValueError("tile result exceeds output image bounds")
        image[offset:offset + len(payload)] = payload
        worker_payloads[entry["node"]].append(entry)

    reference = _compute_reference_image(image_width, image_height, max_iter)
    native_reference = (
        _compute_reference_image(image_width, image_height, max_iter, backend="native")
        if compute_backend == "native" else None
    )
    image_digest = hashlib.sha256(image).hexdigest()
    if bytes(image) != reference["payload"] or image_digest != reference["sha256"]:
        raise AssertionError("distributed Mandelbrot image differs from serial Python reference")
    if native_reference is not None:
        if (bytes(image) != native_reference["payload"] or
                image_digest != native_reference["sha256"]):
            raise AssertionError("native distributed output differs from serial native reference")

    image_file = write_grayscale_png(
        image_path, image_width, image_height, image
    ) if image_path else None
    worker_reports = {}
    metric_keys = (
        "connect_seconds", "request_send_seconds", "response_header_seconds",
        "payload_receive_seconds", "compression_seconds",
        "decompression_seconds", "round_trip_seconds",
    )
    for node, entries in worker_payloads.items():
        ordered = sorted(entries, key=lambda item: item["y0"])
        combined = b"".join(item["payload"] for item in ordered)
        summary = {
            "worker": node, "tile_count": len(ordered),
            "y0": ordered[0]["y0"], "height": sum(item["height"] for item in ordered),
            "row_segments": [
                {"y0": item["y0"], "height": item["height"]} for item in ordered
            ],
            "pixels": len(combined), "sha256": hashlib.sha256(combined).hexdigest(),
            "compute_seconds": round(sum(item.get("compute_seconds", 0.0)
                                          for item in ordered), 6),
            "wire_bytes": sum(item.get("wire_bytes", 0) for item in ordered),
            "new_connections": sum(
                1 for item in ordered if item.get("connection_reused") is False
            ),
            "reused_connections": sum(
                1 for item in ordered if item.get("connection_reused") is True
            ),
            "new_sessions": sum(
                1 for item in ordered if item.get("connection_reused") is False
            ),
            "reused_sessions": sum(
                1 for item in ordered if item.get("connection_reused") is True
            ),
            "transport": next((
                item.get("transport") for item in ordered if item.get("rpc_call")
            ), "local"),
            "rpc_calls": sum(1 for item in ordered if item.get("rpc_call")),
            "rpc_tiles": sum(item.get("batch_tiles", 0) for item in ordered),
        }
        for key in metric_keys:
            summary[key] = round(sum(item.get(key, 0.0) for item in ordered), 6)
        worker_reports[node] = summary

    worker_compute = [item["compute_seconds"] for item in worker_reports.values()]
    report = {
        "workers": nodes, "scheduler": scheduler,
        "compute_backend": compute_backend,
        "batch_size": batch_size,
        "remote_transport": remote_transport,
        "worker_slot_limits": worker_slots,
        "image_width": image_width, "image_height": image_height,
        "max_iter": max_iter, "total_pixels": len(image), "tile_count": len(results),
        "max_to_min_worker_compute_ratio": round(
            max(worker_compute) / max(min(worker_compute), 1e-9), 3
        ),
        "max_tile_pixels": max(entry["task"]["width"] * entry["task"]["height"]
                               for entry in tasks.values()),
        "distributed_wall_seconds": round(distributed_seconds, 6),
        "pixels_per_second": round(len(image) / max(distributed_seconds, 1e-9), 2),
        "serial_reference_backend": "python",
        "serial_reference_seconds": round(reference["compute_seconds"], 6),
        "end_to_end_speedup_vs_serial": round(
            reference["compute_seconds"] / max(distributed_seconds, 1e-9), 3
        ),
        "native_serial_reference_seconds": (
            round(native_reference["compute_seconds"], 6)
            if native_reference is not None else None
        ),
        "end_to_end_speedup_vs_native_serial": (
            round(native_reference["compute_seconds"] / max(distributed_seconds, 1e-9), 3)
            if native_reference is not None else None
        ),
        "native_serial_reference_sha256": (
            native_reference["sha256"] if native_reference is not None else None
        ),
        "aggregate_worker_compute_seconds": round(
            sum(item["compute_seconds"] for item in worker_reports.values()), 6
        ),
        "image_sha256": image_digest, "reference_sha256": reference["sha256"],
        "image_file": image_file, "tiles": worker_reports,
    }
    return report



