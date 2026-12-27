"""MatrixFlow remote CUDA tile: batched FP32 GEMM over the MF framed TCP protocol.

This is an explicit accelerator RPC endpoint, not a transparent PCIe device.
Keep it on a trusted VPN/private network; the MF frame checksum is integrity
checking, not authentication or encryption.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import time
from typing import Callable

from mf_tcp_protocol import Frame, HELLO, recv_frame, send_frame, MAX_PAYLOAD

CUDA_TASK = 40
CUDA_RESULT = 41
CUDA_ERROR = 42
CUDA_STOP = 43
MAX_DIM = 4096
MAX_META = 16 * 1024


def _pack(meta: dict, payload: bytes) -> bytes:
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_META:
        raise ValueError("metadata exceeds limit")
    result = struct.pack("!I", len(raw)) + raw + payload
    if len(result) > MAX_PAYLOAD:
        raise ValueError("request exceeds MF frame payload limit")
    return result


def _unpack(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 4:
        raise ValueError("truncated request envelope")
    size = struct.unpack_from("!I", data)[0]
    if size > MAX_META or 4 + size > len(data):
        raise ValueError("invalid metadata length")
    meta = json.loads(data[4:4 + size])
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    return meta, data[4 + size:]


def _validate_gemm(meta: dict, payload: bytes) -> tuple[int, int, int, bytes, bytes]:
    if meta.get("operation") != "matmul_f32":
        raise ValueError("unsupported CUDA operation")
    m, k, n = (int(meta[name]) for name in ("m", "k", "n"))
    if min(m, k, n) < 1 or max(m, k, n) > MAX_DIM:
        raise ValueError("GEMM dimensions outside supported range")
    a_size, b_size = m * k * 4, k * n * 4
    if a_size + b_size != len(payload):
        raise ValueError("FP32 payload size does not match matrix dimensions")
    return m, k, n, payload[:a_size], payload[a_size:]


def _cuda_matmul(meta: dict, payload: bytes) -> tuple[bytes, dict]:
    """Execute a real CUDA GEMM. There is deliberately no silent CPU fallback."""
    m, k, n, a_raw, b_raw = _validate_gemm(meta, payload)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed on the CUDA worker") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to report a CPU run as GPU work")

    device = torch.device("cuda:0")
    started = time.perf_counter()
    a = torch.frombuffer(bytearray(a_raw), dtype=torch.float32).reshape(m, k).to(device)
    b = torch.frombuffer(bytearray(b_raw), dtype=torch.float32).reshape(k, n).to(device)
    c = torch.matmul(a, b)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    output = c.contiguous().cpu().numpy().astype("<f4", copy=False).tobytes()
    return output, {
        "status": "ok",
        "operation": "matmul_f32",
        "shape": [m, n],
        "device": torch.cuda.get_device_name(device),
        "elapsed_ms": elapsed_ms,
    }


def serve_connection(
    conn: socket.socket,
    token: str,
    matmul_fn: Callable[[dict, bytes], tuple[bytes, dict]] = _cuda_matmul,
) -> None:
    conn.settimeout(120)
    hello = recv_frame(conn)
    expected = ("MF_CUDA_TILE_V1:" + token).encode()
    if hello.frame_type != HELLO or hello.payload != expected:
        raise RuntimeError("CUDA tile authentication failed")
    send_frame(conn, Frame(HELLO, 2, 0, b"MF_CUDA_TILE_READY"))
    while True:
        frame = recv_frame(conn)
        if frame.frame_type == CUDA_STOP:
            send_frame(conn, Frame(CUDA_STOP, 2, frame.sequence, b"STOPPED"))
            return
        if frame.frame_type != CUDA_TASK or frame.peer_id != 1:
            raise RuntimeError("expected CUDA task from coordinator")
        try:
            meta, payload = _unpack(frame.payload)
            if int(meta.get("sequence", -1)) != frame.sequence:
                raise ValueError("sequence mismatch")
            output, result_meta = matmul_fn(meta, payload)
            response = _pack({**result_meta, "sequence": frame.sequence}, output)
            send_frame(conn, Frame(CUDA_RESULT, 2, frame.sequence, response))
        except Exception as exc:
            send_frame(conn, Frame(
                CUDA_ERROR, 2, frame.sequence,
                _pack({"status": "error", "sequence": frame.sequence,
                       "error": str(exc)[:1024]}, b""),
            ))


def remote_matmul(
    host: str,
    port: int,
    token: str,
    a: bytes,
    b: bytes,
    m: int,
    k: int,
    n: int,
    sequence: int = 1,
) -> tuple[bytes, dict]:
    """Submit row-major little-endian FP32 matrices and return C plus metadata."""
    if len(a) != m * k * 4 or len(b) != k * n * 4:
        raise ValueError("A/B byte lengths do not match the supplied shapes")
    conn = socket.create_connection((host, port), timeout=15)
    try:
        conn.settimeout(120)
        send_frame(conn, Frame(HELLO, 1, 0, ("MF_CUDA_TILE_V1:" + token).encode()))
        hello = recv_frame(conn)
        if hello.frame_type != HELLO or hello.payload != b"MF_CUDA_TILE_READY":
            raise RuntimeError("remote CUDA tile did not authenticate")
        meta = {"operation": "matmul_f32", "m": m, "k": k, "n": n,
                "sequence": sequence, "dtype": "float32", "layout": "row-major"}
        send_frame(conn, Frame(CUDA_TASK, 1, sequence, _pack(meta, a + b)))
        result = recv_frame(conn)
        if result.sequence != sequence:
            raise RuntimeError("CUDA result sequence mismatch")
        result_meta, output = _unpack(result.payload)
        if result.frame_type == CUDA_ERROR:
            raise RuntimeError(result_meta.get("error", "remote CUDA execution failed"))
        if result.frame_type != CUDA_RESULT or result_meta.get("status") != "ok":
            raise RuntimeError("invalid CUDA result frame")
        if len(output) != m * n * 4 or result_meta.get("shape") != [m, n]:
            raise RuntimeError("CUDA result shape/length mismatch")
        return output, result_meta
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--token", default=os.environ.get("MF_CUDA_TOKEN"))
    args = parser.parse_args()
    if not args.token:
        parser.error("set MF_CUDA_TOKEN or pass --token")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(8)
    print("MF_CUDA_TILE_LISTENING", args.host, args.port, flush=True)
    try:
        while True:
            conn, address = server.accept()
            print("MF_CUDA_TILE_CONNECTED", address, flush=True)
            with conn:
                try:
                    serve_connection(conn, args.token)
                except Exception as exc:
                    print("MF_CUDA_TILE_SESSION_ERROR", str(exc), flush=True)
    except KeyboardInterrupt:
        return 0
    finally:
        server.close()


if __name__ == "__main__":
    raise SystemExit(main())
