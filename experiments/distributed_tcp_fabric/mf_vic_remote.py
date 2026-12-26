"""Remote execution edge for the MatrixFlow Virtual Integrated Circuit.

A persistent MF-framed TCP connection carries a small operation descriptor and
packed data to a remote circuit tile. The remote tile executes locally and
returns a verified result. This is a first remote edge, not a general MPI layer.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
from typing import Any

from mf_tcp_protocol import Frame, HELLO, recv_frame, send_frame

VIC_TASK = 10
VIC_RESULT = 11
VIC_ERROR = 12
VIC_STOP = 13
VIC_PEER_ID = 2
MAX_META = 64 * 1024


def _pack_message(meta: dict[str, Any], payload: bytes) -> bytes:
    encoded = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    if len(encoded) > MAX_META:
        raise ValueError("VIC metadata exceeds limit")
    return struct.pack("!I", len(encoded)) + encoded + payload


def _unpack_message(data: bytes | memoryview) -> tuple[dict[str, Any], bytes]:
    view = memoryview(data).cast("B")
    if len(view) < 4:
        raise ValueError("truncated VIC message")
    meta_len = struct.unpack_from("!I", view)[0]
    if meta_len > MAX_META or 4 + meta_len > len(view):
        raise ValueError("invalid VIC metadata length")
    meta = json.loads(bytes(view[4:4 + meta_len]))
    if not isinstance(meta, dict):
        raise ValueError("VIC metadata must be an object")
    return meta, bytes(view[4 + meta_len:])


def _execute(meta: dict[str, Any], payload: bytes) -> bytes:
    from mf_vic import CircuitNode, VirtualCircuit

    operation = meta.get("operation")
    if operation != "fp4_transform":
        raise ValueError(f"unsupported remote VIC operation: {operation!r}")
    node_count = int(meta["node_count"])
    worker_id = int(meta.get("worker_id", VIC_PEER_ID))
    sequence = int(meta["sequence"])
    circuit = VirtualCircuit([
        CircuitNode("input", "input"),
        CircuitNode("tile", "fp4_transform", ("input",), {
            "node_count": node_count,
            "worker_id": worker_id,
            "sequence": sequence,
        }),
        CircuitNode("output", "identity", ("tile",)),
    ])
    return circuit.execute({"input": payload})["output"]


def serve_connection(conn: socket.socket, peer_id: int = VIC_PEER_ID) -> None:
    """Serve multiple VIC tasks over one persistent full-duplex TCP connection."""
    conn.settimeout(120)
    hello = recv_frame(conn)
    if hello.frame_type != HELLO or hello.payload != b"MF_VIC_TILE_READY":
        raise RuntimeError("VIC tile handshake mismatch")
    send_frame(conn, Frame(HELLO, peer_id, 0, b"MF_VIC_TILE_CONFIGURED"))
    while True:
        frame = recv_frame(conn)
        if frame.frame_type == VIC_STOP:
            send_frame(conn, Frame(VIC_STOP, peer_id, frame.sequence, b"MF_VIC_TILE_STOPPED"))
            return
        if frame.frame_type != VIC_TASK or frame.peer_id != 1:
            raise RuntimeError("VIC tile expected a task from coordinator")
        try:
            meta, payload = _unpack_message(frame.payload)
            if int(meta.get("sequence", -1)) != frame.sequence:
                raise ValueError("VIC task sequence mismatch")
            result = _execute(meta, payload)
            response = _pack_message({
                "sequence": frame.sequence,
                "node_count": int(meta["node_count"]),
                "status": "ok",
            }, result)
            send_frame(conn, Frame(VIC_RESULT, peer_id, frame.sequence, response))
        except Exception as exc:
            response = _pack_message({
                "sequence": frame.sequence,
                "status": "error",
                "error": str(exc)[:2048],
            }, b"")
            send_frame(conn, Frame(VIC_ERROR, peer_id, frame.sequence, response))


def remote_fp4_transform(
    conn: socket.socket,
    packed_input: bytes | bytearray | memoryview,
    node_count: int,
    sequence: int,
    worker_id: int = VIC_PEER_ID,
    configured: bool = False,
) -> bytes:
    """Execute one FP4 circuit node remotely on an already connected tile."""
    conn.settimeout(120)
    if not configured:
        send_frame(conn, Frame(HELLO, 1, 0, b"MF_VIC_TILE_READY"))
        hello = recv_frame(conn)
        if hello.frame_type != HELLO or hello.payload != b"MF_VIC_TILE_CONFIGURED":
            raise RuntimeError("remote VIC tile did not configure")
    meta = {
        "operation": "fp4_transform",
        "node_count": int(node_count),
        "sequence": int(sequence),
        "worker_id": int(worker_id),
    }
    send_frame(conn, Frame(VIC_TASK, 1, sequence, _pack_message(meta, bytes(packed_input))))
    result = recv_frame(conn)
    if result.sequence != sequence:
        raise RuntimeError("remote VIC result sequence mismatch")
    if result.frame_type == VIC_ERROR:
        error_meta, _ = _unpack_message(result.payload)
        raise RuntimeError("remote VIC execution failed: " + str(error_meta.get("error", "unknown")))
    if result.frame_type != VIC_RESULT:
        raise RuntimeError("remote VIC expected a result")
    result_meta, output = _unpack_message(result.payload)
    if result_meta.get("status") != "ok" or int(result_meta.get("node_count", -1)) != node_count:
        raise RuntimeError("remote VIC result metadata mismatch")
    if len(output) != (node_count + 1) // 2:
        raise RuntimeError("remote VIC result length mismatch")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(8)
    print("MF_VIC_TILE_READY", args.host, args.port, flush=True)
    try:
        while True:
            conn, address = server.accept()
            print("MF_VIC_TILE_CONNECTED", address, flush=True)
            with conn:
                serve_connection(conn)
    except KeyboardInterrupt:
        return 0
    finally:
        server.close()


if __name__ == "__main__":
    raise SystemExit(main())
