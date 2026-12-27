"""Coordinator for a small multi-tile MatrixFlow VIC fabric.

Each tile owns one persistent TCP connection. Independent circuit branches are
submitted concurrently; the coordinator verifies each result and combines them.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import socket
from typing import Sequence

from mf_tcp_protocol import Frame, HELLO, recv_frame, send_frame
from mf_vic_remote import VIC_STOP, remote_fp4_transform


class RemoteTile:
    def __init__(self, conn: socket.socket, worker_id: int):
        self.conn = conn
        self.worker_id = int(worker_id)
        self.closed = False
        conn.settimeout(120)
        send_frame(conn, Frame(HELLO, 1, 0, b"MF_VIC_TILE_READY"))
        response = recv_frame(conn)
        if response.frame_type != HELLO or response.payload != b"MF_VIC_TILE_CONFIGURED":
            raise RuntimeError("tile handshake failed")

    @classmethod
    def connect(cls, host: str, port: int, worker_id: int) -> "RemoteTile":
        conn = socket.create_connection((host, port), timeout=15)
        try:
            return cls(conn, worker_id)
        except BaseException:
            conn.close()
            raise

    def transform(self, packed_input: bytes, node_count: int, sequence: int) -> bytes:
        if self.closed:
            raise RuntimeError("tile is closed")
        return remote_fp4_transform(
            self.conn, packed_input, node_count, sequence,
            worker_id=self.worker_id, configured=True,
        )

    def close(self) -> None:
        if self.closed:
            return
        try:
            send_frame(self.conn, Frame(VIC_STOP, 1, 0, b""))
            response = recv_frame(self.conn)
            if response.frame_type != VIC_STOP:
                raise RuntimeError("tile did not acknowledge stop")
        finally:
            self.conn.close()
            self.closed = True


def execute_parallel_xor(
    tiles: Sequence[RemoteTile],
    packed_input: bytes,
    node_count: int,
    sequence: int,
) -> tuple[bytes, dict]:
    """Run one independent FP4 branch per tile, then XOR packed results."""
    if len(tiles) < 2:
        raise ValueError("parallel XOR circuit requires at least two tiles")
    with ThreadPoolExecutor(max_workers=len(tiles)) as pool:
        futures = [
            pool.submit(tile.transform, packed_input, node_count, sequence + index)
            for index, tile in enumerate(tiles)
        ]
        outputs = [future.result() for future in futures]
    expected_bytes = (node_count + 1) // 2
    if any(len(output) != expected_bytes for output in outputs):
        raise RuntimeError("tile output size mismatch")
    combined = bytearray(outputs[0])
    for output in outputs[1:]:
        for index, value in enumerate(output):
            combined[index] ^= value
    return bytes(combined), {
        "tile_count": len(tiles),
        "node_count": node_count,
        "sequence": sequence,
        "branch_sequences": [sequence + index for index in range(len(tiles))],
        "output_bytes": len(combined),
        "combine": "bytewise_xor",
    }
