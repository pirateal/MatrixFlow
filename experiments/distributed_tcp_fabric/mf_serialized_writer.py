"""Thread-safe serialization for concurrent MatrixFlow TCP frame writers.

TCP is a byte stream: concurrent sendall/native writes must not overlap.
Share one SerializedFrameWriter per socket whenever multiple threads can send.
"""
from __future__ import annotations

import threading

from mf_tcp_protocol import Frame, send_frame, send_frame_buffer


class SerializedFrameWriter:
    """Serialize complete frame writes through one socket-level lock."""

    def __init__(self, sock):
        self._sock = sock
        self._lock = threading.Lock()
        self.frames_sent = 0
        self.bytes_payload_sent = 0

    def send(self, frame: Frame) -> None:
        with self._lock:
            send_frame(self._sock, frame)
            self.frames_sent += 1
            self.bytes_payload_sent += len(frame.payload)

    def send_buffer(
        self, frame_type: int, peer_id: int, sequence: int,
        payload, flags: int = 0,
    ) -> None:
        with self._lock:
            send_frame_buffer(
                self._sock, frame_type, peer_id, sequence, payload, flags
            )
            self.frames_sent += 1
            self.bytes_payload_sent += len(payload)
