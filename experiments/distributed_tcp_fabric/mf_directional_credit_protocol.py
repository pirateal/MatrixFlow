"""Wire-level absolute credit grants for independent MatrixFlow streams.

A CREDIT frame travels from a receiver to the sender of the named stream.
The grant is an absolute in-flight limit, not an additive increment, so
replayed control frames cannot accidentally create unbounded credit.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from mf_tcp_protocol import Frame

CREDIT = 10
TASK_STREAM = 1       # coordinator -> worker
RESULT_STREAM = 2     # worker -> coordinator
_PAYLOAD = struct.Struct("!B3xI")
MAX_CREDIT = 1_000_000


@dataclass(frozen=True)
class CreditGrant:
    stream_id: int
    absolute_limit: int


def make_credit_frame(
    peer_id: int, generation: int, stream_id: int, absolute_limit: int
) -> Frame:
    """Build a receiver-issued absolute credit grant for one stream."""
    if stream_id not in (TASK_STREAM, RESULT_STREAM):
        raise ValueError("unknown MatrixFlow credit stream")
    if not 0 <= absolute_limit <= MAX_CREDIT:
        raise ValueError("credit limit outside protocol bounds")
    if not 0 <= generation <= 0xFFFFFFFF:
        raise ValueError("credit generation outside protocol bounds")
    return Frame(
        CREDIT, peer_id, generation,
        _PAYLOAD.pack(stream_id, absolute_limit),
    )


def parse_credit_frame(frame: Frame) -> CreditGrant:
    """Validate and decode a CREDIT frame payload."""
    if frame.frame_type != CREDIT:
        raise ValueError("expected MatrixFlow CREDIT frame")
    if len(frame.payload) != _PAYLOAD.size:
        raise ValueError("invalid MatrixFlow CREDIT payload length")
    stream_id, absolute_limit = _PAYLOAD.unpack(frame.payload)
    if stream_id not in (TASK_STREAM, RESULT_STREAM):
        raise ValueError("unknown MatrixFlow credit stream")
    if absolute_limit > MAX_CREDIT:
        raise ValueError("credit limit outside protocol bounds")
    return CreditGrant(stream_id, absolute_limit)


class AbsoluteCreditLedger:
    """Track the newest absolute grant; stale/replayed generations are ignored."""

    def __init__(self, initial_limit: int = 0):
        if not 0 <= initial_limit <= MAX_CREDIT:
            raise ValueError("initial credit limit outside protocol bounds")
        self.limit = initial_limit
        self.generation = -1

    def apply(self, frame: Frame) -> bool:
        grant = parse_credit_frame(frame)
        if frame.sequence <= self.generation:
            return False
        self.generation = frame.sequence
        self.limit = grant.absolute_limit
        return True

    def can_send(self, in_flight: int) -> bool:
        if in_flight < 0:
            raise ValueError("in-flight count cannot be negative")
        return in_flight < self.limit
