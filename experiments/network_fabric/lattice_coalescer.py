#!/usr/bin/env python3
"""Bounded time-and-size coalescing for MatrixFlow FP4 lattice tiles."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable

from lattice_batch import (
    LatticeTile,
    MAX_FRAME_BYTES,
    MAX_TILES,
    encode_request,
)

ZERO_BATCH_ID = bytes(16)


@dataclass(frozen=True)
class CoalescedBatch:
    tiles: tuple[LatticeTile, ...]
    estimated_request_bytes: int
    queued_for_ms: float
    flush_reason: str


def estimate_request_frame_bytes(tile: LatticeTile) -> int:
    """Exact MFLB request-frame size for one validated tile."""
    # The codec performs strict value, shape and identifier validation.
    frame = encode_request((tile,), ZERO_BATCH_ID, 0)
    return len(frame)


class AdaptiveLatticeCoalescer:
    """Coalesce compatible FP4 tiles, flushing on count, bytes or age.

    The policy is intentionally bounded. It does not wait indefinitely for a
    large batch: a latency deadline flushes partial batches. It also never
    splits a tile, exceeds MFLB frame limits, or reorders accepted tiles.
    """

    def __init__(
        self,
        *,
        max_tiles: int = 128,
        max_frame_bytes: int = 64 * 1024,
        max_queue_delay_ms: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if type(max_tiles) is not int or not 1 <= max_tiles <= MAX_TILES:
            raise ValueError("max_tiles must be in 1..MAX_TILES")
        if (
            type(max_frame_bytes) is not int
            or max_frame_bytes < 72 + 12 + 2
            or max_frame_bytes > MAX_FRAME_BYTES
        ):
            raise ValueError("max_frame_bytes outside supported frame limits")
        if (
            isinstance(max_queue_delay_ms, bool)
            or not isinstance(max_queue_delay_ms, (int, float))
            or max_queue_delay_ms < 0
        ):
            raise ValueError("max_queue_delay_ms must be non-negative")
        self.max_tiles = max_tiles
        self.max_frame_bytes = max_frame_bytes
        self.max_queue_delay_ms = float(max_queue_delay_ms)
        self._clock = clock
        self._pending: list[LatticeTile] = []
        self._pending_bytes = 72
        self._first_queued_at: float | None = None

    @property
    def pending_tiles(self) -> int:
        return len(self._pending)

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes if self._pending else 0

    def _now(self, supplied: float | None) -> float:
        value = self._clock() if supplied is None else supplied
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("time must be numeric")
        return float(value)

    def _age_ms(self, now: float) -> float:
        if self._first_queued_at is None:
            return 0.0
        return max(0.0, (now - self._first_queued_at) * 1000.0)

    def _take(self, now: float, reason: str) -> CoalescedBatch | None:
        if not self._pending:
            return None
        batch = CoalescedBatch(
            tiles=tuple(self._pending),
            estimated_request_bytes=self._pending_bytes,
            queued_for_ms=self._age_ms(now),
            flush_reason=reason,
        )
        self._pending = []
        self._pending_bytes = 72
        self._first_queued_at = None
        return batch

    def flush(self, *, now: float | None = None) -> CoalescedBatch | None:
        """Explicitly flush the pending partial batch."""
        current = self._now(now)
        return self._take(current, "explicit")

    def flush_if_due(self, *, now: float | None = None) -> CoalescedBatch | None:
        """Flush a partial batch when its oldest tile reaches the latency bound."""
        current = self._now(now)
        if (
            self._pending
            and self._age_ms(current) >= self.max_queue_delay_ms
        ):
            return self._take(current, "latency-deadline")
        return None

    def add(
        self, tile: LatticeTile, *, now: float | None = None
    ) -> tuple[CoalescedBatch, ...]:
        current = self._now(now)
        # Validate before mutating the queue. An invalid incoming tile must not
        # cause an otherwise due batch to be flushed and lost to the caller.
        tile_bytes = estimate_request_frame_bytes(tile)
        if tile_bytes > self.max_frame_bytes:
            raise ValueError("single tile exceeds configured frame budget")

        emitted: list[CoalescedBatch] = []
        due = self.flush_if_due(now=current)
        if due is not None:
            emitted.append(due)

        if self._pending and any(
            existing.tile_id == tile.tile_id for existing in self._pending
        ):
            prior = self._take(current, "duplicate-tile-id")
            if prior is not None:
                emitted.append(prior)

        would_exceed_tiles = len(self._pending) + 1 > self.max_tiles
        would_exceed_bytes = self._pending_bytes + tile_bytes - 72 > self.max_frame_bytes
        if self._pending and (would_exceed_tiles or would_exceed_bytes):
            reason = "tile-limit" if would_exceed_tiles else "frame-byte-limit"
            prior = self._take(current, reason)
            if prior is not None:
                emitted.append(prior)

        if not self._pending:
            self._first_queued_at = current
            self._pending_bytes = 72 + tile_bytes - 72
        else:
            self._pending_bytes += tile_bytes - 72
        self._pending.append(tile)

        if len(self._pending) >= self.max_tiles:
            ready = self._take(current, "tile-limit")
            if ready is not None:
                emitted.append(ready)
        elif self._pending_bytes >= self.max_frame_bytes:
            ready = self._take(current, "frame-byte-limit")
            if ready is not None:
                emitted.append(ready)

        return tuple(emitted)

    def coalesce(
        self, tiles: Iterable[LatticeTile], *, start_time: float = 0.0
    ) -> tuple[CoalescedBatch, ...]:
        """Batch an already available workload without adding artificial delay."""
        batches: list[CoalescedBatch] = []
        current = float(start_time)
        for tile in tiles:
            batches.extend(self.add(tile, now=current))
        tail = self.flush(now=current)
        if tail is not None:
            batches.append(tail)
        return tuple(batches)
