"""Adaptive AIMD controller for MatrixFlow directional task credits."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class AdaptiveCreditController:
    """Tune outstanding work using RTT and worker slab-occupancy feedback.

    The controller is deliberately conservative: additive increase is slow,
    while repeated congestion signals cause a multiplicative decrease.
    """

    min_window: int = 8
    max_window: int = 128
    window: int = 16
    increase_every: int = 8
    ewma_weight: float = 0.2
    congestion_samples: int = 4
    busy_fraction: float = 0.90
    low_busy_fraction: float = 0.60
    decrease_factor: float = 0.70
    latency_congestion_factor: float = 2.0
    latency_recovery_factor: float = 1.8
    smoothed_rtt: float | None = None
    minimum_rtt: float | None = None
    stable_samples: int = 0
    congested_samples: int = 0
    adjustments: list[tuple[int, int, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (1 <= self.min_window <= self.window <= self.max_window):
            raise ValueError("require 1 <= min_window <= window <= max_window")
        if self.increase_every < 1 or self.congestion_samples < 1:
            raise ValueError("controller sample intervals must be positive")
        if not (0.0 < self.ewma_weight <= 1.0):
            raise ValueError("ewma_weight must be in (0, 1]")
        if not (0.0 < self.decrease_factor < 1.0):
            raise ValueError("decrease_factor must be in (0, 1)")

    def observe(self, rtt_seconds: float, worker_slots_in_use: int) -> dict[str, float | int | str | None]:
        """Consume one result's RTT and worker occupancy and return controller state."""
        if not math.isfinite(rtt_seconds) or rtt_seconds <= 0:
            raise ValueError("RTT must be a finite positive number")
        if worker_slots_in_use < 0:
            raise ValueError("worker occupancy cannot be negative")

        self.minimum_rtt = (
            rtt_seconds if self.minimum_rtt is None
            else min(self.minimum_rtt, rtt_seconds)
        )
        self.smoothed_rtt = (
            rtt_seconds if self.smoothed_rtt is None
            else self.ewma_weight * rtt_seconds
            + (1.0 - self.ewma_weight) * self.smoothed_rtt
        )

        before = self.window
        reason: str | None = None
        busy_limit = max(4, math.ceil(self.window * self.busy_fraction))
        busy = worker_slots_in_use >= busy_limit
        high_latency = (
            self.minimum_rtt is not None
            and self.smoothed_rtt > self.minimum_rtt * self.latency_congestion_factor
            and rtt_seconds > self.minimum_rtt * 1.25
        )

        if busy or high_latency:
            self.congested_samples += 1
            self.stable_samples = 0
            if self.congested_samples >= self.congestion_samples:
                if self.window > self.min_window:
                    reduced = max(self.min_window, int(self.window * self.decrease_factor))
                    if reduced == self.window:
                        reduced = max(self.min_window, self.window - 1)
                    self.window = reduced
                    reason = "worker_slab_pressure" if busy else "round_trip_latency"
                self.congested_samples = 0
        else:
            self.congested_samples = 0
            low_busy_limit = max(3, int(self.window * self.low_busy_fraction))
            low_latency = (
                self.minimum_rtt is not None
                and self.smoothed_rtt <= self.minimum_rtt * self.latency_recovery_factor
            )
            if low_latency and worker_slots_in_use <= low_busy_limit:
                self.stable_samples += 1
                if self.stable_samples >= self.increase_every:
                    if self.window < self.max_window:
                        self.window += 1
                        reason = "stable_additive_increase"
                    self.stable_samples = 0
            else:
                self.stable_samples = 0

        if self.window != before:
            self.adjustments.append((before, self.window, reason or "unspecified"))

        return {
            "window": self.window,
            "smoothed_rtt_ms": self.smoothed_rtt * 1000.0,
            "minimum_rtt_ms": self.minimum_rtt * 1000.0,
            "worker_slots_in_use": worker_slots_in_use,
            "adjustment": reason,
        }

# Adaptive-credit workflow verification is exercised by the branch push.

# Live full-duplex validation uses the coordinator's measured RTT and worker slab load.

# Repeat-run validation: confirm AIMD adapts across independent relay sessions.
