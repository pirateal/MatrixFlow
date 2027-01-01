"""Demand-driven active/standby scaling for the existing MatrixFlow HardwarePool.

This controller changes task-claim eligibility for already registered workers.
It does not boot VMs, create GitHub runners, or introduce another worker registry.
"""
from __future__ import annotations

import threading
import time
from typing import Any

try:
    from .pool_manager import HardwarePool
except ImportError:  # direct script / unittest discovery from this directory
    from pool_manager import HardwarePool


class ElasticScaler:
    """Promote warm standbys for queue bursts and return them after idle drain."""

    def __init__(
        self,
        pool: HardwarePool,
        *,
        minimum_active: int | None = None,
        maximum_active: int | None = None,
        scale_up_queue_threshold: int = 4,
        idle_timeout_seconds: float = 30.0,
        cooldown_seconds: float = 10.0,
    ) -> None:
        if not isinstance(pool, HardwarePool):
            raise TypeError("pool must be an existing HardwarePool")
        self.pool = pool
        self.minimum_active = (
            pool.base_active_capacity if minimum_active is None else minimum_active
        )
        self.maximum_active = (
            pool.max_capacity if maximum_active is None else maximum_active
        )
        if not 1 <= self.minimum_active <= self.maximum_active <= pool.max_capacity:
            raise ValueError("elastic active limits must fit the configured pool capacity")
        if type(scale_up_queue_threshold) is not int or scale_up_queue_threshold < 1:
            raise ValueError("scale_up_queue_threshold must be a positive integer")
        if idle_timeout_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("idle timeout and cooldown must be non-negative")
        self.scale_up_queue_threshold = scale_up_queue_threshold
        self.idle_timeout_seconds = float(idle_timeout_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self._idle_since: float | None = None
        self._last_scale_at: float | None = None
        self._last_action = "initial"
        self._last_reason = "waiting for workload telemetry"
        self._last_error: str | None = None

    def _cooldown_complete(self, now: float) -> bool:
        return (
            self._last_scale_at is None
            or now - self._last_scale_at >= self.cooldown_seconds
        )

    def _view(
        self,
        pool_snapshot: dict[str, Any],
        *,
        action: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        p = pool_snapshot["pool"]
        tasks = pool_snapshot["tasks"]
        observed_now = time.time() if now is None else now
        return {
            "state": "burst" if self.pool.active_capacity > self.minimum_active else "baseline",
            "action": action,
            "reason": self._last_reason,
            "minimum_active": self.minimum_active,
            "target_active": self.pool.active_capacity,
            "maximum_active": self.maximum_active,
            "active_online": p["active_online"],
            "standby_online": p["standby_online"],
            "draining_online": p.get("draining_online", 0),
            "max_capacity": p.get("max_capacity", self.pool.max_capacity),
            "queued_tasks": tasks.get("queued", 0),
            "leased_tasks": tasks.get("leased", 0),
            "idle_seconds": (
                0.0 if self._idle_since is None
                else max(0.0, round(observed_now - self._idle_since, 3))
            ),
            "last_error": self._last_error,
        }

    def status(self) -> dict[str, Any]:
        """Return observed pool/scaler state without making a scaling decision."""
        return self._view(self.pool.snapshot(), action=self._last_action)

    def evaluate(self, now: float | None = None) -> dict[str, Any]:
        """Apply one policy step; pass now to make tests deterministic."""
        now = time.time() if now is None else float(now)
        snapshot = self.pool.snapshot(now)
        tasks = snapshot["tasks"]
        queued = int(tasks.get("queued", 0))
        leased = int(tasks.get("leased", 0))
        target = self.pool.active_capacity
        action = "hold"

        if queued >= self.scale_up_queue_threshold and target < self.maximum_active:
            self._idle_since = None
            if self._cooldown_complete(now):
                self.pool.set_active_capacity(self.maximum_active, now=now)
                self._last_scale_at = now
                self._last_reason = (
                    f"queued backlog {queued} reached threshold "
                    f"{self.scale_up_queue_threshold}"
                )
                action = "scale_up"
            else:
                self._last_reason = "scale-up suppressed by cooldown"
                action = "cooldown"
        elif queued == 0 and leased == 0 and target > self.minimum_active:
            if self._idle_since is None:
                self._idle_since = now
            idle_for = now - self._idle_since
            if idle_for >= self.idle_timeout_seconds and self._cooldown_complete(now):
                self.pool.set_active_capacity(self.minimum_active, now=now)
                self._last_scale_at = now
                self._idle_since = None
                self._last_reason = (
                    f"queue and leases empty for {idle_for:.1f}s; "
                    "returned burst workers to standby"
                )
                action = "scale_down"
            elif idle_for < self.idle_timeout_seconds:
                self._last_reason = (
                    f"waiting for {self.idle_timeout_seconds:.1f}s idle window "
                    f"({idle_for:.1f}s observed)"
                )
                action = "idle_wait"
            else:
                self._last_reason = "scale-down suppressed by cooldown"
                action = "cooldown"
        else:
            self._idle_since = None
            if queued or leased:
                self._last_reason = (
                    f"work remains: {queued} queued and {leased} leased"
                )
            else:
                self._last_reason = "baseline active capacity is already selected"

        self._last_action = action
        self._last_error = None
        return self._view(self.pool.snapshot(now), action=action, now=now)

    def run_forever(
        self,
        stop_event: threading.Event,
        *,
        interval_seconds: float = 2.0,
    ) -> None:
        """Run the policy loop in a service thread until stopped."""
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        while not stop_event.is_set():
            try:
                self.evaluate()
            except Exception as exc:  # keep a supervisory loop alive and observable
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_action = "error"
                self._last_reason = "elastic policy evaluation failed"
            stop_event.wait(interval_seconds)
