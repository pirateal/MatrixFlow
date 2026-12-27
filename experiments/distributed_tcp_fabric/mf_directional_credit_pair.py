"""Independent MatrixFlow credit controllers for each TCP direction.

This is a controller primitive, not yet wired into the adaptive coordinator's
wire protocol. Callers must feed independently measured pressure signals for
each direction; sharing one observation stream defeats the separation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mf_directional_credit import AdaptiveCreditController


@dataclass
class DirectionalCreditPair:
    """Maintain independent downlink and uplink in-flight credit windows."""

    downlink: AdaptiveCreditController = field(default_factory=AdaptiveCreditController)
    uplink: AdaptiveCreditController = field(default_factory=AdaptiveCreditController)

    def observe_downlink(self, rtt_seconds: float, worker_slots_in_use: int):
        """Update only task/activation credits flowing coordinator -> worker."""
        return self.downlink.observe(rtt_seconds, worker_slots_in_use)

    def observe_uplink(self, rtt_seconds: float, result_queue_slots_in_use: int):
        """Update only result/activation credits flowing worker -> coordinator."""
        return self.uplink.observe(rtt_seconds, result_queue_slots_in_use)

    def snapshot(self) -> dict[str, int]:
        """Return both independently managed windows."""
        return {
            "downlink_window": self.downlink.window,
            "uplink_window": self.uplink.window,
        }
