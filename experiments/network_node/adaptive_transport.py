#!/usr/bin/env python3
"""Relay-first path selection for MatrixFlow's experimental direct QUIC transport.

This is a control-plane state machine only. It deliberately does not own sockets,
move live streams, replay tasks, or replace the existing MuxTunnel implementation.
The caller must keep the authenticated relay available until direct QUIC is
authenticated, ready, and explicitly selected for a new stream/session.
"""
from dataclasses import dataclass
from enum import Enum
import threading


class PathState(str, Enum):
    RELAY_ONLY = "RELAY_ONLY"
    DIRECT_PROBING = "DIRECT_PROBING"
    DIRECT_ACTIVE = "DIRECT_ACTIVE"
    RELAY_FALLBACK = "RELAY_FALLBACK"
    RECOVERING = "RECOVERING"


@dataclass(frozen=True)
class PathSnapshot:
    session_id: str
    generation: int
    state: PathState
    selected_path: str
    relay_healthy: bool
    direct_authenticated: bool
    last_failure: str | None


class AdaptivePathSelector:
    """Select relay or direct QUIC with generation/session fencing.

    Transitions:
      relay healthy -> probe -> authenticated QUIC ready -> direct active
      any direct failure -> relay fallback (or recovering if relay is down)
      relay recovery -> relay-only; direct probing can be attempted again

    A successful direct probe alone is insufficient: mark_direct_ready requires
    both authenticated peer identity and a completed QUIC handshake.
    """

    def __init__(self, session_id: str, generation: int = 1):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not isinstance(generation, int) or generation < 1:
            raise ValueError("generation must be a positive integer")
        self._lock = threading.RLock()
        self.session_id = session_id
        self.generation = generation
        self.state = PathState.RELAY_ONLY
        self.relay_healthy = True
        self.direct_authenticated = False
        self.last_failure = None

    def snapshot(self):
        with self._lock:
            selected = "direct_quic" if self.state == PathState.DIRECT_ACTIVE else (
                "relay" if self.relay_healthy else "none"
            )
            return PathSnapshot(
                self.session_id, self.generation, self.state, selected,
                self.relay_healthy, self.direct_authenticated, self.last_failure,
            )

    def _check_fence(self, session_id, generation):
        return session_id == self.session_id and generation == self.generation

    def begin_direct_probe(self, session_id, generation):
        with self._lock:
            if not self._check_fence(session_id, generation):
                return False
            if not self.relay_healthy or self.state not in (
                PathState.RELAY_ONLY, PathState.RELAY_FALLBACK
            ):
                return False
            self.direct_authenticated = False
            self.state = PathState.DIRECT_PROBING
            self.last_failure = None
            return True

    def mark_direct_ready(self, session_id, generation, *,
                          peer_authenticated, quic_handshake_complete):
        with self._lock:
            if not self._check_fence(session_id, generation):
                return False
            if self.state != PathState.DIRECT_PROBING or not self.relay_healthy:
                return False
            if not peer_authenticated or not quic_handshake_complete:
                self.state = PathState.RELAY_FALLBACK
                self.last_failure = "direct readiness checks failed"
                return False
            self.direct_authenticated = True
            self.state = PathState.DIRECT_ACTIVE
            return True

    def direct_failed(self, session_id, generation, reason):
        with self._lock:
            if not self._check_fence(session_id, generation):
                return False
            if self.state not in (PathState.DIRECT_PROBING, PathState.DIRECT_ACTIVE):
                return False
            self.direct_authenticated = False
            self.last_failure = str(reason)[:240]
            self.state = (
                PathState.RELAY_FALLBACK if self.relay_healthy
                else PathState.RECOVERING
            )
            return True

    def relay_failed(self, session_id, generation, reason):
        with self._lock:
            if not self._check_fence(session_id, generation):
                return False
            self.relay_healthy = False
            self.direct_authenticated = False
            self.last_failure = str(reason)[:240]
            self.state = PathState.RECOVERING
            return True

    def relay_restored(self, session_id, generation):
        with self._lock:
            if not self._check_fence(session_id, generation):
                return False
            self.relay_healthy = True
            self.direct_authenticated = False
            self.state = PathState.RELAY_ONLY
            self.last_failure = None
            return True

    def advance_generation(self, session_id, old_generation, new_generation,
                           new_session_id):
        """Fence every callback from the previous overlay generation."""
        with self._lock:
            if not self._check_fence(session_id, old_generation):
                return False
            if not isinstance(new_generation, int) or new_generation != old_generation + 1:
                return False
            if not isinstance(new_session_id, str) or not new_session_id.strip():
                return False
            if new_session_id == self.session_id:
                return False
            self.generation = new_generation
            self.session_id = new_session_id
            self.state = PathState.RELAY_ONLY
            self.relay_healthy = True
            self.direct_authenticated = False
            self.last_failure = None
            return True
