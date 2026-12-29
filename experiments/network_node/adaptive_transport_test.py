#!/usr/bin/env python3
import unittest

from adaptive_transport import AdaptivePathSelector, PathState


class AdaptivePathSelectorTests(unittest.TestCase):
    def setUp(self):
        self.path = AdaptivePathSelector("session-A", 1)

    def test_starts_relay_first(self):
        snap = self.path.snapshot()
        self.assertEqual(snap.state, PathState.RELAY_ONLY)
        self.assertEqual(snap.selected_path, "relay")
        self.assertTrue(snap.relay_healthy)

    def test_probe_does_not_switch_before_authenticated_quic_ready(self):
        self.assertTrue(self.path.begin_direct_probe("session-A", 1))
        self.assertEqual(self.path.snapshot().selected_path, "relay")
        self.assertFalse(self.path.mark_direct_ready(
            "session-A", 1, peer_authenticated=False,
            quic_handshake_complete=True,
        ))
        self.assertEqual(self.path.snapshot().state, PathState.RELAY_FALLBACK)
        self.assertEqual(self.path.snapshot().selected_path, "relay")

    def test_switches_only_after_both_readiness_checks(self):
        self.assertTrue(self.path.begin_direct_probe("session-A", 1))
        self.assertTrue(self.path.mark_direct_ready(
            "session-A", 1, peer_authenticated=True,
            quic_handshake_complete=True,
        ))
        snap = self.path.snapshot()
        self.assertEqual(snap.state, PathState.DIRECT_ACTIVE)
        self.assertEqual(snap.selected_path, "direct_quic")
        self.assertTrue(snap.relay_healthy)

    def test_direct_failure_falls_back_without_dropping_relay(self):
        self.path.begin_direct_probe("session-A", 1)
        self.path.mark_direct_ready(
            "session-A", 1, peer_authenticated=True,
            quic_handshake_complete=True,
        )
        self.assertTrue(self.path.direct_failed("session-A", 1, "socket reset"))
        snap = self.path.snapshot()
        self.assertEqual(snap.state, PathState.RELAY_FALLBACK)
        self.assertEqual(snap.selected_path, "relay")
        self.assertTrue(snap.relay_healthy)
        self.assertFalse(snap.direct_authenticated)

    def test_probe_failure_stays_on_relay(self):
        self.path.begin_direct_probe("session-A", 1)
        self.assertTrue(self.path.direct_failed("session-A", 1, "timeout"))
        self.assertEqual(self.path.snapshot().selected_path, "relay")

    def test_both_paths_down_enters_recovering(self):
        self.path.begin_direct_probe("session-A", 1)
        self.path.relay_failed("session-A", 1, "relay lost")
        snap = self.path.snapshot()
        self.assertEqual(snap.state, PathState.RECOVERING)
        self.assertEqual(snap.selected_path, "none")

    def test_relay_restore_returns_to_relay_only(self):
        self.path.relay_failed("session-A", 1, "relay lost")
        self.assertTrue(self.path.relay_restored("session-A", 1))
        self.assertEqual(self.path.snapshot().state, PathState.RELAY_ONLY)
        self.assertEqual(self.path.snapshot().selected_path, "relay")

    def test_stale_session_and_generation_callbacks_rejected(self):
        self.assertFalse(self.path.begin_direct_probe("old-session", 1))
        self.assertFalse(self.path.begin_direct_probe("session-A", 2))
        self.path.begin_direct_probe("session-A", 1)
        self.assertFalse(self.path.mark_direct_ready(
            "session-A", 2, peer_authenticated=True,
            quic_handshake_complete=True,
        ))

    def test_generation_advance_fences_old_direct_session(self):
        self.path.begin_direct_probe("session-A", 1)
        self.path.mark_direct_ready(
            "session-A", 1, peer_authenticated=True,
            quic_handshake_complete=True,
        )
        self.assertTrue(self.path.advance_generation(
            "session-A", 1, 2, "session-B"
        ))
        snap = self.path.snapshot()
        self.assertEqual(snap.generation, 2)
        self.assertEqual(snap.session_id, "session-B")
        self.assertEqual(snap.state, PathState.RELAY_ONLY)
        self.assertFalse(self.path.direct_failed("session-A", 1, "late callback"))
        self.assertFalse(self.path.begin_direct_probe("session-A", 1))

    def test_generation_must_advance_exactly_once(self):
        self.assertFalse(self.path.advance_generation(
            "session-A", 1, 3, "session-C"
        ))
        self.assertFalse(self.path.advance_generation(
            "session-A", 1, 2, "session-A"
        ))
        self.assertEqual(self.path.snapshot().generation, 1)

    def test_no_probe_while_relay_down(self):
        self.path.relay_failed("session-A", 1, "offline")
        self.assertFalse(self.path.begin_direct_probe("session-A", 1))

    def test_direct_probe_can_be_retried_after_fallback(self):
        self.path.begin_direct_probe("session-A", 1)
        self.path.direct_failed("session-A", 1, "first attempt failed")
        self.assertTrue(self.path.begin_direct_probe("session-A", 1))
        self.assertTrue(self.path.mark_direct_ready(
            "session-A", 1, peer_authenticated=True,
            quic_handshake_complete=True,
        ))
        self.assertEqual(self.path.snapshot().selected_path, "direct_quic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
