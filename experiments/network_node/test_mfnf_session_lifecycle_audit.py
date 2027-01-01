import unittest

from mfnf_session_lifecycle_audit import audit_events


WORKERS = ["worker-01", "worker-02"]


def good_trace():
    return [
        {"event": "controller_started"},
        {"event": "worker_authenticated", "worker": "worker-01"},
        {"event": "worker_authenticated", "worker": "worker-02"},
        {"event": "controller_ready"},
        {"event": "worker_welcome_sent", "worker": "worker-01"},
        {"event": "worker_welcome_sent", "worker": "worker-02"},
        {"event": "overlay_link_up", "worker": "worker-01"},
        {"event": "overlay_link_up", "worker": "worker-02"},
    ]


class LifecycleAuditTests(unittest.TestCase):
    def test_complete_ordered_trace_qualifies(self):
        self.assertTrue(audit_events(good_trace(), WORKERS)["qualified"])

    def test_ready_before_all_authentication_fails(self):
        events = [{"event": "worker_authenticated", "worker": "worker-01"},
                  {"event": "controller_ready"}]
        report = audit_events(events, WORKERS)
        self.assertFalse(report["qualified"])
        self.assertIn("ready_before_all_workers_authenticated", report["ordering_errors"])

    def test_missing_welcome_fails(self):
        events = good_trace()[:5]
        report = audit_events(events, WORKERS)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["missing_welcome"], ["worker-02"])

    def test_link_before_welcome_fails(self):
        events = good_trace()[:4] + [{"event": "overlay_link_up", "worker": "worker-01"}]
        report = audit_events(events, WORKERS)
        self.assertIn("overlay_link_before_welcome", report["ordering_errors"])

    def test_post_ready_retry_is_reported_not_counted(self):
        events = good_trace() + [{"event": "worker_session_error", "worker": "worker-02"}]
        report = audit_events(events, WORKERS)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["post_ready_session_events"], ["worker-02"])

    def test_duplicate_authentication_before_ready_fails(self):
        events = [{"event": "worker_authenticated", "worker": "worker-01"},
                  {"event": "worker_authenticated", "worker": "worker-01"}]
        report = audit_events(events, WORKERS)
        self.assertIn("duplicate_authentication_before_ready", report["ordering_errors"])

    def test_unknown_worker_fails_closed(self):
        events = [{"event": "worker_authenticated", "worker": "worker-99"}]
        self.assertIn("unknown_or_missing_worker",
                      audit_events(events, WORKERS)["ordering_errors"])

    def test_invalid_event_type_rejected(self):
        with self.assertRaises(TypeError):
            audit_events([None], WORKERS)

    def test_empty_worker_set_rejected(self):
        with self.assertRaises(ValueError):
            audit_events([], [])

if __name__ == "__main__":
    unittest.main()

# Offline regression suite; no network services are opened.
