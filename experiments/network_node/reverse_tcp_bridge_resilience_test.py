#!/usr/bin/env python3
"""Fast resilience tests for DNS fallback, transport retry and rendezvous freshness."""
import contextlib
import io
import json
import unittest
import urllib.error
from email.message import Message
from unittest.mock import Mock, patch

import reverse_tcp_bridge as bridge
from reverse_tcp_bridge import BridgeController


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def _comment(record):
    return {
        "user": {"login": "github-actions[bot]"},
        "body": bridge.RENDEZVOUS_MARKER + "\n" +
                json.dumps({"record": record}),
    }


class ReverseBridgeResilienceTests(unittest.TestCase):
    def test_doh_tries_second_resolver_when_first_has_no_answer(self):
        responses = [
            _Response({"Status": 2, "Answer": []}),
            _Response({"Status": 0, "Answer": [
                {"type": 1, "data": "198.51.100.23"},
                {"type": 16, "data": "ignored"},
            ]}),
        ]
        with patch.object(bridge.urllib.request, "urlopen",
                          side_effect=responses) as urlopen:
            self.assertEqual(
                bridge.resolve_doh("relay.example", timeout=2),
                ["198.51.100.23"],
            )
        self.assertEqual(urlopen.call_count, 2)

    def test_transport_retry_recovers_after_transient_connect_error(self):
        stream = object()
        with patch.object(
            bridge, "connect_websocket",
            side_effect=[OSError("temporary DNS/relay failure"), stream],
        ) as connect, patch.object(bridge.time, "sleep"):
            self.assertIs(bridge.connect_websocket_retry("wss://relay.example/mfrpc", timeout=5), stream)
        self.assertEqual(connect.call_count, 2)

    def test_rendezvous_skips_expired_and_wrong_commit_records(self):
        run = {
            "created_at": "2026-12-29T00:00:00Z",
            "head_branch": "matrixflow-internal-network-secure-v1",
            "head_sha": "current-sha",
        }
        base = {
            "run_id": "77", "repo": "owner/repo",
            "branch": run["head_branch"], "head_sha": "current-sha",
            "url": "wss://relay.example/mfrpc", "expires": 1100,
            "tls_fingerprint": "a" * 64,
        }
        expired = dict(base, expires=999)
        wrong_commit = dict(base, head_sha="old-sha")
        valid = dict(base)
        with patch.object(bridge, "github_api", side_effect=[run, [
            _comment(expired), _comment(wrong_commit), _comment(valid)
        ]]), patch.object(bridge.time, "time", return_value=1000):
            result = bridge.find_rendezvous(
                "token", "owner/repo", 77, 526, timeout=5,
                require_tls=True, return_record=True,
            )
        self.assertEqual(result, valid)

    def test_github_api_logs_safe_rate_limit_diagnostics_and_retries_get(self):
        url = "https://api.github.com/repos/owner/repo/actions/runs/77"
        headers = Message()
        headers["Retry-After"] = "1"
        headers["X-GitHub-Request-Id"] = "MF-REQUEST-123"
        headers["X-RateLimit-Resource"] = "core"
        failure = urllib.error.HTTPError(
            url, 403, "Forbidden", headers,
            io.BytesIO(json.dumps({
                "message": "You have exceeded a secondary rate limit.",
                "documentation_url": "https://docs.github.com/rest/overview/resources-in-the-rest-api#secondary-rate-limits",
            }).encode("utf-8")),
        )
        output = io.StringIO()
        with patch.object(bridge.urllib.request, "urlopen",
                          side_effect=[failure, _Response({"id": 77})]) as urlopen, \
             patch.object(bridge.time, "sleep") as sleep, \
             contextlib.redirect_stdout(output):
            result = bridge.github_api("GET", url, "NEVER-LOG-THIS-TOKEN")
        self.assertEqual(result, {"id": 77})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1.0)
        logged = output.getvalue()
        self.assertIn("MF-REQUEST-123", logged)
        self.assertIn("secondary rate limit", logged)
        self.assertNotIn("NEVER-LOG-THIS-TOKEN", logged)

    def test_github_api_reports_permission_403_without_retrying(self):
        url = "https://api.github.com/repos/owner/repo/issues/77/comments"
        headers = Message()
        headers["X-GitHub-Request-Id"] = "MF-PERMISSION-403"
        failure = urllib.error.HTTPError(
            url, 403, "Forbidden", headers,
            io.BytesIO(json.dumps({
                "message": "Resource not accessible by integration",
            }).encode("utf-8")),
        )
        output = io.StringIO()
        with patch.object(bridge.urllib.request, "urlopen",
                          side_effect=failure) as urlopen, \
             contextlib.redirect_stdout(output):
            with self.assertRaises(bridge.GitHubAPIError) as caught:
                bridge.github_api("GET", url, "NEVER-LOG-THIS-TOKEN")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(urlopen.call_count, 1)
        self.assertIn("Resource not accessible by integration", str(caught.exception))
        self.assertIn("MF-PERMISSION-403", output.getvalue())
        self.assertNotIn("NEVER-LOG-THIS-TOKEN", output.getvalue())

    def test_raw_tcp_rendezvous_requires_explicit_flag_and_pinned_tls(self):
        run = {
            "created_at": "2026-12-29T00:00:00Z",
            "head_branch": "matrixflow-internal-network-secure-v1",
            "head_sha": "current-sha",
        }
        record = {
            "run_id": "77", "repo": "owner/repo",
            "branch": run["head_branch"], "head_sha": "current-sha",
            "url": "ws://relay.example:37315/mfrpc", "expires": 1100,
            "tls_fingerprint": "a" * 64,
        }
        with patch.object(bridge, "github_api", side_effect=[run, [_comment(record)]]), \
             patch.object(bridge.time, "time", return_value=1000), \
             patch.object(bridge.time, "monotonic", side_effect=[0, 0, 10]), \
             patch.object(bridge.time, "sleep"):
            with self.assertRaisesRegex(TimeoutError, "no valid controller rendezvous"):
                bridge.find_rendezvous(
                    "token", "owner/repo", 77, 526, timeout=5,
                    require_tls=True, return_record=True,
                )

        with patch.object(bridge, "github_api", side_effect=[run, [_comment(record)]]), \
             patch.object(bridge.time, "time", return_value=1000):
            result = bridge.find_rendezvous(
                "token", "owner/repo", 77, 526, timeout=5,
                require_tls=True, return_record=True, allow_plain_ws=True,
            )
        self.assertEqual(result, record)

    def test_raw_tcp_rendezvous_cannot_disable_inner_tls_requirement(self):
        with self.assertRaisesRegex(ValueError, "pinned inner TLS"):
            bridge.find_rendezvous(
                "token", "owner/repo", 77, 526, timeout=1,
                allow_plain_ws=True,
            )

    def test_authenticated_worker_session_waits_for_explicit_shutdown(self):
        controller = BridgeController.__new__(BridgeController)
        controller.done = Mock()
        controller.wait_for_session_end()
        controller.done.wait.assert_called_once_with()

    def test_authenticated_worker_is_welcomed_before_full_roster_arrives(self):
        import threading
        controller = BridgeController.__new__(BridgeController)
        controller.lock = threading.RLock()
        controller.workers = ("worker-01", "worker-02")
        controller.pending = {}
        controller.muxes = {}
        controller.ready = threading.Event()
        controller.route_open = Mock()
        first_mux = Mock()
        second_mux = Mock()
        with patch.object(bridge, "send_frame") as send, \
             patch.object(bridge, "MuxTunnel", side_effect=[first_mux, second_mux]) as mux_factory:
            returned = controller.register_authenticated_worker("worker-01", "stream-01")
            self.assertIs(returned, first_mux)
            send.assert_called_once_with("stream-01", {"type": "welcome", "worker": "worker-01"})
            mux_factory.assert_called_once()
            self.assertIn("worker-01", controller.muxes)
            self.assertFalse(controller.ready.is_set())
            controller.register_authenticated_worker("worker-02", "stream-02")
            self.assertTrue(controller.ready.is_set())
            self.assertEqual(set(controller.muxes), {"worker-01", "worker-02"})
    def test_failed_pre_ready_worker_slot_can_be_reclaimed_safely(self):
        import threading
        controller = BridgeController.__new__(BridgeController)
        controller.lock = threading.RLock()
        controller.ready = threading.Event()
        old_stream = object()
        replacement_stream = object()
        old_mux = Mock()
        controller.pending = {"worker-01": old_stream}
        controller.muxes = {"worker-01": old_mux}

        self.assertTrue(controller.release_pending_worker("worker-01", old_stream))
        self.assertNotIn("worker-01", controller.pending)
        self.assertNotIn("worker-01", controller.muxes)
        old_mux.close.assert_called_once()

        controller.pending["worker-01"] = replacement_stream
        self.assertFalse(controller.release_pending_worker("worker-01", old_stream))
        self.assertIs(controller.pending["worker-01"], replacement_stream)

        controller.ready.set()
        self.assertFalse(controller.release_pending_worker("worker-01", replacement_stream))
        self.assertIs(controller.pending["worker-01"], replacement_stream)

    def test_rendezvous_times_out_when_only_stale_records_exist(self):
        run = {
            "created_at": "2026-12-29T00:00:00Z",
            "head_branch": "matrixflow-internal-network-secure-v1",
            "head_sha": "current-sha",
        }
        stale = {
            "run_id": "76", "repo": "owner/repo",
            "branch": run["head_branch"], "head_sha": "old-sha",
            "url": "wss://relay.example/mfrpc", "expires": 9999,
            "tls_fingerprint": "b" * 64,
        }
        with patch.object(bridge, "github_api", side_effect=[run, [_comment(stale)]]), \
             patch.object(bridge.time, "time", return_value=1000), \
             patch.object(bridge.time, "monotonic", side_effect=[0, 0, 10]), \
             patch.object(bridge.time, "sleep"):
            with self.assertRaisesRegex(TimeoutError, "no valid controller rendezvous"):
                bridge.find_rendezvous(
                    "token", "owner/repo", 77, 526, timeout=5,
                    require_tls=True, return_record=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
