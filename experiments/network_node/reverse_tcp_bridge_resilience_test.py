#!/usr/bin/env python3
"""Fast resilience tests for DNS fallback, transport retry and rendezvous freshness."""
import json
import unittest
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
        with patch.object(bridge, "github_api", side_effect=[run, [_comment(record)]]), \\
             patch.object(bridge.time, "time", return_value=1000), \\
             patch.object(bridge.time, "monotonic", side_effect=[0, 0, 10]), \\
             patch.object(bridge.time, "sleep"):
            with self.assertRaisesRegex(TimeoutError, "no valid controller rendezvous"):
                bridge.find_rendezvous(
                    "token", "owner/repo", 77, 526, timeout=5,
                    require_tls=True, return_record=True,
                )

        with patch.object(bridge, "github_api", side_effect=[run, [_comment(record)]]), \\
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

    def test_failed_pre_ready_worker_slot_can_be_reclaimed_safely(self):
        import threading
        controller = BridgeController.__new__(BridgeController)
        controller.lock = threading.RLock()
        controller.ready = threading.Event()
        old_stream = object()
        replacement_stream = object()
        controller.pending = {"worker-01": old_stream}

        self.assertTrue(controller.release_pending_worker("worker-01", old_stream))
        self.assertNotIn("worker-01", controller.pending)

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
