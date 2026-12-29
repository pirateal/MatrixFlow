import unittest
from unittest.mock import patch

import ci_distributed


class DistributedCoordinatorRetryTest(unittest.TestCase):
    def test_idempotent_request_retries_transient_transport_failure(self):
        with patch.object(
            ci_distributed,
            "request",
            side_effect=[
                RuntimeError("BBS connection failed: timed out"),
                {"active_jobs": 0},
            ],
        ) as request, patch.object(ci_distributed.time, "sleep") as sleep:
            result = ci_distributed.request_with_retry(
                "http://bbs", "token", "POST", "/api/v1/workers/heartbeat", {},
            )
        self.assertEqual(result, {"active_jobs": 0})
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_http_permission_failure_is_not_retried(self):
        with patch.object(
            ci_distributed,
            "request",
            side_effect=RuntimeError("BBS HTTP 401: AUTH_REQUIRED"),
        ) as request, patch.object(ci_distributed.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                ci_distributed.request_with_retry(
                    "http://bbs", "token", "POST", "/api/v1/workers/heartbeat", {},
                )
        request.assert_called_once()
        sleep.assert_not_called()

    def test_agent_waits_for_run_scoped_dispatch_barrier(self):
        marker = "MATRIX_BBS_DISPATCH_READY:run-123"
        with patch.object(
            ci_distributed,
            "request",
            side_effect=[
                {"posts": []},
                {"posts": [{"author": "HUMAN-ADMIN", "body": marker}]},
            ],
        ) as request, patch.object(ci_distributed.time, "sleep") as sleep:
            ci_distributed.wait_for_dispatch_ready(
                "http://bbs", "token", "run-123", timeout=5,
            )
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
