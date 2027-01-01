"""Tests for the reverse-link worker identity gate and GitHub job visibility."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import reverse_tcp_bridge as bridge


class WorkerJobIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run = {
            "id": 12345,
            "repository": {"full_name": "pirateal/MatrixFlow"},
            "head_branch": "matrixflow-hypercloud-foundation-v1",
            "head_sha": "a" * 40,
        }

    def test_transient_queued_job_visibility_is_retried(self) -> None:
        prefix = "workers (pool-worker-1, x86-64)"
        bridge_jobs = [
            {"jobs": [{"name": prefix, "status": "queued"}]},
            {"jobs": [{"name": prefix, "status": "in_progress"}]},
        ]
        with patch.object(bridge, "github_api",
                          side_effect=[self.run, *bridge_jobs]) as api, \
             patch.object(bridge.time, "monotonic", side_effect=[100.0, 100.0]), \
             patch.object(bridge.time, "sleep") as sleep:
            bridge.verify_worker_github_token(
                "x" * 40,
                "pirateal/MatrixFlow",
                "12345",
                "pool-worker-1",
                "matrixflow-hypercloud-foundation-v1",
                "a" * 40,
            )
        self.assertEqual(api.call_count, 3)
        sleep.assert_called_once_with(1.0)

    def test_wrong_worker_identity_remains_denied(self) -> None:
        with patch.object(
            bridge, "github_api",
            side_effect=[
                self.run,
                {"jobs": [{"name": "workers (pool-worker-2, x86-64)",
                           "status": "in_progress"}]},
            ],
        ), patch.object(bridge.time, "monotonic", side_effect=[100.0, 113.0]):
            with self.assertRaisesRegex(PermissionError, "no active authorized worker"):
                bridge.verify_worker_github_token(
                    "x" * 40,
                    "pirateal/MatrixFlow",
                    "12345",
                    "pool-worker-1",
                    "matrixflow-hypercloud-foundation-v1",
                    "a" * 40,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
