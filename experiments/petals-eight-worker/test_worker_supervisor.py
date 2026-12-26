#!/usr/bin/env python3
"""Unit tests for the Petals worker supervisor's Actions job-state parser."""
import unittest

from run_worker_supervised import latest_job_status


class LatestJobStatusTests(unittest.TestCase):
    def test_completed_client_job_is_detected(self):
        payload = {"jobs": [{"name": "Generate tokens", "status": "completed", "conclusion": "failure"}]}
        self.assertEqual(latest_job_status(payload, "Generate tokens"), ("completed", "failure"))

    def test_running_job_does_not_trigger_shutdown(self):
        payload = {"jobs": [{"name": "Generate tokens", "status": "in_progress", "conclusion": None}]}
        self.assertEqual(latest_job_status(payload, "Generate tokens"), ("in_progress", None))

    def test_other_job_names_are_ignored(self):
        payload = {"jobs": [{"name": "Petals worker", "status": "completed", "conclusion": "success"}]}
        self.assertIsNone(latest_job_status(payload, "Generate tokens"))

    def test_latest_attempt_wins(self):
        payload = {"jobs": [
            {"id": 10, "run_attempt": 1, "name": "Generate tokens", "status": "completed", "conclusion": "failure"},
            {"id": 20, "run_attempt": 2, "name": "Generate tokens", "status": "in_progress", "conclusion": None},
        ]}
        self.assertEqual(latest_job_status(payload, "Generate tokens"), ("in_progress", None))


if __name__ == "__main__":
    unittest.main()
