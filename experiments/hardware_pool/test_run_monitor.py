import unittest
from experiments.hardware_pool.run_monitor import monitor, render


def job(name, status, conclusion=None, steps=None):
    return {
        "name": name, "status": status, "conclusion": conclusion,
        "started_at": "2026-12-31T10:00:00Z", "completed_at": None,
        "steps": steps or [],
    }


class MonitorTests(unittest.TestCase):
    def test_render_shows_active_step_and_waits_for_all_jobs(self):
        jobs = [
            job("Authenticated AI compute pool controller", "in_progress",
                steps=[{"name": "Start controller", "status": "in_progress"}]),
            job("workers (pool-worker-1, x86-64)", "completed", "success",
                [{"name": "Join pool", "status": "completed", "conclusion": "success"}]),
        ]
        report, failed, done = render(jobs, expected=2)
        self.assertIn("Start controller", report)
        self.assertFalse(failed)
        self.assertFalse(done)

    def test_failure_is_detected_and_named(self):
        jobs = [job("workers (pool-worker-2, x86-64)", "completed", "failure",
                    [{"name": "Download model", "status": "completed", "conclusion": "failure"}])]
        report, failed, done = render(jobs, expected=1)
        self.assertTrue(failed)
        self.assertTrue(done)
        self.assertIn("Download model", report)

    def test_monitor_finishes_when_expected_jobs_complete(self):
        payload = {"jobs": [
            job("Authenticated AI compute pool controller", "completed", "success"),
            job("workers (pool-worker-1, x86-64)", "completed", "success"),
        ]}
        output = []
        rc = monitor("owner/repo", 123, "token", expected=2, interval=0,
                     fetch=lambda url, token: payload, sleep=lambda n: None,
                     emit=lambda *a, **k: output.append(a[0]))
        self.assertEqual(rc, 0)
        self.assertTrue(any("Cohort complete" in line for line in output))

    def test_monitor_cancels_run_immediately_on_failure(self):
        payload = {"jobs": [
            job("Authenticated AI compute pool controller", "completed", "failure"),
        ]}
        calls = []
        rc = monitor("owner/repo", 123, "token", expected=9, interval=0,
                     cancel_on_failure=True,
                     cancel=lambda url, token: calls.append((url, token)),
                     fetch=lambda url, token: payload, sleep=lambda n: None,
                     emit=lambda *a, **k: None)
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [("https://api.github.com/repos/owner/repo/actions/runs/123/cancel", "token")])

    def test_monitor_returns_failure_when_any_job_fails(self):
        payload = {"jobs": [
            job("Authenticated AI compute pool controller", "completed", "success"),
            job("workers (pool-worker-1, x86-64)", "completed", "failure"),
        ]}
        rc = monitor("owner/repo", 123, "token", expected=2, interval=0,
                     fetch=lambda url, token: payload, sleep=lambda n: None,
                     emit=lambda *a, **k: None)
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
