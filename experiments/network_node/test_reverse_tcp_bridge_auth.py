import unittest
from unittest.mock import patch

from reverse_tcp_bridge import verify_worker_github_token


REPO="pirateal/MatrixFlow"
RUN_ID=52932200383
BRANCH="matrixflow-ai-compute-worker-v1"
HEAD_SHA="63bbfd1546d83e94c7175292e8a521ac5defb796"
WORKER="pool-worker-1"
TOKEN="short-lived-worker-token-" + ("x" * 48)


class WorkerJobIdentityTests(unittest.TestCase):
    def _run_api(self, job_name):
        def fake(method, url, token, payload=None):
            self.assertEqual(method,"GET")
            self.assertEqual(token,TOKEN)
            if url.endswith(f"/actions/runs/{RUN_ID}"):
                return {
                    "id":RUN_ID,
                    "repository":{"full_name":REPO},
                    "head_branch":BRANCH,
                    "head_sha":HEAD_SHA,
                }
            if url.endswith(f"/actions/runs/{RUN_ID}/jobs?per_page=100"):
                return {"jobs":[{"name":job_name,"status":"in_progress"}]}
            raise AssertionError("unexpected GitHub API URL: "+url)
        return fake

    def test_current_hardware_pool_worker_job_label(self):
        with patch("reverse_tcp_bridge.github_api",
                   side_effect=self._run_api("workers (pool-worker-1, ubuntu-24.04)")):
            verify_worker_github_token(TOKEN,REPO,RUN_ID,WORKER,BRANCH,HEAD_SHA)

    def test_previous_ai_compute_job_label_for_inflight_recovery(self):
        with patch("reverse_tcp_bridge.github_api",
                   side_effect=self._run_api("AI compute node pool-worker-1 (x86-64)")):
            verify_worker_github_token(TOKEN,REPO,RUN_ID,WORKER,BRANCH,HEAD_SHA)

    def test_wrong_worker_id_is_rejected(self):
        with patch("reverse_tcp_bridge.github_api",
                   side_effect=self._run_api("AI compute node pool-worker-2 (x86-64)")):
            with self.assertRaises(PermissionError):
                verify_worker_github_token(TOKEN,REPO,RUN_ID,WORKER,BRANCH,HEAD_SHA)

    def test_completed_job_is_rejected(self):
        def fake(method,url,token,payload=None):
            if url.endswith(f"/actions/runs/{RUN_ID}"):
                return {"id":RUN_ID,"repository":{"full_name":REPO},
                        "head_branch":BRANCH,"head_sha":HEAD_SHA}
            return {"jobs":[{"name":"AI compute node pool-worker-1 (x86-64)",
                             "status":"completed"}]}
        with patch("reverse_tcp_bridge.github_api",side_effect=fake):
            with self.assertRaises(PermissionError):
                verify_worker_github_token(TOKEN,REPO,RUN_ID,WORKER,BRANCH,HEAD_SHA)


if __name__=="__main__":
    unittest.main()
