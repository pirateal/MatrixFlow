import json
import unittest

from relay_client import endpoint_from_comment

RUN_ID = "12345"
MARKER = "<!-- MHRF_TUNNEL run=12345 -->"
ENDPOINT = "https://matrixflow-test.trycloudflare.com"


def make_comment(login, state):
    return {
        "user": {"login": login},
        "body": MARKER + "\n" + json.dumps(state),
    }


class RendezvousTrustTests(unittest.TestCase):
    def test_accepts_actions_bot_for_same_run(self):
        state = {"run_id": RUN_ID, "status": "online", "endpoint": ENDPOINT}
        self.assertEqual(
            endpoint_from_comment(make_comment("github-actions[bot]", state), RUN_ID),
            ENDPOINT,
        )

    def test_rejects_public_comment_from_other_user(self):
        state = {"run_id": RUN_ID, "status": "online", "endpoint": ENDPOINT}
        self.assertIsNone(
            endpoint_from_comment(make_comment("untrusted-user", state), RUN_ID)
        )

    def test_rejects_mismatched_run_id(self):
        state = {"run_id": "99999", "status": "online", "endpoint": ENDPOINT}
        self.assertIsNone(
            endpoint_from_comment(make_comment("github-actions[bot]", state), RUN_ID)
        )

    def test_rejects_finished_endpoint(self):
        state = {"run_id": RUN_ID, "status": "finished", "endpoint": ENDPOINT}
        self.assertIsNone(
            endpoint_from_comment(make_comment("github-actions[bot]", state), RUN_ID)
        )

    def test_rejects_arbitrary_or_insecure_hosts(self):
        for endpoint in (
            "http://matrixflow-test.trycloudflare.com",
            "https://attacker.example",
            "https://trycloudflare.com",
            "https://matrixflow-test.trycloudflare.com.evil.example",
            "https://matrixflow-test.trycloudflare.com:444",
            "https://user@matrixflow-test.trycloudflare.com",
        ):
            state = {"run_id": RUN_ID, "status": "online", "endpoint": endpoint}
            self.assertIsNone(
                endpoint_from_comment(make_comment("github-actions[bot]", state), RUN_ID)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
