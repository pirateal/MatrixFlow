"""Tests for cross-runner BBS credential scoping."""
import unittest

from bbs_ci_credentials import ci_token


class CICredentialTests(unittest.TestCase):
    def test_same_run_commit_and_identity_is_deterministic(self):
        self.assertEqual(ci_token("100", "abc", "AGENT-01"),
                         ci_token("100", "abc", "AGENT-01"))

    def test_tokens_are_separated_by_identity(self):
        self.assertNotEqual(ci_token("100", "abc", "AGENT-01"),
                            ci_token("100", "abc", "AGENT-02"))

    def test_tokens_are_separated_by_workflow_run(self):
        self.assertNotEqual(ci_token("100", "abc", "AGENT-01"),
                            ci_token("101", "abc", "AGENT-01"))

    def test_tokens_are_separated_by_commit(self):
        self.assertNotEqual(ci_token("100", "abc", "AGENT-01"),
                            ci_token("100", "def", "AGENT-01"))


if __name__ == "__main__":
    unittest.main()
