#!/usr/bin/env python3
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import dynamic_dns
import dynamic_dns_agent as agent


class DynamicDnsAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name) / "state" / "ddns.json"

    def test_requires_two_stable_observations_before_write(self):
        update = Mock(return_value=dynamic_dns.UpdateResult(
            "desec", "node.example.org", "A", "8.8.8.8",
            "updated", True, "ok"))
        first = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "8.8.8.8",
            update_fn=update, now=lambda: 1000)
        self.assertEqual(first["status"], "debouncing")
        update.assert_not_called()
        second = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "8.8.8.8",
            update_fn=update, now=lambda: 1010)
        self.assertEqual(second["status"], "updated")
        update.assert_called_once_with("desec", "node.example.org", "8.8.8.8")
        stored = json.loads(self.state.read_text())
        self.assertEqual(stored["last_successful_ip"], "8.8.8.8")
        self.assertIsNone(stored["candidate_ip"])
        self.assertEqual(os.stat(self.state).st_mode & 0o777, 0o600)

    def test_same_ip_does_not_rewrite_provider_record(self):
        self.state.parent.mkdir(parents=True)
        self.state.write_text(json.dumps({
            "schema": 1, "provider": "desec", "hostname": "node.example.org",
            "ip_version": 4, "last_successful_ip": "8.8.8.8",
            "last_update_at": 1000, "last_attempt_at": 1000,
            "candidate_ip": None, "candidate_observations": 0,
            "last_observation_at": 1000, "status": "updated", "last_error": None,
        }))
        update = Mock()
        result = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "8.8.8.8",
            update_fn=update, now=lambda: 2000)
        self.assertEqual(result["status"], "stable")
        update.assert_not_called()

    def test_changed_ip_requires_debounce_and_then_updates(self):
        self.state.parent.mkdir(parents=True)
        self.state.write_text(json.dumps({
            "schema": 1, "provider": "desec", "hostname": "node.example.org",
            "ip_version": 4, "last_successful_ip": "8.8.8.8",
            "last_update_at": 1000, "last_attempt_at": 1000,
            "candidate_ip": None, "candidate_observations": 0,
            "last_observation_at": 1000, "status": "updated", "last_error": None,
        }))
        update = Mock(return_value=dynamic_dns.UpdateResult(
            "desec", "node.example.org", "A", "1.1.1.1",
            "updated", True, "ok"))
        first = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "1.1.1.1",
            update_fn=update, now=lambda: 2000)
        self.assertEqual(first["status"], "debouncing")
        update.assert_not_called()
        second = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "1.1.1.1",
            update_fn=update, now=lambda: 2010)
        self.assertEqual(second["status"], "updated")
        update.assert_called_once()

    def test_rate_limit_prevents_flapping_updates(self):
        self.state.parent.mkdir(parents=True)
        self.state.write_text(json.dumps({
            "schema": 1, "provider": "desec", "hostname": "node.example.org",
            "ip_version": 4, "last_successful_ip": "8.8.8.8",
            "last_update_at": 1000, "last_attempt_at": 1950,
            "candidate_ip": "1.1.1.1", "candidate_observations": 1,
            "last_observation_at": 1950, "status": "error", "last_error": "DDNSError",
        }))
        update = Mock()
        result = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, detect=lambda version: "1.1.1.1",
            update_fn=update, now=lambda: 2000, min_update_interval=120)
        self.assertEqual(result["status"], "rate_limited")
        update.assert_not_called()

    def test_provider_failure_is_recorded_without_credentials(self):
        self.state.parent.mkdir(parents=True)
        self.state.write_text(json.dumps({
            "schema": 1, "provider": "desec", "hostname": "node.example.org",
            "ip_version": 4, "last_successful_ip": "8.8.8.8",
            "last_update_at": 1000, "last_attempt_at": 1000,
            "candidate_ip": "1.1.1.1", "candidate_observations": 1,
            "last_observation_at": 1000, "status": "debouncing", "last_error": None,
        }))
        def fail(*args):
            raise dynamic_dns.DDNSError("token=secret should not be written")
        with self.assertRaisesRegex(agent.AgentError, "DDNSError"):
            agent.observe_once(
                provider="desec", hostname="node.example.org", version=4,
                state_file=self.state, detect=lambda version: "1.1.1.1",
                update_fn=fail, now=lambda: 2000)
        stored_text = self.state.read_text()
        stored = json.loads(stored_text)
        self.assertEqual(stored["status"], "error")
        self.assertEqual(stored["last_error"], "DDNSError")
        self.assertNotIn("secret", stored_text)

    def test_dry_run_never_calls_update(self):
        update = Mock()
        result = agent.observe_once(
            provider="desec", hostname="node.example.org", version=4,
            state_file=self.state, confirm_observations=1,
            detect=lambda version: "8.8.8.8", update_fn=update,
            now=lambda: 1000, dry_run=True)
        self.assertEqual(result["status"], "dry_run_ready")
        update.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_state_file_cannot_be_reused_for_other_hostname(self):
        self.state.parent.mkdir(parents=True)
        self.state.write_text(json.dumps({
            "schema": 1, "provider": "desec", "hostname": "other.example.org",
            "ip_version": 4, "last_successful_ip": None,
        }))
        with self.assertRaisesRegex(agent.AgentError, "different provider/hostname"):
            agent.observe_once(
                provider="desec", hostname="node.example.org", version=4,
                state_file=self.state, detect=lambda version: "8.8.8.8",
                now=lambda: 1000)

    def test_invalid_or_private_ip_fails_before_update(self):
        update = Mock()
        with self.assertRaises(dynamic_dns.DDNSError):
            agent.observe_once(
                provider="desec", hostname="node.example.org", version=4,
                state_file=self.state, detect=lambda version: "192.168.1.2",
                update_fn=update, now=lambda: 1000)
        update.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
