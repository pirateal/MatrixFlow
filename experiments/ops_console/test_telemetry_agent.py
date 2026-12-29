import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("telemetry_agent", Path(__file__).with_name("telemetry_agent.py"))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class TelemetrySanitizationTests(unittest.TestCase):
    def test_whitelists_worker_fields_and_clamps_metrics(self):
        result = MODULE.sanitize({
            "workers": [{"id":"node-a", "arch":"aarch64", "state":"ACTIVE",
                         "cpu":150, "mem":-4, "secret":"do-not-export",
                         "private_ip":"10.0.0.1"}],
            "links_count": 9000, "services_count": 2,
            "handover_state":"PROMOTING", "environment":{"TOKEN":"secret"}
        })
        self.assertEqual(result["workers"][0]["cpu"], 100)
        self.assertEqual(result["workers"][0]["mem"], 0)
        self.assertNotIn("secret", result["workers"][0])
        self.assertNotIn("private_ip", result["workers"][0])
        self.assertNotIn("environment", result)
        self.assertEqual(result["links_count"], 4096)

    def test_rejects_non_object_snapshot(self):
        with self.assertRaises(ValueError):
            MODULE.sanitize([])

    def test_unknown_worker_state_becomes_offline(self):
        result = MODULE.sanitize({"workers":[{"state":"ROOT_ACCESS"}]})
        self.assertEqual(result["workers"][0]["state"], "OFFLINE")

if __name__ == "__main__":
    unittest.main()
