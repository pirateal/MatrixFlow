import importlib.util
import unittest
from pathlib import Path

MODULE = Path(__file__).with_name("service_qualifier.py")
SPEC = importlib.util.spec_from_file_location("service_qualifier", MODULE)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

class ServiceProfileTests(unittest.TestCase):
    def test_exactly_eight_profiles(self):
        self.assertEqual(len(MOD.PROFILES), 8)

    def test_all_service_families_present(self):
        kinds = {v["kind"] for v in MOD.PROFILES.values()}
        self.assertTrue({"llm", "agent-llm", "speech-to-text", "text-to-speech",
                         "image-understanding", "image-generation"}.issubset(kinds))

    def test_architecture_split_matches_workflow_roster(self):
        self.assertEqual(set(MOD.PROFILES), {
            "llm-qwen", "llm-gemma", "llm-code", "stt", "tts", "vision", "image", "agent"
        })

    def test_no_profile_contains_remote_endpoint_or_secret(self):
        for profile in MOD.PROFILES.values():
            self.assertNotIn("url", profile)
            self.assertNotIn("api_key", profile)
            self.assertNotIn("token", profile)

if __name__ == "__main__":
    unittest.main()
