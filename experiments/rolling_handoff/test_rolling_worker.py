import base64
import importlib.util
import json
import pathlib
import unittest

PATH = pathlib.Path(__file__).with_name("rolling_worker.py")
SPEC = importlib.util.spec_from_file_location("rolling_worker", PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

class RollingHandoffTests(unittest.TestCase):
    def test_checkpoint_is_4k_and_hash_valid(self):
        item = module.make_checkpoint("ubuntu-x64", "run-1", 4)
        self.assertEqual(item["bytes"], 4096)
        self.assertTrue(module.verify_checkpoint(item))

    def test_corrupt_checkpoint_rejected(self):
        item = module.make_checkpoint("ubuntu-arm64", "run-1", 8)
        raw = bytearray(base64.b64decode(item["payload_b64"]))
        raw[0] ^= 1
        item["payload_b64"] = base64.b64encode(raw).decode()
        self.assertFalse(module.verify_checkpoint(item))

    def test_sequence_changes_content(self):
        a = module.make_checkpoint("ubuntu-x64", "run-1", 1)
        b = module.make_checkpoint("ubuntu-x64", "run-1", 2)
        self.assertNotEqual(a["sha256"], b["sha256"])

    def test_comment_parser(self):
        self.assertIsNone(module.parse_comment("ordinary comment"))
        doc = {"session": module.SESSION, "worker_id": "ubuntu-x64", "generation": 1}
        self.assertEqual(module.parse_comment(module.MARKER + "\n" + json.dumps(doc)), doc)

if __name__ == "__main__":
    unittest.main()
