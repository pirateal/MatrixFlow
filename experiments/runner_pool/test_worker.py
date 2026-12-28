import importlib.util
import pathlib
import unittest

WORKER = pathlib.Path(__file__).with_name("worker.py")
SPEC = importlib.util.spec_from_file_location("mhrf_worker", WORKER)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class PacketProtocolTests(unittest.TestCase):
    def test_packet_is_exactly_one_kib_and_valid(self):
        packet = worker.packet("ubuntu-x64", 1, "test-run")
        self.assertEqual(packet["bytes"], 1024)
        self.assertTrue(worker.valid(packet))

    def test_packet_corruption_is_rejected(self):
        packet = worker.packet("ubuntu-x64", 1, "test-run")
        packet["base64"] = packet["base64"][:-4] + "AAAA"
        self.assertFalse(worker.valid(packet))

    def test_sequence_changes_packet(self):
        first = worker.packet("ubuntu-x64", 1, "test-run")
        second = worker.packet("ubuntu-x64", 2, "test-run")
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_comment_parser_reads_worker_state(self):
        import json
        state = {"worker_id": "ubuntu-arm64", "sequence": 7}
        body = "<!-- MHRF_NODE run=1 worker=ubuntu-arm64 -->\n" + json.dumps(state)
        self.assertEqual(worker.parse(body), state)

    def test_unrelated_comment_is_ignored(self):
        self.assertIsNone(worker.parse("ordinary issue discussion"))


if __name__ == "__main__":
    unittest.main()
