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


class BoundedTaskProtocolTests(unittest.TestCase):
    def make_task(self, **changes):
        from datetime import datetime, timedelta, timezone
        task = {
            "task_id": "unit-test-001",
            "session_id": "matrixflow-hosted-pool-v1",
            "target_worker": "ubuntu-arm64",
            "task_type": "runner_protocol_tests",
            "expires_utc": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            "max_runtime_seconds": 30,
        }
        task.update(changes)
        return "<!-- MHRF_TASK -->\n" + __import__("json").dumps(task)

    def test_owner_task_is_accepted_for_exact_worker(self):
        task = worker.parse_task(self.make_task(), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-arm64")
        self.assertEqual(task["task_type"], "runner_protocol_tests")

    def test_untrusted_author_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(), "someone-else", "matrixflow-hosted-pool-v1", "ubuntu-arm64"))

    def test_task_for_other_worker_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-x64"))

    def test_unknown_task_type_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(task_type="run_shell"), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-arm64"))

    def test_expired_task_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(expires_utc="2000-01-01T00:00:00+00:00"), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-arm64"))

    def test_runtime_over_limit_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(max_runtime_seconds=121), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-arm64"))

    def test_extra_command_field_is_rejected(self):
        self.assertIsNone(worker.parse_task(self.make_task(command="rm -rf /"), "pirateal", "matrixflow-hosted-pool-v1", "ubuntu-arm64"))

    def test_task_result_is_idempotently_detected(self):
        import json
        result = {"task_id": "unit-test-001", "worker_id": "ubuntu-arm64"}
        comments = [{"body": "<!-- MHRF_TASK_RESULT -->\\n" + json.dumps(result)}]
        self.assertTrue(worker.task_already_reported(comments, "unit-test-001", "ubuntu-arm64"))
        self.assertFalse(worker.task_already_reported(comments, "another-task", "ubuntu-arm64"))


if __name__ == "__main__":
    unittest.main()
