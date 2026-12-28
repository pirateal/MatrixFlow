import unittest

from protocol import ProtocolError, TaskRequest, TaskResult


class ProtocolTests(unittest.TestCase):
    def test_round_trip(self):
        task = TaskRequest(
            task_id="task-001",
            capability="system.inspect",
            payload={"scope": "cpu"},
            permissions=("system.inspect",),
        )
        self.assertEqual(TaskRequest.from_dict(task.to_dict()), task)

    def test_rejects_unknown_protocol(self):
        with self.assertRaises(ProtocolError):
            TaskRequest.from_dict({
                "task_id": "task-1", "capability": "system.inspect",
                "payload": {}, "permissions": ["system.inspect"],
                "protocol_version": 99,
            })

    def test_rejects_unknown_fields(self):
        with self.assertRaises(ProtocolError):
            TaskRequest.from_dict({
                "task_id": "task-1", "capability": "system.inspect",
                "payload": {}, "permissions": ["system.inspect"], "run_as_root": True,
            })

    def test_rejects_oversized_payload(self):
        with self.assertRaises(ProtocolError):
            TaskRequest(
                task_id="task-1", capability="system.inspect",
                payload={"data": "x" * 70000}, permissions=("system.inspect",),
            ).validate()

    def test_result_rejects_invalid_status(self):
        with self.assertRaises(ProtocolError):
            TaskResult("task-1", "worker-1", "running").validate()


if __name__ == "__main__":
    unittest.main()
