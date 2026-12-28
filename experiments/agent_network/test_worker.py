import unittest

from protocol import TaskRequest
from worker import FakeExecutor, Worker


class WorkerTests(unittest.TestCase):
    def test_successful_fake_execution(self):
        executor = FakeExecutor({"system.inspect": {"cpu_count": 4}})
        worker = Worker("worker-01", executor)
        task = TaskRequest(
            task_id="task-1", capability="system.inspect", payload={},
            permissions=("system.inspect",),
        )
        result = worker.process(task)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["cpu_count"], 4)
        self.assertEqual(executor.calls, ["task-1"])

    def test_unauthorized_task_never_reaches_executor(self):
        executor = FakeExecutor()
        worker = Worker("worker-01", executor)
        task = TaskRequest(
            task_id="task-2", capability="shell.run", payload={},
            permissions=(),
        )
        result = worker.process(task)
        self.assertEqual(result.status, "failed")
        self.assertEqual(executor.calls, [])

    def test_executor_error_becomes_failed_result(self):
        class BrokenExecutor:
            def execute(self, task):
                raise RuntimeError("expected test failure")
        result = Worker("worker-01", BrokenExecutor()).process(TaskRequest(
            task_id="task-3", capability="system.inspect", payload={},
            permissions=("system.inspect",),
        ))
        self.assertEqual(result.status, "failed")
        self.assertIn("expected test failure", result.error)


if __name__ == "__main__":
    unittest.main()
