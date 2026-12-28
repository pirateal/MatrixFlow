import unittest

from protocol import TaskRequest
from system_inspect import SystemInspectExecutor
from worker import Worker


class SystemInspectTests(unittest.TestCase):
    def task(self, scope="cpu", capability="system.inspect", permissions=("system.inspect",)):
        return TaskRequest(
            task_id="inspect-01", capability=capability, payload={"scope": scope},
            permissions=permissions,
        )

    def test_cpu_inspection_returns_bounded_metadata(self):
        result = Worker("worker-cpu-01", SystemInspectExecutor()).process(self.task())
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["scope"], "cpu")
        self.assertIn("logical_cpu_count", result.output)
        self.assertIn("platform", result.output)
        self.assertNotIn("processes", result.output)
        self.assertNotIn("environment", result.output)

    def test_runtime_scope_returns_python_metadata(self):
        result = Worker("worker-cpu-01", SystemInspectExecutor()).process(self.task("runtime"))
        self.assertEqual(result.status, "success")
        self.assertIn("python_version", result.output)

    def test_rejects_unsupported_scope(self):
        result = Worker("worker-cpu-01", SystemInspectExecutor()).process(self.task("filesystem"))
        self.assertEqual(result.status, "failed")

    def test_policy_blocks_missing_grant(self):
        result = Worker("worker-cpu-01", SystemInspectExecutor()).process(
            self.task(permissions=())
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("not granted", result.error)

    def test_executor_rejects_other_capability(self):
        task = TaskRequest(
            task_id="inspect-02", capability="project.read", payload={},
            permissions=("project.read",),
        )
        with self.assertRaises(ValueError):
            SystemInspectExecutor().execute(task)


if __name__ == "__main__":
    unittest.main()
