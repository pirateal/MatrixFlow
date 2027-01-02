import unittest
import runner_task


class RunnerTaskTests(unittest.TestCase):
    def test_all_fp4_boolean_descriptors(self):
        result = runner_task.fp4_truth_table()
        self.assertEqual(result["descriptors_checked"], 16)
        self.assertEqual(result["total_truth_values_checked"], 64)
        self.assertTrue(result["exact"])

    def test_health_check_is_cpu_only(self):
        result = runner_task.execute("matrixflow.health_check", {})
        self.assertTrue(result["ok"])
        self.assertEqual(result["execution_device"], "CPU")
        self.assertGreaterEqual(result["logical_cpus"], 1)
        self.assertIn("cpu_model", result)
        self.assertIn("memory_total_bytes", result)
        self.assertIn("cache_bytes_by_level", result)
        self.assertIn("cpu_features", result)

    def test_cpu_benchmark(self):
        result = runner_task.execute("matrixflow.cpu_benchmark", {
            "benchmark": "matrix_multiply", "iterations": 1, "size": 4})
        self.assertEqual(result["execution_device"], "CPU")
        self.assertEqual(result["operation_count"], 128)

    def test_unknown_task_rejected(self):
        with self.assertRaises(ValueError):
            runner_task.execute("shell.exec", {"command": "id"})

    def test_payload_limits_are_enforced_inside_runner(self):
        with self.assertRaises(ValueError):
            runner_task.execute("matrixflow.health_check", {"command": "id"})
        with self.assertRaises(ValueError):
            runner_task.execute("matrixflow.cpu_benchmark", {
                "benchmark": "matrix_multiply", "iterations": 4, "size": 32})
        with self.assertRaises(ValueError):
            runner_task.execute("matrixflow.cpu_benchmark", {
                "benchmark": "matrix_multiply", "iterations": 1, "size": 10000})


if __name__ == "__main__":
    unittest.main()
