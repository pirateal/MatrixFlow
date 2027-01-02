import unittest
import base64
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

    def test_cpu_benchmark(self):
        result = runner_task.execute("matrixflow.cpu_benchmark", {
            "benchmark": "matrix_multiply", "iterations": 1, "size": 4})
        self.assertEqual(result["execution_device"], "CPU")
        self.assertEqual(result["operation_count"], 128)

    def test_ca3d_partition_step_returns_packed_cpu_result(self):
        # A 2x2x2 core surrounded by a zero-valued 4x4x4 halo.
        halo = bytearray(4 * 4 * 4)
        packed = bytearray((len(halo) + 1) // 2)
        payload = {
            "core_shape": [2, 2, 2],
            "halo_fp4_base64": base64.b64encode(packed).decode("ascii"),
        }
        result = runner_task.execute("matrixflow.ca3d.partition_step", payload)
        self.assertEqual(result["core_cells"], 8)
        self.assertEqual(result["execution_device"], "CPU")
        self.assertEqual(base64.b64decode(result["core_fp4_base64"]), b"\\x00" * 4)

    def test_ca3d_worker_rejects_oversized_or_malformed_payload(self):
        with self.assertRaises(ValueError):
            runner_task.execute("matrixflow.ca3d.partition_step", {
                "core_shape": [32, 32, 32], "halo_fp4_base64": ""})
        with self.assertRaises(ValueError):
            runner_task.execute("matrixflow.ca3d.partition_step", {
                "core_shape": [2, 2, 2], "halo_fp4_base64": "not-base64"})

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
