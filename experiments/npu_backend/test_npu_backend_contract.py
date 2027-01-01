import unittest

from npu_backend_contract import (
    BackendCapabilities,
    GraphNode,
    matrixflow_reference_capabilities,
    plan_graph,
)


class NpuBackendContractTests(unittest.TestCase):
    def setUp(self):
        self.cpu = matrixflow_reference_capabilities()
        self.htp = BackendCapabilities(
            backend_id="qualcomm-htp-candidate",
            operations=frozenset({"tensor.matmul", "tensor.relu"}),
            dtypes=frozenset({"i8"}),
            max_rank=4,
            max_elements=1 << 20,
        )

    def test_supported_dense_int8_matmul_can_be_delegated(self):
        nodes = [GraphNode("gemm0", "tensor.matmul", "i8", (128, 128))]
        plan = plan_graph(nodes, self.cpu, [self.htp])
        self.assertEqual(plan[0].backend_id, "qualcomm-htp-candidate")

    def test_fp4_logic_stays_on_cpu_without_explicit_custom_op(self):
        nodes = [GraphNode("gate0", "matrixflow.fp4.lut2", "u4_logic", (4096,))]
        plan = plan_graph(nodes, self.cpu, [self.htp])
        self.assertEqual(plan[0].backend_id, "matrixflow-cpu-reference")

    def test_custom_fp4_operator_only_delegates_when_advertised(self):
        custom_htp = BackendCapabilities(
            backend_id="qualcomm-htp-custom-op",
            operations=frozenset({"matrixflow.fp4.lut2"}),
            dtypes=frozenset({"u4_logic"}),
            custom_operations=frozenset({"matrixflow.fp4.lut2"}),
            max_rank=2,
            max_elements=65536,
        )
        nodes = [GraphNode("gate0", "matrixflow.fp4.lut2", "u4_logic", (4096,))]
        plan = plan_graph(nodes, self.cpu, [custom_htp])
        self.assertEqual(plan[0].backend_id, "qualcomm-htp-custom-op")

    def test_custom_operation_without_registration_is_not_delegated(self):
        unregistered = BackendCapabilities(
            backend_id="htp-without-mf4-op",
            operations=frozenset({"matrixflow.fp4.lut2"}),
            dtypes=frozenset({"u4_logic"}),
            max_rank=2,
            max_elements=65536,
        )
        nodes = [GraphNode("gate0", "matrixflow.fp4.lut2", "u4_logic", (4096,))]
        plan = plan_graph(nodes, self.cpu, [unregistered])
        self.assertEqual(plan[0].backend_id, "matrixflow-cpu-reference")

    def test_dtype_and_shape_mismatch_fall_back_to_cpu(self):
        nodes = [
            GraphNode("float_gemm", "tensor.matmul", "f32", (64, 64)),
            GraphNode("oversized_gemm", "tensor.matmul", "i8", (2048, 2048)),
        ]
        plan = plan_graph(nodes, self.cpu, [self.htp])
        self.assertEqual(
            [item.backend_id for item in plan],
            ["matrixflow-cpu-reference", "matrixflow-cpu-reference"],
        )

    def test_unknown_operation_is_rejected_instead_of_silently_dropped(self):
        with self.assertRaisesRegex(ValueError, "no backend supports"):
            plan_graph(
                [GraphNode("unknown", "vendor.magic", "i8", (16,))],
                self.cpu,
                [self.htp],
            )

    def test_duplicate_node_ids_are_rejected(self):
        nodes = [
            GraphNode("same", "tensor.add", "i8", (4,)),
            GraphNode("same", "tensor.add", "i8", (4,)),
        ]
        with self.assertRaisesRegex(ValueError, "unique"):
            plan_graph(nodes, self.cpu, [self.htp])


if __name__ == "__main__":
    unittest.main()
