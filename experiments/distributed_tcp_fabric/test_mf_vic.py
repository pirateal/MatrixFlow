import unittest

from mf_vic import CircuitError, CircuitNode, VirtualCircuit


class VirtualCircuitTests(unittest.TestCase):
    def test_fp4_transform_and_fanout(self):
        circuit = VirtualCircuit([
            CircuitNode("source", "input"),
            CircuitNode("logic", "fp4_transform", ("source",),
                        {"node_count": 5, "worker_id": 2, "sequence": 7}),
            CircuitNode("wire_a", "identity", ("logic",)),
            CircuitNode("wire_b", "identity", ("logic",)),
            CircuitNode("combined", "xor", ("wire_a", "wire_b")),
        ])
        result = circuit.execute({"source": bytes([0x12, 0x34, 0x50])})
        self.assertEqual(result["wire_a"], result["wire_b"])
        self.assertEqual(result["combined"], bytes(3))

    def test_round_trip_spec(self):
        original = VirtualCircuit([
            CircuitNode("in", "input"),
            CircuitNode("out", "identity", ("in",)),
        ])
        rebuilt = VirtualCircuit.from_dict(original.to_dict())
        self.assertEqual(rebuilt.execute({"in": b"matrixflow"})["out"], b"matrixflow")

    def test_unknown_input_rejected(self):
        with self.assertRaises(CircuitError):
            VirtualCircuit([CircuitNode("x", "identity", ("missing",))])

    def test_cycle_rejected(self):
        with self.assertRaises(CircuitError):
            VirtualCircuit([
                CircuitNode("a", "identity", ("b",)),
                CircuitNode("b", "identity", ("a",)),
            ])

    def test_xor_length_mismatch_rejected(self):
        circuit = VirtualCircuit([
            CircuitNode("a", "input"), CircuitNode("b", "input"),
            CircuitNode("x", "xor", ("a", "b")),
        ])
        with self.assertRaises(CircuitError):
            circuit.execute({"a": b"one", "b": b"two!"})

    def test_fp4_length_mismatch_rejected(self):
        circuit = VirtualCircuit([
            CircuitNode("in", "input"),
            CircuitNode("fp4", "fp4_transform", ("in",), {"node_count": 8}),
        ])
        with self.assertRaises(CircuitError):
            circuit.execute({"in": b"x"})


if __name__ == "__main__":
    unittest.main()
