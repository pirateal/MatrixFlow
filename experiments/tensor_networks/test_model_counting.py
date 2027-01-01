import itertools
import random
import unittest

from model_counting import count_models
from mftn_compiler import evaluate_boolean_circuit


def make_balanced_tree(width):
    if width < 2 or width & (width - 1):
        raise ValueError("balanced tree width must be a power of two")
    inputs = [f"i{i}" for i in range(width)]
    current = list(inputs)
    gates = []
    ops = ["XOR", "AND", "OR", "NAND"]
    gate_number = 0
    while len(current) > 1:
        next_level = []
        for position in range(0, len(current), 2):
            output = f"w{gate_number}"
            gates.append({
                "op": ops[gate_number % len(ops)],
                "inputs": current[position:position + 2],
                "output": output,
            })
            next_level.append(output)
            gate_number += 1
        current = next_level
    return {"inputs": inputs, "outputs": current, "gates": gates}


class ModelCountingTests(unittest.TestCase):
    def scalar_count(self, netlist, output, expected):
        count = 0
        for bits in itertools.product((0, 1), repeat=len(netlist["inputs"])):
            values = dict(zip(netlist["inputs"], bits))
            result = evaluate_boolean_circuit(netlist, values)
            count += result[output] == expected
        return count

    def test_basic_gate_model_counts(self):
        cases = [
            ("XOR", 2, 2),
            ("AND", 1, 3),
            ("OR", 3, 1),
            ("NAND", 3, 1),
        ]
        for op, expected_true, expected_false in cases:
            net = {
                "inputs": ["a", "b"],
                "outputs": ["z"],
                "gates": [{"op": op, "inputs": ["a", "b"], "output": "z"}],
            }
            true_result = count_models(net, "z", expected_value=1)
            false_result = count_models(net, "z", expected_value=0)
            self.assertEqual(true_result.satisfying_assignments, expected_true)
            self.assertEqual(false_result.satisfying_assignments, expected_false)
            self.assertEqual(true_result.total_assignments, 4)
            self.assertEqual(true_result.satisfiable, expected_true > 0)

    def test_multi_output_network_matches_scalar_count(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["z", "q"],
            "gates": [
                {"op": "COPY", "inputs": ["a"], "outputs": ["a0", "a1"]},
                {"op": "COPY", "inputs": ["b"], "outputs": ["b0", "b1"]},
                {"op": "XOR", "inputs": ["a0", "b0"], "output": "x"},
                {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
                {"op": "AND", "inputs": ["x0", "a1"], "output": "z"},
                {"op": "OR", "inputs": ["x1", "b1"], "output": "q"},
            ],
        }
        for output in net["outputs"]:
            for expected in (0, 1):
                got = count_models(net, output, expected_value=expected)
                self.assertEqual(
                    got.satisfying_assignments,
                    self.scalar_count(net, output, expected),
                )

    def test_seeded_generated_circuit_counts(self):
        rng = random.Random(90125)
        ops = ["AND", "OR", "XOR", "NAND"]
        for width in range(2, 7):
            inputs = [f"i{i}" for i in range(width)]
            gates = [{"op": rng.choice(ops), "inputs": inputs[:2], "output": "w0"}]
            previous = "w0"
            for i in range(2, width):
                output = f"w{i-1}"
                gates.append({
                    "op": rng.choice(ops),
                    "inputs": [previous, inputs[i]],
                    "output": output,
                })
                previous = output
            net = {"inputs": inputs, "outputs": [previous], "gates": gates}
            for expected in (0, 1):
                got = count_models(net, previous, expected_value=expected)
                self.assertEqual(
                    got.satisfying_assignments,
                    self.scalar_count(net, previous, expected),
                )

    def test_balanced_tree_counts_match_scalar_enumeration(self):
        for width in (4, 8, 16):
            net = make_balanced_tree(width)
            output = net["outputs"][0]
            for expected in (0, 1):
                got = count_models(net, output, expected_value=expected)
                self.assertEqual(
                    got.satisfying_assignments,
                    self.scalar_count(net, output, expected),
                )
                self.assertLessEqual(got.peak_intermediate_elements, 8)

    def test_invalid_count_request_rejected(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [{"op": "NOT", "inputs": ["a"], "output": "z"}],
        }
        with self.assertRaises(ValueError):
            count_models(net, "missing")
        with self.assertRaises(ValueError):
            count_models(net, "z", expected_value=2)


if __name__ == "__main__":
    unittest.main()
