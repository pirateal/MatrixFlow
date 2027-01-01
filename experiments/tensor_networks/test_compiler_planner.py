import unittest
import random

import numpy as np

from mftn import Tensor, contract_all
from mftn_compiler import compile_boolean_circuit, evaluate_boolean_circuit
from contraction_planner import execute_plan, greedy_plan, optimal_plan


class PlannerTests(unittest.TestCase):
    def test_planned_execution_matches_sequential(self):
        # Three matrices form a chain. Greedy plan must preserve exact product.
        a = Tensor(np.array([[1, 2], [3, 4]]), ("i", "j"))
        b = Tensor(np.array([[2, 0], [1, 2]]), ("j", "k"))
        c = Tensor(np.array([[1, 3], [2, 1]]), ("k", "l"))
        tensors = [a, b, c]
        plan = greedy_plan(tensors)
        got = execute_plan(tensors, plan)
        expected = contract_all(tensors)
        # A valid contraction order may permute open legs. Align by index name
        # before comparing the represented tensor, rather than requiring the
        # planner to reproduce the sequential evaluator's incidental axis order.
        permutation = [got.indices.index(name) for name in expected.indices]
        aligned = np.transpose(got.data, axes=permutation)
        np.testing.assert_array_equal(aligned, expected.data)
        self.assertEqual(set(got.indices), set(expected.indices))
        self.assertGreaterEqual(plan.peak_intermediate_elements, 4)
        self.assertGreater(plan.estimated_multiply_adds, 0)

    def test_exact_plan_is_no_worse_than_greedy(self):
        tensors = [
            Tensor(np.ones((2, 32)), ("a", "x")),
            Tensor(np.ones((32, 2)), ("x", "b")),
            Tensor(np.ones((2, 2)), ("b", "c")),
            Tensor(np.ones((2, 16)), ("c", "d")),
        ]
        greedy = greedy_plan(tensors)
        exact = optimal_plan(tensors)
        self.assertLessEqual(
            exact.peak_intermediate_elements, greedy.peak_intermediate_elements
        )
        self.assertLessEqual(
            exact.estimated_multiply_adds, greedy.estimated_multiply_adds
        )
        got = execute_plan(tensors, exact)
        expected = contract_all(tensors)
        permutation = [got.indices.index(name) for name in expected.indices]
        np.testing.assert_array_equal(
            np.transpose(got.data, axes=permutation), expected.data
        )

    def test_greedy_defers_disconnected_outer_products(self):
        tensors = [
            Tensor(np.ones((64, 64)), ("a", "b")),
            Tensor(np.ones((64, 64)), ("b", "c")),
            Tensor(np.ones((2, 2)), ("x", "y")),
            Tensor(np.ones((2, 2)), ("u", "v")),
        ]
        plan = greedy_plan(tensors)
        # The first operation should contract the connected large pair, not
        # form a small but unnecessary outer product of the disconnected pair.
        self.assertEqual(plan.steps[0].shared_indices, ("b",))

    def test_planners_reject_implicit_hyperedges(self):
        tensors = [
            Tensor(np.ones((2,)), ("shared",)),
            Tensor(np.ones((2,)), ("shared",)),
            Tensor(np.ones((2,)), ("shared",)),
        ]
        with self.assertRaisesRegex(ValueError, "explicit COPY/spider"):
            greedy_plan(tensors)
        with self.assertRaisesRegex(ValueError, "explicit COPY/spider"):
            optimal_plan(tensors)

    def test_exact_plan_matches_exhaustive_sequence_oracle(self):
        # Differentially validate the subset-DP objective against every
        # pairwise contraction sequence for several small deterministic graphs.
        from contraction_planner import TensorSpec, _merge_spec, _result_shape

        def brute(specs):
            if len(specs) == 1:
                return (specs[0].size, 0)
            best = None
            initial_peak = max(spec.size for spec in specs)
            for i in range(len(specs)):
                for j in range(i + 1, len(specs)):
                    _, size, work = _result_shape(specs[i], specs[j])
                    merged = _merge_spec(specs[i], specs[j])
                    rest = [s for k, s in enumerate(specs) if k not in (i, j)]
                    rest.append(merged)
                    tail_peak, tail_work = brute(rest)
                    score = (max(initial_peak, size, tail_peak), work + tail_work)
                    if best is None or score < best:
                        best = score
            return best

        families = [
            [("a", "x"), ("x", "b"), ("b", "c"), ("c", "d")],
            [("a", "x"), ("b", "x"), ("b", "y"), ("c", "y")],
            [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")],
        ]
        shapes = [
            [(2, 16), (16, 2), (2, 8), (8, 2)],
            [(2, 32), (2, 32), (2, 16), (2, 16)],
            [(2, 8), (8, 4), (4, 16), (16, 2)],
        ]
        for indices, dimensions in zip(families, shapes):
            tensors = [
                Tensor(np.ones(shape), index_names)
                for index_names, shape in zip(indices, dimensions)
            ]
            exact = optimal_plan(tensors)
            oracle = brute([
                TensorSpec(t.indices, tuple(t.data.shape)) for t in tensors
            ])
            self.assertEqual(
                (exact.peak_intermediate_elements, exact.estimated_multiply_adds),
                oracle,
            )
            result = execute_plan(tensors, exact)
            # The ring family is fully closed (a scalar); the chain and
            # branched family retain their two degree-one boundary legs.
            occurrences = {}
            for tensor in tensors:
                for name in tensor.indices:
                    occurrences[name] = occurrences.get(name, 0) + 1
            expected_open = {name for name, count in occurrences.items() if count == 1}
            self.assertEqual(set(result.indices), expected_open)

    def test_exact_plan_bounds_search_size(self):
        tensors = [Tensor(np.ones((2, 2)), (f"x{i}", f"x{i+1}")) for i in range(8)]
        with self.assertRaises(ValueError):
            optimal_plan(tensors, max_tensors=7)

    def test_greedy_plan_rejects_empty(self):
        with self.assertRaises(ValueError):
            greedy_plan([])


class CompilerTests(unittest.TestCase):
    def test_xor_then_not_network(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "NOT", "inputs": ["x"], "output": "z"},
            ],
        }
        tensors = compile_boolean_circuit(net)
        result = contract_all(tensors)
        self.assertEqual(set(result.indices), {"a", "b", "z"})
        for a in (0, 1):
            for b in (0, 1):
                self.assertEqual(int(result.data[a, b, 1 ^ (a ^ b)]), 1)
                self.assertEqual(int(result.data[a, b, a ^ b]), 0)

    def test_explicit_copy_supports_fanout(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
                {"op": "AND", "inputs": ["x0", "x1"], "output": "z"},
            ],
        }
        tensors = compile_boolean_circuit(net)
        result = contract_all(tensors)
        self.assertEqual(set(result.indices), {"a", "b", "z"})
        for a in (0, 1):
            for b in (0, 1):
                expected = a ^ b
                self.assertEqual(int(result.data[a, b, expected]), 1)
                self.assertEqual(int(result.data[a, b, 1 ^ expected]), 0)

    def test_tensor_network_matches_independent_scalar_evaluator(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["z", "q"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
                {"op": "AND", "inputs": ["x0", "a"], "output": "z"},
                {"op": "OR", "inputs": ["x1", "b"], "output": "q"},
            ],
        }
        # Each primary input is consumed twice, so make the fan-out explicit.
        net["gates"] = [
            {"op": "COPY", "inputs": ["a"], "outputs": ["a0", "a1"]},
            {"op": "COPY", "inputs": ["b"], "outputs": ["b0", "b1"]},
            {"op": "XOR", "inputs": ["a0", "b0"], "output": "x"},
            {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
            {"op": "AND", "inputs": ["x0", "a1"], "output": "z"},
            {"op": "OR", "inputs": ["x1", "b1"], "output": "q"},
        ]
        tensors = compile_boolean_circuit(net)
        result = contract_all(tensors)
        self.assertEqual(set(result.indices), {"a", "b", "z", "q"})
        for a in (0, 1):
            for b in (0, 1):
                reference = evaluate_boolean_circuit(net, {"a": a, "b": b})
                for z in (0, 1):
                    for q in (0, 1):
                        expected = int(reference == {"z": z, "q": q})
                        self.assertEqual(int(result.data[a, b, z, q]), expected)

    def test_copy_requires_two_distinct_outputs(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [
                {"op": "COPY", "inputs": ["a"], "outputs": ["z", "z"]}
            ],
        }
        with self.assertRaises(ValueError):
            compile_boolean_circuit(net)

    def test_seeded_generated_circuits_match_scalar_reference(self):
        rng = random.Random(20270101)
        ops = ["AND", "OR", "XOR", "NAND"]
        for width in range(2, 7):
            inputs = [f"i{n}" for n in range(width)]
            gates = [{"op": rng.choice(ops), "inputs": inputs[:2], "output": "w0"}]
            previous = "w0"
            for n in range(2, width):
                output = f"w{n-1}"
                gates.append({
                    "op": rng.choice(ops),
                    "inputs": [previous, inputs[n]],
                    "output": output,
                })
                previous = output
            net = {"inputs": inputs, "outputs": [previous], "gates": gates}
            tensor = contract_all(compile_boolean_circuit(net))
            for bits in __import__("itertools").product((0, 1), repeat=width):
                values = dict(zip(inputs, bits))
                expected = evaluate_boolean_circuit(net, values)[previous]
                self.assertEqual(int(tensor.data[bits + (expected,)]), 1)
                self.assertEqual(int(tensor.data[bits + (1 ^ expected,)]), 0)

    def test_output_cannot_also_be_consumed_without_copy(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["x", "z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "NOT", "inputs": ["x"], "output": "z"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "insert COPY"):
            compile_boolean_circuit(net)

    def test_fanout_without_copy_rejected(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["x", "y"],
            "gates": [
                {"op": "NOT", "inputs": ["a"], "output": "x"},
                {"op": "AND", "inputs": ["a", "b"], "output": "y"},
            ],
        }
        with self.assertRaises(ValueError):
            compile_boolean_circuit(net)

    def test_undefined_wire_rejected(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [{"op": "NOT", "inputs": ["missing"], "output": "z"}],
        }
        with self.assertRaises(ValueError):
            compile_boolean_circuit(net)

    def test_multiple_driver_rejected(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [
                {"op": "NOT", "inputs": ["a"], "output": "z"},
                {"op": "NOT", "inputs": ["a"], "output": "z"},
            ],
        }
        with self.assertRaises(ValueError):
            compile_boolean_circuit(net)


if __name__ == "__main__":
    unittest.main()
