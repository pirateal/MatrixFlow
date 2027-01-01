import itertools
import unittest

from graph_inference import count_boolean_network_models
from graph_marginals import count_boolean_network_output_distribution
from mftn_compiler import evaluate_boolean_circuit


def multi_output_netlist():
    return {
        "inputs": ["a", "b", "c", "unused"],
        "outputs": ["z", "q"],
        "gates": [
            {"op": "COPY", "inputs": ["a"], "outputs": ["a0", "a1"]},
            {"op": "COPY", "inputs": ["c"], "outputs": ["c0", "c1"]},
            {"op": "XOR", "inputs": ["a0", "b"], "output": "x"},
            {"op": "AND", "inputs": ["a1", "c0"], "output": "y"},
            {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
            {"op": "OR", "inputs": ["x0", "y"], "output": "z"},
            {"op": "XOR", "inputs": ["x1", "c1"], "output": "q"},
        ],
    }


class JointOutputDistributionTests(unittest.TestCase):
    def test_joint_distribution_matches_independent_exhaustive_oracle(self):
        net = multi_output_netlist()
        expected = {(z, q): 0 for z in (0, 1) for q in (0, 1)}
        for bits in itertools.product((0, 1), repeat=len(net["inputs"])):
            result = evaluate_boolean_circuit(net, dict(zip(net["inputs"], bits)))
            expected[(result["z"], result["q"])] += 1

        got = count_boolean_network_output_distribution(net)
        self.assertEqual(got.output_names, ("z", "q"))
        self.assertEqual(dict(got.counts), expected)
        self.assertEqual(got.total_models, 1 << len(net["inputs"]))

    def test_joint_distribution_matches_repeated_conditioned_inference(self):
        net = multi_output_netlist()
        joint = count_boolean_network_output_distribution(net)
        for assignment, count in joint.counts.items():
            conditioned = count_boolean_network_models(
                net, dict(zip(joint.output_names, assignment))
            )
            self.assertEqual(conditioned.count, count)

    def test_output_order_is_preserved(self):
        net = multi_output_netlist()
        net["outputs"] = ["q", "z"]
        got = count_boolean_network_output_distribution(net)
        self.assertEqual(got.output_names, ("q", "z"))
        for assignment, count in got.counts.items():
            expected = count_boolean_network_models(
                net, dict(zip(got.output_names, assignment))
            ).count
            self.assertEqual(count, expected)

    def test_unconstrained_inputs_multiply_every_bin(self):
        net = {
            "inputs": ["a", "b", "unused"],
            "outputs": ["z"],
            "gates": [{"op": "XOR", "inputs": ["a", "b"], "output": "z"}],
        }
        got = count_boolean_network_output_distribution(net)
        self.assertEqual(dict(got.counts), {(0,): 4, (1,): 4})

    def test_memory_guard_covers_joint_output_table(self):
        net = {
            "inputs": ["a", "b", "c"],
            "outputs": ["x", "y", "z"],
            "gates": [
                {"op": "NOT", "inputs": ["a"], "output": "x"},
                {"op": "NOT", "inputs": ["b"], "output": "y"},
                {"op": "NOT", "inputs": ["c"], "output": "z"},
            ],
        }
        with self.assertRaises(MemoryError):
            count_boolean_network_output_distribution(net, max_intermediate_elements=4)


if __name__ == "__main__":
    unittest.main()
