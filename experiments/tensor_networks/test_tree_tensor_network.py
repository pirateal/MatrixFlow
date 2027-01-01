import itertools
import random
import unittest

from tree_tensor_network import compile_boolean_tree, count_tree_models, evaluate_tree


def balanced_netlist(width, seed=7):
    rng = random.Random(seed)
    wires = [f"i{i}" for i in range(width)]
    gates = []
    level = list(wires)
    serial = 0
    ops = ["AND", "OR", "XOR", "NAND"]
    while len(level) > 1:
        next_level = []
        for pos in range(0, len(level), 2):
            if pos + 1 == len(level):
                next_level.append(level[pos])
                continue
            out = f"w{serial}"
            serial += 1
            gates.append({
                "op": rng.choice(ops),
                "inputs": [level[pos], level[pos + 1]],
                "output": out,
            })
            next_level.append(out)
        level = next_level
    return {"inputs": wires, "outputs": [level[0]], "gates": gates}


class BooleanTreeNetworkTests(unittest.TestCase):
    def test_balanced_trees_match_exhaustive_scalar_count(self):
        for width in (2, 4, 8):
            net = balanced_netlist(width, seed=20270101 + width)
            network = compile_boolean_tree(net)
            brute = [0, 0]
            for bits in itertools.product((0, 1), repeat=width):
                assignment = dict(zip(net["inputs"], bits))
                brute[evaluate_tree(network, assignment)] += 1
            self.assertEqual(count_tree_models(network, 0), brute[0])
            self.assertEqual(count_tree_models(network, 1), brute[1])
            self.assertEqual(sum(brute), 1 << width)
            self.assertEqual(network.local_tensor_elements, 8 * network.gate_count)

    def test_unbalanced_tree_exact_count(self):
        net = {
            "inputs": ["a", "b", "c", "d", "e"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "AND", "inputs": ["x", "c"], "output": "y"},
                {"op": "OR", "inputs": ["d", "e"], "output": "q"},
                {"op": "XOR", "inputs": ["y", "q"], "output": "z"},
            ],
        }
        network = compile_boolean_tree(net)
        self.assertEqual(count_tree_models(network, 0), 12)
        self.assertEqual(count_tree_models(network, 1), 20)

    def test_fanout_is_rejected(self):
        net = {
            "inputs": ["a", "b", "c"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "AND", "inputs": ["x", "c"], "output": "z"},
                {"op": "OR", "inputs": ["x", "c"], "output": "unused"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "fan-out"):
            compile_boolean_tree(net)

    def test_disconnected_gate_is_rejected(self):
        net = {
            "inputs": ["a", "b", "c", "d"],
            "outputs": ["z"],
            "gates": [
                {"op": "AND", "inputs": ["a", "b"], "output": "z"},
                {"op": "XOR", "inputs": ["c", "d"], "output": "unused"},
            ],
        }
        with self.assertRaises(ValueError):
            compile_boolean_tree(net)

    def test_undefined_wire_is_rejected(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [{"op": "NOT", "inputs": ["a", "missing"], "output": "z"}],
        }
        with self.assertRaises(ValueError):
            compile_boolean_tree(net)


if __name__ == "__main__":
    unittest.main()
