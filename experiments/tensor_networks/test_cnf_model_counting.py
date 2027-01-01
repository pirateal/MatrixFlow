import itertools
import random
import unittest

from cnf_model_counting import (compile_cnf_to_tensors, compile_cnf_network, count_cnf_models)


def brute_force_count(variable_count, clauses):
    count = 0
    for values in itertools.product((0, 1), repeat=variable_count):
        satisfied = True
        for clause in clauses:
            if not any(
                (values[abs(literal) - 1] == 1)
                if literal > 0
                else (values[abs(literal) - 1] == 0)
                for literal in clause
            ):
                satisfied = False
                break
        count += satisfied
    return count


class CNFModelCountingTests(unittest.TestCase):
    def test_known_formulas(self):
        cases = [
            (2, [[1]], 2),
            (2, [[1, 2], [-1, 2]], 2),
            (1, [[1], [-1]], 0),
            (3, [], 8),
            (2, [[]], 0),
            (1, [[1, -1]], 2),
            (2, [[1, 1]], 2),
        ]
        for variable_count, clauses, expected in cases:
            result = count_cnf_models(variable_count, clauses)
            self.assertEqual(result.satisfying_assignments, expected)
            self.assertEqual(result.total_assignments, 1 << variable_count)
            self.assertEqual(result.satisfiable, expected > 0)

    def test_seeded_random_cnfs_match_brute_force(self):
        rng = random.Random(20270102)
        for variable_count in range(1, 7):
            for _ in range(20):
                clauses = []
                for _ in range(rng.randint(0, 8)):
                    width = rng.randint(1, min(3, variable_count))
                    variables = rng.sample(range(1, variable_count + 1), width)
                    clauses.append([
                        variable if rng.randrange(2) else -variable
                        for variable in variables
                    ])
                result = count_cnf_models(variable_count, clauses)
                self.assertEqual(
                    result.satisfying_assignments,
                    brute_force_count(variable_count, clauses),
                )

    def test_compiled_bonds_are_pairwise(self):
        tensors = compile_cnf_to_tensors(3, [[1, -2], [2, 3], [-1, -3]])
        occurrences = {}
        for tensor in tensors:
            for index in tensor.indices:
                occurrences[index] = occurrences.get(index, 0) + 1
        self.assertTrue(all(count == 2 for count in occurrences.values()))

    def test_cnf_compiles_to_closed_network_ir(self):
        network = compile_cnf_network(3, [[1, -2], [2, 3], [-1, -3]])
        self.assertEqual(network.open_indices, ())
        self.assertEqual(len(network.bond_indices), 6)

    def test_invalid_literal_rejected(self):
        with self.assertRaises(ValueError):
            compile_cnf_to_tensors(2, [[0]])
        with self.assertRaises(ValueError):
            compile_cnf_to_tensors(2, [[3]])
        with self.assertRaises(ValueError):
            compile_cnf_to_tensors(-1, [])


if __name__ == "__main__":
    unittest.main()
