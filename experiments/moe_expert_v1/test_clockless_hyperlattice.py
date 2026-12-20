import unittest
import torch
from clockless_hyperlattice import ClocklessHyperLattice


class ClocklessHyperLatticeTests(unittest.TestCase):
    def test_cross_dimension_links_exist(self):
        net = ClocklessHyperLattice((3, 3, 2), width=4, seed=3)
        summary = net.topology_summary()
        self.assertEqual(summary["dimensions"], 3)
        self.assertGreater(summary["cross_axis_edges"], 0)
        self.assertGreater(summary["directed_edges"], summary["nodes"])

    def test_injected_event_propagates_and_converges(self):
        net = ClocklessHyperLattice((2, 2, 2), width=3, seed=11,
                                   relaxation=0.2, threshold=2e-5)
        net.inject(0, [1.0, -0.5, 0.25])
        result = net.run(seed_nodes=[0], max_events=20000)
        self.assertTrue(result.converged)
        self.assertFalse(result.event_limit_reached)
        self.assertGreater(result.events, 1)
        self.assertGreater(float(torch.linalg.vector_norm(result.state).item()), 0.0)
        self.assertEqual(tuple(result.state.shape), (2, 2, 2, 3))

    def test_event_budget_is_enforced(self):
        net = ClocklessHyperLattice((3, 3), width=4, seed=4, threshold=0.0)
        net.inject(0, [1.0, 0.0, 0.0, 0.0])
        result = net.run(seed_nodes=[0], max_events=3)
        self.assertEqual(result.events, 3)
        self.assertTrue(result.event_limit_reached)
        self.assertFalse(result.converged)

    def test_repeatable_for_same_seed_and_drive(self):
        outputs = []
        for _ in range(2):
            net = ClocklessHyperLattice((2, 2, 2), width=2, seed=19)
            net.inject(0, [0.75, -0.25])
            outputs.append(net.run(seed_nodes=[0], max_events=10000).state)
        torch.testing.assert_close(outputs[0], outputs[1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ClocklessHyperLattice((4,), width=2)
        net = ClocklessHyperLattice((2, 2), width=2)
        with self.assertRaises(ValueError):
            net.inject(0, [1.0])
        with self.assertRaises(ValueError):
            net.run(max_events=0)


if __name__ == "__main__":
    unittest.main()
