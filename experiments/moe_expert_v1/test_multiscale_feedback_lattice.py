import unittest
import torch

from multiscale_feedback_lattice import MultiscaleFeedbackLattice


class MultiscaleFeedbackLatticeTests(unittest.TestCase):
    def test_builds_pyramid_and_bidirectional_cross_scale_edges(self):
        net = MultiscaleFeedbackLattice((4, 4, 4), width=3, levels=3, seed=5)
        info = net.topology_summary()
        self.assertEqual(info["dimensions"], 3)
        self.assertEqual(info["level_shapes"], [(4, 4, 4), (2, 2, 2), (1, 1, 1)])
        self.assertEqual(info["fine_to_coarse_edges"], info["coarse_to_fine_edges"])
        self.assertGreater(info["lateral_edges"], 0)
        self.assertGreater(info["nodes"], 64)

    def test_signal_reaches_coarse_and_fine_levels(self):
        net = MultiscaleFeedbackLattice(
            (4, 4, 2), width=4, levels=3, seed=12,
            relaxation=0.2, threshold=1e-4,
        )
        net.inject(0, (0, 0, 0), [1.0, -0.5, 0.25, 0.75])
        result = net.run(seed_nodes=[net.node_ids[(0, (0, 0, 0))]], max_events=100000)
        self.assertFalse(result.event_limit_reached)
        self.assertTrue(result.converged)
        self.assertEqual(len(result.states), 3)
        self.assertEqual(tuple(result.states[0].shape), (4, 4, 2, 4))
        self.assertGreater(float(torch.linalg.vector_norm(result.states[1])), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(result.states[2])), 0.0)

    def test_seeded_runs_are_repeatable(self):
        outputs = []
        for _ in range(2):
            net = MultiscaleFeedbackLattice((2, 2, 2), width=2, levels=2, seed=31)
            net.inject(0, (1, 0, 1), [0.5, -0.25])
            result = net.run(max_events=50000)
            outputs.append(result.states)
        for a, b in zip(*outputs):
            torch.testing.assert_close(a, b)

    def test_event_budget_is_visible(self):
        net = MultiscaleFeedbackLattice(
            (3, 3), width=3, levels=2, threshold=0.0, seed=2
        )
        net.inject(0, (0, 0), [1.0, 0.0, 0.0])
        result = net.run(seed_nodes=[net.node_ids[(0, (0, 0))]], max_events=2)
        self.assertEqual(result.events, 2)
        self.assertTrue(result.event_limit_reached)
        self.assertFalse(result.converged)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            MultiscaleFeedbackLattice((3,), width=2)
        net = MultiscaleFeedbackLattice((2, 2), width=2)
        with self.assertRaises(ValueError):
            net.inject(8, (0, 0), [0.0, 1.0])
        with self.assertRaises(ValueError):
            net.run(max_events=0)


if __name__ == "__main__":
    unittest.main()
