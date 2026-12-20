import unittest
import torch

from matrixflow_unified_fabric import MatrixFlowUnifiedFabric


class MatrixFlowUnifiedFabricTests(unittest.TestCase):
    def test_multiscale_topology_and_feedback_edges(self):
        net = MatrixFlowUnifiedFabric((4, 4, 4), width=4, levels=3, seed=2)
        info = net.topology_summary()
        self.assertEqual(info["level_shapes"], [(4, 4, 4), (2, 2, 2), (1, 1, 1)])
        self.assertEqual(info["nodes"], 73)
        self.assertEqual(info["fine_to_coarse_edges"], info["coarse_to_fine_edges"])
        self.assertGreater(info["lateral_edges"], 0)

    def test_float_event_fabric_propagates(self):
        net = MatrixFlowUnifiedFabric((2, 2, 2), width=4, levels=2,
                                      arithmetic="float32", seed=7, threshold=2e-5)
        net.inject(0, (0, 0, 0), [1.0, -0.5, 0.25, 0.75])
        result = net.run(seed_nodes=[net.node_ids[(0, (0, 0, 0))]], max_events=40000)
        self.assertTrue(result.converged)
        self.assertGreater(result.events, 1)
        self.assertGreater(float(torch.linalg.vector_norm(result.states[1])), 0.0)
        self.assertGreater(result.edge_messages_processed, 0)
        self.assertEqual(result.state_payload_bytes_written, result.node_updates * net.width * 4)
        self.assertGreater(result.state_payload_bytes_read, result.state_payload_bytes_written)
        self.assertGreater(result.controller_macs, 0)

    def test_int4_shared_weights_pack_and_execute(self):
        net = MatrixFlowUnifiedFabric((2, 2), width=8, levels=2,
                                      arithmetic="int4", experts=3, top_k=2, seed=9)
        self.assertIsNone(net.shared_transforms)
        self.assertEqual(len(net.packed_shared), 4)
        net.inject(0, (0, 0), [0.5, -0.2, 0.1, 0.3, -0.4, 0.6, 0.2, -0.1])
        result = net.run(max_events=30000)
        self.assertGreater(result.events, 0)
        self.assertEqual(len(result.expert_uses), 3)
        self.assertEqual(len(result.states), 2)

    def test_column_energy_selector_scores_featurewise_weight_energy(self):
        net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="column_energy", active_fraction=0.5,
            seed=89,
        )
        source = torch.linspace(-0.8, 0.9, 8)
        route_state = torch.linspace(-0.7, 0.6, 8)
        expert_ids, route_weights = net._route_numeric(route_state)
        output = net._numeric_message(source, 0, expert_ids, route_weights)
        self.assertEqual(tuple(output.shape), (8,))
        self.assertGreater(net.cells_executed, 0)
        self.assertGreater(net.cells_skipped, 0)
        self.assertGreater(net.selector_score_macs, 0)
        self.assertEqual(net.topology_summary()["cell_selector"], "column_energy")

    def test_int4_column_energy_selector_decodes_packed_cells(self):
        net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="int4",
            tile_in=2, cell_selector="column_energy", active_fraction=0.5,
            experts=3, top_k=2, rank=2, seed=97,
        )
        self.assertIsNone(net.shared_transforms)
        source = torch.linspace(-0.75, 0.85, 8)
        route_state = torch.linspace(-0.5, 0.6, 8)
        expert_ids, route_weights = net._route_numeric(route_state)
        output = net._numeric_message(source, 0, expert_ids, route_weights)
        self.assertEqual(tuple(output.shape), (8,))
        self.assertGreater(net.cells_executed, 0)
        self.assertGreater(net.cells_skipped, 0)
        self.assertGreater(net.selector_score_macs, 0)

    def test_weight_aware_cell_budget_skips_low_score_cells(self):
        net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="weight", active_fraction=0.5, seed=17,
        )
        net.inject(0, (0, 0), [0.8, -0.2, 0.1, 0.3, -0.5, 0.2, 0.4, -0.1])
        result = net.run(max_events=20000)
        self.assertGreater(result.cells_executed, 0)
        self.assertGreater(result.cells_skipped, 0)
        self.assertEqual(net.topology_summary()["cell_selector"], "weight")

    def test_interaction_aware_cell_budget_skips_cells(self):
        net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="interaction", active_fraction=0.5,
            sketch_dim=3, seed=19,
        )
        net.inject(0, (0, 0), [0.8, -0.2, 0.1, 0.3, -0.5, 0.2, 0.4, -0.1])
        result = net.run(max_events=20000)
        self.assertGreater(result.cells_executed, 0)
        self.assertGreater(result.cells_skipped, 0)
        self.assertEqual(net.topology_summary()["cell_selector"], "interaction")

    def test_nonlinear_expert_cell_gates_are_active_and_optional(self):
        common = dict(
            shape=(2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, experts=3, top_k=2, rank=2, seed=83,
        )
        gated = MatrixFlowUnifiedFabric(**common, nonlinear_cell_gates=True)
        linear = MatrixFlowUnifiedFabric(**common, nonlinear_cell_gates=False)
        source = torch.linspace(-0.8, 0.9, 8)
        route_state = torch.linspace(-0.6, 0.7, 8)
        gated_ids, gated_weights = gated._route_numeric(route_state)
        linear_ids, linear_weights = linear._route_numeric(route_state)
        gated_output = gated._numeric_message(source, 0, gated_ids, gated_weights)
        linear_output = linear._numeric_message(source, 0, linear_ids, linear_weights)
        self.assertFalse(torch.allclose(gated_output, linear_output))
        self.assertGreater(gated.cell_gate_evaluations, 0)
        self.assertEqual(linear.cell_gate_evaluations, 0)
        self.assertTrue(gated.topology_summary()["nonlinear_cell_gates"])

    def test_interaction_projection_correction_reduces_message_error(self):
        common = dict(
            shape=(2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="interaction", active_fraction=0.5,
            sketch_dim=4, seed=71, nonlinear_cell_gates=True,
        )
        corrected = MatrixFlowUnifiedFabric(**common, sketch_residual_correction=True)
        uncorrected = MatrixFlowUnifiedFabric(**common, sketch_residual_correction=False)
        reference = MatrixFlowUnifiedFabric(
            shape=(2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="all", active_fraction=1.0,
            sketch_dim=4, seed=71, nonlinear_cell_gates=True,
        )
        source = torch.linspace(-0.9, 0.8, 8)
        route_state = torch.linspace(-0.5, 0.6, 8)
        e0, w0 = corrected._route_numeric(route_state)
        e1, w1 = uncorrected._route_numeric(route_state)
        e2, w2 = reference._route_numeric(route_state)
        out_corrected = corrected._numeric_message(source, 0, e0, w0)
        out_uncorrected = uncorrected._numeric_message(source, 0, e1, w1)
        out_reference = reference._numeric_message(source, 0, e2, w2)
        err_corrected = torch.linalg.vector_norm(out_corrected - out_reference)
        err_uncorrected = torch.linalg.vector_norm(out_uncorrected - out_reference)
        self.assertLess(float(err_corrected), float(err_uncorrected))
        self.assertGreater(corrected.exact_message_macs, 0)
        self.assertGreater(corrected.sketch_message_macs, 0)

    def test_dense_mode_does_not_allocate_selector_sketch_metadata(self):
        net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            cell_selector="all", active_fraction=1.0, seed=73,
        )
        info = net.topology_summary()
        self.assertEqual(info["selector_metadata_bytes"], 0)
        self.assertIsNone(net.sketch_projection)

    def test_full_cell_budget_preserves_all_cells(self):
        selected_net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="interaction", active_fraction=1.0, seed=23,
        )
        dense_net = MatrixFlowUnifiedFabric(
            (2, 2), width=8, levels=2, arithmetic="float32",
            tile_in=2, cell_selector="all", active_fraction=1.0, seed=23,
        )
        source = torch.linspace(-0.5, 0.5, 8)
        ids, weights = selected_net._route_numeric(torch.ones(8))
        dense_ids, dense_weights = dense_net._route_numeric(torch.ones(8))
        selected_message = selected_net._numeric_message(source, 0, ids, weights)
        dense_message = dense_net._numeric_message(source, 0, dense_ids, dense_weights)
        torch.testing.assert_close(selected_message, dense_message)
        self.assertEqual(selected_net.cells_executed, selected_net.cell_count)
        self.assertEqual(selected_net.cells_skipped, 0)
        self.assertEqual(tuple(selected_message.shape), (8,))

    def test_gf16_feedback_and_reversible_packed_snapshot(self):
        net = MatrixFlowUnifiedFabric((2, 2, 2), width=4, levels=2,
                                      arithmetic="gf16", experts=4, seed=13)
        net.inject(0, (0, 0, 0), [1, 2, 3, 4])
        result = net.run(seed_nodes=[net.node_ids[(0, (0, 0, 0))]], max_events=256)
        self.assertGreater(result.events, 1)
        self.assertLessEqual(result.events, 256)
        self.assertGreater(int(net.state.sum()), 0)
        before = net.state.clone()
        snapshot = net.packed_symbol_snapshot()
        net.state.zero_()
        net.restore_symbol_snapshot(snapshot)
        torch.testing.assert_close(net.state, before)

    def test_gf16_rejects_noninteger_symbols_and_invalid_lut(self):
        net = MatrixFlowUnifiedFabric((2, 2), width=4, levels=2, arithmetic="gf16")
        with self.assertRaises(ValueError):
            net.inject(0, (0, 0), [1.5, 2, 3, 4])
        with self.assertRaises(ValueError):
            MatrixFlowUnifiedFabric(
                (2, 2), width=4, arithmetic="gf16",
                symbol_lut=torch.tensor([256] * 16, dtype=torch.int64),
            )
        with self.assertRaises(ValueError):
            MatrixFlowUnifiedFabric((2, 2), width=4, arithmetic="gf16", experts=17)

    def test_synchronous_reference_executes(self):
        net = MatrixFlowUnifiedFabric((2, 2), width=4, levels=2, seed=27, threshold=1e-4)
        net.inject(0, (0, 0), [0.5, -0.25, 0.75, 0.1])
        result = net.run_synchronous(max_sweeps=1000)
        self.assertGreater(result.node_updates, 0)
        self.assertEqual(result.node_updates, result.events * net.node_count)
        self.assertEqual(result.schedule, "synchronous")
        self.assertGreater(result.edge_messages_processed, 0)
        self.assertEqual(result.state_payload_bytes_written, result.node_updates * net.width * 4)
        self.assertGreater(result.controller_macs, 0)

    def test_event_budget_is_enforced(self):
        net = MatrixFlowUnifiedFabric((3, 3), width=4, levels=2, threshold=0.0, seed=5)
        net.inject(0, (0, 0), [1.0, 0.0, 0.0, 0.0])
        result = net.run(seed_nodes=[net.node_ids[(0, (0, 0))]], max_events=2)
        self.assertEqual(result.events, 2)
        self.assertTrue(result.event_limit_reached)
        self.assertFalse(result.converged)

    def test_rejects_invalid_arithmetic_and_geometry(self):
        with self.assertRaises(ValueError):
            MatrixFlowUnifiedFabric((2, 2), width=3, arithmetic="int4")
        with self.assertRaises(ValueError):
            MatrixFlowUnifiedFabric((2,), width=4)
        with self.assertRaises(ValueError):
            MatrixFlowUnifiedFabric((2, 2), arithmetic="unknown")


if __name__ == "__main__":
    unittest.main()
