import unittest
import torch

from matrixflow_moe_lattice import MultiExpertLatticeWeights, decompose_expert_bank
from matrixflow_moe_sparse_residual import (
    build_calibrated_sparse_residual_plan,
    multi_expert_sparse_residual_forward,
)


class CalibratedSparseResidualTests(unittest.TestCase):
    @staticmethod
    def _fixture():
        generator = torch.Generator(device="cpu").manual_seed(20261221)
        weights = torch.zeros(2, 8, 8, dtype=torch.float32)
        weights[0, 0:4, 0:4] = torch.randn(4, 4, generator=generator) * 0.23
        weights[1, 4:8, 0:4] = torch.randn(4, 4, generator=generator) * 0.31

        # Calibration vectors excite only the first input cell. The second
        # input cell contains residual coefficients but contributes no output.
        calibration = torch.zeros(2, 24, 8, dtype=torch.float32)
        calibration[:, :, 0:4] = torch.randn(2, 24, 4, generator=generator)

        lattice = MultiExpertLatticeWeights(
            mode="shared_expert_lattice_base_only",
            row_bases=[torch.zeros(4, 1), torch.zeros(4, 1)],
            col_bases=[torch.zeros(1, 4), torch.zeros(1, 4)],
            cores=torch.zeros(2, 2, 2, 1, 1, dtype=torch.float16),
            residual=None,
            shape=(2, 8, 8),
            tile_shape=(4, 4),
            ranks=(1, 1),
            base_relative_error=1.0,
            selected_relative_error=1.0,
            int4_baseline_relative_error=0.25,
            base_storage_bytes=16,
            residual_storage_bytes=0,
        )
        return weights, lattice, calibration

    def _build(self, metric):
        weights, lattice, calibration = self._fixture()
        plan = build_calibrated_sparse_residual_plan(
            weights,
            lattice,
            calibration,
            selection_metric=metric,
            max_relative_error=0.99,
            max_calibration_output_error=0.99,
            min_calibration_improvement_vs_int4=0.0,
            max_storage_fraction_of_fp16=1.0,
            keep_fractions=(0.25, 0.5, 1.0),
        )
        return weights, lattice, calibration, plan

    def test_quantization_aware_plan_selects_activated_residual_tiles(self):
        weights, _, calibration, plan = self._build("quantization")
        self.assertEqual(plan.selection_metric, "quantization")
        self.assertEqual(plan.mode, "shared_lattice_plus_sparse_block_int4")
        self.assertIsNotNone(plan.residual)
        self.assertLessEqual(plan.residual.active_fraction, 0.25)
        self.assertGreater(plan.selected_score_fraction, 0.99)
        self.assertIsNotNone(plan.calibration_relative_output_error)
        self.assertLess(plan.calibration_relative_output_error, 0.2)
        # The stored coordinates should correspond to the two nonzero,
        # calibration-active expert residual blocks.
        coords = {tuple(v) for v in plan.residual.coordinates.tolist()}
        self.assertEqual(coords, {(0, 0, 0), (1, 1, 0)})

    def test_activation_aware_and_quantization_aware_plans_run(self):
        for metric in ("activation", "quantization", "energy"):
            weights, _, calibration, plan = self._build(metric)
            self.assertEqual(plan.selection_metric, metric)
            self.assertIsNotNone(plan.calibration_relative_output_error)
            self.assertTrue(torch.isfinite(torch.tensor(plan.calibration_relative_output_error)))
            self.assertLessEqual(plan.storage_nbytes, weights.numel() * 2)

    def test_sparse_plan_executes_selected_expert_residual(self):
        weights, _, calibration, plan = self._build("quantization")
        inputs = calibration[0, :5]
        actual = multi_expert_sparse_residual_forward(inputs, [0], plan)
        dense = inputs @ weights[0].T
        self.assertEqual(tuple(actual.shape), (inputs.shape[0], 1, dense.shape[-1]))
        torch.testing.assert_close(actual[:, 0, :], dense, atol=0.08, rtol=0.15)

    def test_lattice_base_can_be_retained_for_calibration_planner(self):
        generator = torch.Generator(device="cpu").manual_seed(991)
        weights = torch.randn(2, 8, 8, generator=generator)
        lattice = decompose_expert_bank(
            weights,
            tile_out=4,
            tile_in=4,
            rank_out=1,
            rank_in=1,
            alternating_passes=0,
            residual_group_size=4,
            base_only_tolerance=0.0,
            max_storage_fraction_of_fp16=0.01,
            retain_lattice_base_for_calibration=True,
        )
        self.assertEqual(lattice.mode, "shared_expert_lattice_base_only")
        self.assertIsNone(lattice.residual)
        self.assertEqual(tuple(lattice.cores.shape[:3]), (2, 2, 2))
        self.assertGreater(lattice.base_relative_error, 0.0)

    def test_rejects_invalid_selection_metric(self):
        weights, lattice, calibration = self._fixture()
        with self.assertRaises(ValueError):
            build_calibrated_sparse_residual_plan(
                weights, lattice, calibration, selection_metric="magic"
            )


if __name__ == "__main__":
    unittest.main()
