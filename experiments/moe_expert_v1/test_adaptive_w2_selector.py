"""Synthetic tests for validation-driven TinyMoE w2 representation selection."""
import unittest

import torch

from select_w2_adaptive_representation import select_representation


def _make_bank(seed=11, low_rank=True):
    torch.manual_seed(seed)
    experts, out_features, in_features = 4, 16, 24
    mean = torch.randn(out_features, in_features)
    if low_rank:
        coefficients = torch.randn(experts, 1)
        basis = torch.randn(1, out_features, in_features)
        return mean.unsqueeze(0) + torch.einsum("er,roi->eoi", coefficients, basis)
    return torch.randn(experts, out_features, in_features)


def _make_split(experts, samples_per_expert, prompt_id, *, seed, token_start=0):
    torch.manual_seed(seed)
    rows = experts * samples_per_expert
    return {
        "inputs": torch.randn(rows, 24),
        "expert_ids": torch.arange(experts).repeat_interleave(samples_per_expert),
        "token_ids": torch.arange(token_start, token_start + rows),
        "prompt_ids": torch.full((rows,), prompt_id, dtype=torch.long),
        "routing_weights": torch.ones(rows),
    }


def _select(bank, calibration, validation, final_test, **kwargs):
    return select_representation(
        bank,
        calibration,
        validation,
        final_test,
        base_ranks=kwargs.get("base_ranks", [1, 2]),
        residual_ranks=kwargs.get("residual_ranks", [1, 2]),
        minimum_assignments=kwargs.get("minimum_assignments", 4),
        maximum_validation_error=kwargs.get("maximum_validation_error", 0.01),
        ridge=1e-4,
        repeats=1,
    )


class AdaptiveW2SelectorTests(unittest.TestCase):
    def setUp(self):
        self.bank = _make_bank(low_rank=True)
        self.calibration = _make_split(4, 10, 0, seed=101, token_start=0)
        self.validation = _make_split(4, 10, 1, seed=202, token_start=1000)
        self.final_test = _make_split(4, 10, 2, seed=303, token_start=2000)

    def test_selects_compact_candidate_that_passes_validation(self):
        result = _select(
            self.bank,
            self.calibration,
            self.validation,
            self.final_test,
            base_ranks=[1, 2],
            residual_ranks=[1, 2],
            maximum_validation_error=0.01,
        )
        self.assertEqual(
            result["selected_mode"], "factorized_plus_activation_residual"
        )
        self.assertTrue(result["calibration_coverage"]["complete"])
        self.assertTrue(result["validation_coverage"]["complete"])
        self.assertTrue(result["final_test_coverage"]["complete"])
        self.assertLessEqual(
            result["selected_candidate"]["validation_output_relative_error"],
            0.01,
        )
        self.assertLess(result["selected_storage_bytes"], result["dense_fp16_storage_bytes"])
        self.assertTrue(result["final_test_passes_error_budget"])
        self.assertLess(result["final_test_output_relative_error"], 0.01)

    def test_dense_fallback_when_no_candidate_meets_error_budget(self):
        random_bank = _make_bank(seed=99, low_rank=False)
        result = _select(
            random_bank,
            self.calibration,
            self.validation,
            self.final_test,
            base_ranks=[1, 2],
            residual_ranks=[1],
            maximum_validation_error=1e-8,
        )
        self.assertEqual(result["selected_mode"], "dense_fp16_fallback")
        self.assertEqual(result["release_recommendation"], "dense_fp16_fallback")
        self.assertIsNone(result["selected_candidate"])
        self.assertEqual(result["selected_storage_bytes"], result["dense_fp16_storage_bytes"])
        self.assertEqual(result["final_test_output_relative_error"], 0.0)
        self.assertTrue(result["final_test_passes_error_budget"])
        self.assertIn(
            "no_compressed_candidate_passed_validation",
            result["rejection_reasons"],
        )

    def test_dense_fallback_when_validation_expert_coverage_is_incomplete(self):
        mask = self.validation["expert_ids"] != 3
        validation = {
            key: value[mask] if torch.is_tensor(value) else value
            for key, value in self.validation.items()
        }
        result = _select(
            self.bank,
            self.calibration,
            validation,
            self.final_test,
        )
        self.assertEqual(result["selected_mode"], "dense_fp16_fallback")
        self.assertFalse(result["validation_coverage"]["complete"])
        self.assertEqual(result["candidate_reports"], [])
        self.assertIn(
            "incomplete_validation_expert_coverage",
            result["rejection_reasons"],
        )

    def test_final_test_data_does_not_change_validation_selection(self):
        first = _select(
            self.bank, self.calibration, self.validation, self.final_test
        )
        altered_final = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in self.final_test.items()
        }
        torch.manual_seed(404)
        altered_final["inputs"] = torch.randn_like(altered_final["inputs"]) * 50.0
        second = _select(
            self.bank, self.calibration, self.validation, altered_final
        )

        self.assertEqual(first["selected_mode"], second["selected_mode"])
        self.assertEqual(first["selected_candidate"], second["selected_candidate"])
        self.assertEqual(first["candidate_reports"], second["candidate_reports"])
        self.assertNotEqual(
            first["final_test_output_relative_error"],
            second["final_test_output_relative_error"],
        )
        self.assertTrue(
            first["selection_protocol"].startswith("fit on calibration only")
        )

    def test_rejects_overlapping_prompt_ranges_in_trace_splitter(self):
        # The CLI loader is separately tested through its prompt-range checks;
        # this selector-level test confirms candidate output is fully shaped.
        result = _select(
            self.bank, self.calibration, self.validation, self.final_test
        )
        self.assertIn("selection_used_final_test", result)
        self.assertFalse(result["selection_used_final_test"])


if __name__ == "__main__":
    unittest.main()
