import hashlib
import json
import unittest
from pathlib import Path

from kernel_contract import KernelInvocation, validate_descriptor
from weighted_4d_adapter import execute_weighted_4d_invocation
from weighted_4d_reference import deterministic_fixture


class Weighted4DAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        descriptor_path = Path(__file__).with_name("weighted_4d_kernel_descriptor.json")
        cls.descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))

    def make_invocation(self):
        state, inputs = deterministic_fixture(2)
        return KernelInvocation(
            invocation_id="fixture-side2-two-step",
            kernel_id=self.descriptor["kernel_id"],
            contract_version=self.descriptor["contract_version"],
            kernel_version=self.descriptor["kernel_version"],
            parameters={"tiles_per_axis": 2, "iterations": 2},
            input_payload={"state": bytes(state), "input": bytes(inputs)},
        )

    def test_descriptor_is_valid(self):
        validate_descriptor(self.descriptor)

    def test_invocation_executes_and_returns_canonical_payload(self):
        result = execute_weighted_4d_invocation(self.make_invocation(), self.descriptor)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.invocation_id, "fixture-side2-two-step")
        self.assertEqual(result.implementation_id, "python-global-coordinate-reference")
        self.assertEqual(len(result.output_payload["state"]), 1024)
        self.assertEqual(
            hashlib.sha256(result.output_payload["state"]).hexdigest(),
            "e655d17e4b3afa6fe6fe75ee229301306f254667a3339c5610330f13eae87bb3",
        )

    def test_unsupported_contract_version_is_rejected(self):
        invocation = self.make_invocation()
        invalid = KernelInvocation(
            invocation_id=invocation.invocation_id,
            kernel_id=invocation.kernel_id,
            contract_version="99.0",
            kernel_version=invocation.kernel_version,
            parameters=invocation.parameters,
            input_payload=invocation.input_payload,
        )
        with self.assertRaisesRegex(ValueError, "unsupported kernel contract version"):
            execute_weighted_4d_invocation(invalid, self.descriptor)

    def test_wrong_kernel_version_is_rejected(self):
        invocation = self.make_invocation()
        invalid = KernelInvocation(
            invocation_id=invocation.invocation_id,
            kernel_id=invocation.kernel_id,
            contract_version=invocation.contract_version,
            kernel_version="wrong-version",
            parameters=invocation.parameters,
            input_payload=invocation.input_payload,
        )
        with self.assertRaisesRegex(ValueError, "kernel_version"):
            execute_weighted_4d_invocation(invalid, self.descriptor)


if __name__ == "__main__":
    unittest.main()
