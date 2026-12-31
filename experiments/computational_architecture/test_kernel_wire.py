import json
import unittest
from pathlib import Path

from kernel_contract import KernelInvocation
from kernel_wire import (
    decode_invocation, decode_result, encode_invocation, encode_result,
)
from weighted_4d_adapter import execute_weighted_4d_invocation
from weighted_4d_reference import deterministic_fixture


class KernelWireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        descriptor_path = Path(__file__).with_name("weighted_4d_kernel_descriptor.json")
        cls.descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))

    def make_invocation(self):
        state, inputs = deterministic_fixture(2)
        return KernelInvocation(
            invocation_id="wire-roundtrip-side2",
            kernel_id=self.descriptor["kernel_id"],
            contract_version=self.descriptor["contract_version"],
            kernel_version=self.descriptor["kernel_version"],
            parameters={"tiles_per_axis": 2, "iterations": 2},
            input_payload={"state": bytes(state), "input": bytes(inputs)},
        )

    def test_invocation_wire_is_canonical_and_round_trips(self):
        invocation = self.make_invocation()
        wire = encode_invocation(invocation)
        self.assertEqual(wire, encode_invocation(invocation))
        decoded = decode_invocation(wire)
        self.assertEqual(decoded, invocation)
        self.assertEqual(encode_invocation(decoded), wire)

    def test_result_wire_round_trips(self):
        result = execute_weighted_4d_invocation(self.make_invocation(), self.descriptor)
        wire = encode_result(result)
        decoded = decode_result(wire)
        self.assertEqual(decoded, result)
        self.assertEqual(encode_result(decoded), wire)

    def test_invalid_base64_is_rejected(self):
        value = json.loads(encode_invocation(self.make_invocation()))
        value["input_payload"]["state"] = "not base64!"
        with self.assertRaisesRegex(ValueError, "invalid base64"):
            decode_invocation(json.dumps(value).encode("utf-8"))

    def test_unknown_wire_schema_is_rejected(self):
        value = json.loads(encode_invocation(self.make_invocation()))
        value["schema"] = "matrixflow.kernel.invocation.v999"
        with self.assertRaisesRegex(ValueError, "unsupported invocation wire schema"):
            decode_invocation(json.dumps(value).encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
