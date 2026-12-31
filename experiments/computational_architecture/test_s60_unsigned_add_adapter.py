import json
import unittest
from pathlib import Path

from kernel_contract import KernelInvocation
from kernel_wire import decode_invocation, decode_result, encode_invocation, encode_result
from s60_unsigned_add_adapter import execute_s60_add_invocation


class S60UnsignedAddAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        descriptor_path = Path(__file__).with_name("s60_unsigned_add_descriptor.json")
        cls.descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))

    def make_invocation(self, left=b"\x3b\x3b", right=b"\x00\x01"):
        return KernelInvocation(
            invocation_id="s60-two-digit-carry",
            kernel_id=self.descriptor["kernel_id"],
            contract_version=self.descriptor["contract_version"],
            kernel_version=self.descriptor["kernel_version"],
            parameters={},
            input_payload={"left": left, "right": right},
        )

    def test_descriptor_and_carry_fixture(self):
        invocation = self.make_invocation()
        result = execute_s60_add_invocation(invocation, self.descriptor)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output_payload["sum"], bytes((1, 0, 0)))
        self.assertEqual(result.metadata["result_digits"], "3")

    def test_canonical_wire_round_trip_and_dispatch(self):
        invocation = self.make_invocation()
        decoded = decode_invocation(encode_invocation(invocation))
        self.assertEqual(decoded, invocation)
        result = execute_s60_add_invocation(decoded, self.descriptor)
        decoded_result = decode_result(encode_result(result))
        self.assertEqual(decoded_result, result)

    def test_reserved_digit_values_are_rejected(self):
        invocation = self.make_invocation(left=b"\x3c", right=b"\x01")
        with self.assertRaisesRegex(ValueError, "digits must be in 0..59"):
            execute_s60_add_invocation(invocation, self.descriptor)

    def test_negative_or_fixed_width_semantics_are_not_silently_added(self):
        invocation = self.make_invocation()
        invalid = KernelInvocation(
            invocation_id=invocation.invocation_id,
            kernel_id=invocation.kernel_id,
            contract_version=invocation.contract_version,
            kernel_version=invocation.kernel_version,
            parameters={"signed": 1},
            input_payload=invocation.input_payload,
        )
        with self.assertRaisesRegex(ValueError, "takes no parameters"):
            execute_s60_add_invocation(invalid, self.descriptor)


if __name__ == "__main__":
    unittest.main()
