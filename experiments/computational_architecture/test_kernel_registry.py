import json
import unittest
from pathlib import Path

from kernel_contract import KernelInvocation
from kernel_registry import KernelRegistry
from kernel_wire import decode_invocation, encode_invocation
from s60_unsigned_add_adapter import execute_s60_add_invocation
from weighted_4d_adapter import execute_weighted_4d_invocation
from weighted_4d_reference import deterministic_fixture


ROOT = Path(__file__).parent


def read_descriptor(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class KernelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.weighted = read_descriptor("weighted_4d_kernel_descriptor.json")
        self.s60 = read_descriptor("s60_unsigned_add_descriptor.json")
        self.registry = KernelRegistry()
        self.registry.register(self.weighted, execute_weighted_4d_invocation)
        self.registry.register(self.s60, execute_s60_add_invocation)

    def test_registry_lists_and_describes_both_native_domains(self):
        self.assertEqual(
            self.registry.kernel_ids,
            ("matrixflow.s60.unsigned-positional-add",
             "matrixflow.weighted-4d-gf16-lattice"),
        )
        self.assertEqual(
            self.registry.describe(self.weighted["kernel_id"])["state_domain"]["id"],
            "gf16-polynomial-basis",
        )
        self.assertEqual(
            self.registry.describe(self.s60["kernel_id"])["state_domain"]["id"],
            "unsigned-base60-positional-digits",
        )

    def test_dispatches_weighted_4d_after_wire_decode(self):
        state, inputs = deterministic_fixture(2)
        invocation = KernelInvocation(
            invocation_id="registry-weighted4d",
            kernel_id=self.weighted["kernel_id"],
            contract_version=self.weighted["contract_version"],
            kernel_version=self.weighted["kernel_version"],
            parameters={"tiles_per_axis": 2, "iterations": 2},
            input_payload={"state": bytes(state), "input": bytes(inputs)},
        )
        decoded = decode_invocation(encode_invocation(invocation))
        result = self.registry.execute(decoded)
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.output_payload["state"]), 1024)

    def test_dispatches_s60_without_translating_its_digit_domain(self):
        invocation = KernelInvocation(
            invocation_id="registry-s60",
            kernel_id=self.s60["kernel_id"],
            contract_version=self.s60["contract_version"],
            kernel_version=self.s60["kernel_version"],
            parameters={},
            input_payload={"left": bytes((59, 59)), "right": bytes((0, 1))},
        )
        result = self.registry.execute(invocation)
        self.assertEqual(result.output_payload["sum"], bytes((1, 0, 0)))
        self.assertEqual(result.metadata["digit_encoding"], "one-byte-base60-msd-first")

    def test_duplicate_and_unknown_kernels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register(self.weighted, execute_weighted_4d_invocation)
        with self.assertRaisesRegex(KeyError, "unknown kernel"):
            self.registry.describe("matrixflow.unknown")
        unknown = KernelInvocation(
            invocation_id="unknown",
            kernel_id="matrixflow.unknown",
            contract_version="1.0",
            kernel_version="1.0",
            parameters={},
            input_payload={},
        )
        with self.assertRaisesRegex(KeyError, "unknown kernel"):
            self.registry.execute(unknown)


if __name__ == "__main__":
    unittest.main()
