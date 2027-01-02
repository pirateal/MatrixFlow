import itertools
import unittest

from fabric import (
    Fabric, FabricError, LUT2Node, LUT_AND, LUT_OR, LUT_XOR,
    lut2, make_full_adder, make_ripple_adder, pack_sum,
)


class LUTTests(unittest.TestCase):
    def test_all_sixteen_boolean_functions(self):
        for table in range(16):
            for a, b in itertools.product((0, 1), repeat=2):
                self.assertEqual(lut2(a, b, table), (table >> ((a << 1) | b)) & 1)

    def test_rejects_non_binary_inputs(self):
        with self.assertRaises(FabricError):
            lut2(2, 0, LUT_AND)


class CircuitTests(unittest.TestCase):
    def test_full_adder_exhaustive(self):
        fabric = make_full_adder()
        for a, b, cin in itertools.product((0, 1), repeat=3):
            result = fabric.evaluate({"a": a, "b": b, "cin": cin})
            expected = a + b + cin
            self.assertEqual(result["sum"], expected & 1)
            self.assertEqual(result["cout"], expected >> 1)

    def test_eight_bit_adder_exhaustive(self):
        fabric = make_ripple_adder(8)
        for a in range(256):
            for b in range(256):
                result = fabric.evaluate({
                    **{f"a{i}": (a >> i) & 1 for i in range(8)},
                    **{f"b{i}": (b >> i) & 1 for i in range(8)},
                    "cin": 0,
                })
                self.assertEqual(pack_sum(result, 8) + (result["cout"] << 8), a + b)

    def test_reconfiguration_changes_function_not_engine(self):
        # Reconfigure the propagate XOR into OR; the same topology now computes
        # a different function without changing the evaluator.
        original = make_full_adder()
        changed = original.reconfigured({"propagate": LUT_OR})
        self.assertEqual(original.evaluate({"a": 1, "b": 1, "cin": 0})["sum"], 0)
        self.assertEqual(changed.evaluate({"a": 1, "b": 1, "cin": 0})["sum"], 1)
        self.assertEqual(original.evaluate({"a": 1, "b": 0, "cin": 0})["sum"], 1)
        self.assertEqual(changed.evaluate({"a": 1, "b": 0, "cin": 0})["sum"], 1)

    def test_layout_does_not_change_logic(self):
        original = make_ripple_adder(8)
        coords = {
            node.name: (i % 2, (i // 2) % 2, i // 4)
            for i, node in enumerate(original.nodes)
        }
        cube = original.with_layout(coords, "3d-cube-placement")
        sample = {
            **{f"a{i}": (0xA5 >> i) & 1 for i in range(8)},
            **{f"b{i}": (0x37 >> i) & 1 for i in range(8)},
            "cin": 1,
        }
        self.assertEqual(original.evaluate(sample), cube.evaluate(sample))
        self.assertEqual(cube.layout_name, "3d-cube-placement")

    def test_combinational_cycle_is_rejected(self):
        with self.assertRaises(FabricError):
            Fabric(
                {"input"},
                [LUT2Node("x", "y", "input", LUT_XOR),
                 LUT2Node("y", "x", "input", LUT_AND)],
                {"out": "x"},
            )


if __name__ == "__main__":
    unittest.main()
