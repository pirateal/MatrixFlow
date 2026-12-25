import random
import unittest
from program_counter import MatrixFlowProgramCounter, ProgramCounterReference

class ProgramCounterTests(unittest.TestCase):
    def test_reset_load_hold_increment_and_wrap(self):
        ref, mf = ProgramCounterReference(), MatrixFlowProgramCounter()
        self.assertEqual(ref.step(reset=True), 0); self.assertEqual(mf.step(reset=True), 0)
        self.assertEqual(ref.step(load=True, load_value=0xFE), 0xFE); self.assertEqual(mf.step(load=True, load_value=0xFE), 0xFE)
        self.assertEqual(ref.step(enable=True), 0xFF); self.assertEqual(mf.step(enable=True), 0xFF)
        self.assertEqual(ref.step(enable=True), 0); self.assertEqual(mf.step(enable=True), 0)
        self.assertEqual(ref.step(), 0); self.assertEqual(mf.step(), 0)
    def test_priority_reset_then_load_then_increment(self):
        ref, mf = ProgramCounterReference(), MatrixFlowProgramCounter()
        self.assertEqual(ref.step(reset=True, load=True, load_value=0x55, enable=True), 0)
        self.assertEqual(mf.step(reset=True, load=True, load_value=0x55, enable=True), 0)
        self.assertEqual(ref.step(load=True, load_value=0xA6, enable=True), 0xA6)
        self.assertEqual(mf.step(load=True, load_value=0xA6, enable=True), 0xA6)
    def test_randomized_cycle_equivalence(self):
        rng = random.Random(0x4D465043); ref, mf = ProgramCounterReference(), MatrixFlowProgramCounter()
        for cycle in range(50000):
            reset = cycle % 997 == 0; load = rng.random() < 0.12; enable = rng.random() < 0.67; data = rng.randrange(256)
            expected = ref.step(reset=reset, load=load, load_value=data, enable=enable)
            self.assertEqual(mf.step(reset=reset, load=load, load_value=data, enable=enable), expected, f"cycle {cycle}")
    def test_invalid_load_value(self):
        for model in (ProgramCounterReference(), MatrixFlowProgramCounter()):
            with self.assertRaises(ValueError): model.step(load=True, load_value=256)

if __name__ == "__main__": unittest.main()
