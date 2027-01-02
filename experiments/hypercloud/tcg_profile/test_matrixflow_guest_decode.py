import unittest
from matrixflow_guest_decode import decode_aarch64

class AArch64DecodeTests(unittest.TestCase):
    def test_register_move_and_immediate_move(self):
        self.assertEqual(decode_aarch64("mov x3, x7")["opcode"], "MOV")
        self.assertEqual(decode_aarch64("mov w2, #0x1234")["immediate"], 0x1234)
        self.assertEqual(decode_aarch64("mov w2, #0x1234")["width"], 32)

    def test_register_and_immediate_integer_ops(self):
        self.assertEqual(decode_aarch64("eor x0, x0, x1")["src_b"], 1)
        add = decode_aarch64("add x2, x2, #17")
        self.assertEqual((add["opcode"], add["immediate"], add["immediate_operand"]),
                         ("ADD", 17, True))
        self.assertEqual(decode_aarch64("orr w1, w1, #1")["width"], 32)

    def test_immediate_shifts(self):
        self.assertEqual(decode_aarch64("lsl x3, x3, #13")["opcode"], "SHL")
        self.assertEqual(decode_aarch64("asr w4, w5, #31")["width"], 32)
        self.assertIsNone(decode_aarch64("lsr x0, x1, #64"))

    def test_shifted_register_eor_forms_from_hot_loop(self):
        for text, opcode, amount in [
            ("eor x0, x0, x0, lsl #13", "EOR_LSL", 13),
            ("eor x0, x0, x0, lsr #7", "EOR_LSR", 7),
            ("eor x0, x0, x0, lsl #17", "EOR_LSL", 17),
        ]:
            decoded = decode_aarch64(text)
            self.assertEqual((decoded["opcode"], decoded["immediate"]),
                             (opcode, amount))
            self.assertEqual((decoded["dst"], decoded["src_a"], decoded["src_b"]),
                             (0, 0, 0))

    def test_special_registers_and_unknown_effects_fail_closed(self):
        for text in ("mov x29, sp", "mov x0, xzr", "adds x0, x1, x2",
                     "ldr x0, [x1]", "b.ne #0x400100", "mvn x0, x1",
                     "add x0, w1, x2", "nop x0"):
            self.assertIsNone(decode_aarch64(text))

if __name__ == "__main__":
    unittest.main(verbosity=2)
