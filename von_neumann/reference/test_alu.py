import unittest
from alu import add_scalar, sub_scalar, add_bitplane, add_fp4, sub_fp4

class ALUExhaustiveTests(unittest.TestCase):
    def test_add_representations_all_byte_pairs_and_carry(self):
        for a in range(256):
            for b in range(256):
                for cin in (0, 1):
                    expected = add_scalar(a, b, cin)
                    self.assertEqual(add_bitplane(a, b, cin), expected, (a, b, cin, "bitplane"))
                    self.assertEqual(add_fp4(a, b, cin), expected, (a, b, cin, "fp4"))

    def test_sub_fp4_all_byte_pairs_and_borrow(self):
        for a in range(256):
            for b in range(256):
                for borrow in (0, 1):
                    self.assertEqual(sub_fp4(a, b, borrow), sub_scalar(a, b, borrow), (a, b, borrow))

    def test_known_boundaries(self):
        self.assertEqual(add_fp4(0x0F, 0x01).value, 0x10)
        self.assertEqual(add_fp4(0xFF, 0x01).value, 0x00)
        self.assertTrue(add_fp4(0xFF, 0x01).carry)
        self.assertEqual(sub_fp4(0x10, 0x01).value, 0x0F)
        self.assertEqual(sub_fp4(0x00, 0x01).value, 0xFF)
        self.assertFalse(sub_fp4(0x00, 0x01).carry)

if __name__ == "__main__":
    unittest.main()
