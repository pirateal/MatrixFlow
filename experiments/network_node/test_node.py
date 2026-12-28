import hashlib
import unittest
from node import fp4_add

class TestFP4(unittest.TestCase):
    def test_all_256_nibble_pairs(self):
        a = [x for x in range(16) for _ in range(16)]
        b = [y for _ in range(16) for y in range(16)]
        result = fp4_add({"a": a, "b": b})
        values = [(x + y) & 15 for x, y in zip(a, b)]
        expected = bytes((values[i] << 4) | (values[i+1] if i+1 < len(values) else 0)
                         for i in range(0, len(values), 2))
        self.assertEqual(bytes.fromhex(result["packed_hex"]), expected)
        self.assertEqual(result["sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(result["carry_count"], 120)

    def test_odd_cell_count(self):
        result = fp4_add({"a": [15, 1, 2], "b": [1, 2, 3]})
        self.assertEqual(bytes.fromhex(result["packed_hex"]), bytes([0x03, 0x50]))

    def test_reject_out_of_range(self):
        with self.assertRaises(ValueError):
            fp4_add({"a": [16], "b": [0]})

if __name__ == "__main__":
    unittest.main(verbosity=2)
