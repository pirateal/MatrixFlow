import random
import unittest

from layouts import (ADD_TABLE, add_digits_divmod, add_digits_lookup,
                     pack_six, unpack_six)


class S60LayoutTests(unittest.TestCase):
    def test_all_lookup_table_states(self):
        self.assertEqual(len(ADD_TABLE), 60)
        for a in range(60):
            for b in range(60):
                for carry in (0, 1):
                    digit, carry_out = ADD_TABLE[a][b][carry]
                    total = a + b + carry
                    self.assertEqual((digit, carry_out),
                                     (total % 60, total // 60))

    def test_lookup_matches_reference_random_widths(self):
        rng = random.Random(601234)
        for width in range(1, 129):
            for _ in range(20):
                a = tuple(rng.randrange(60) for _ in range(width))
                b = tuple(rng.randrange(60) for _ in range(width))
                self.assertEqual(add_digits_lookup(a, b),
                                 add_digits_divmod(a, b))

    def test_packed_six_round_trip_all_digits(self):
        digits = tuple(range(60))
        self.assertEqual(unpack_six(pack_six(digits), len(digits)), digits)

    def test_packed_six_round_trip_many_lengths(self):
        rng = random.Random(606060)
        for count in range(1, 258):
            digits = tuple(rng.randrange(60) for _ in range(count))
            packed = pack_six(digits)
            self.assertEqual(len(packed), (count * 6 + 7) // 8)
            self.assertEqual(unpack_six(packed, count), digits)

    def test_reserved_six_bit_codes_rejected(self):
        # 60 is binary 111100; encoded in the high six bits.
        with self.assertRaises(ValueError):
            unpack_six(bytes([60 << 2]), 1)

    def test_bad_padding_rejected(self):
        # One six-bit zero followed by two non-zero padding bits.
        with self.assertRaises(ValueError):
            unpack_six(bytes([0b00000011]), 1)

    def test_bad_lengths_rejected(self):
        with self.assertRaises(ValueError):
            unpack_six(b"", 1)
        with self.assertRaises(ValueError):
            unpack_six(b"\x00\x00", 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
