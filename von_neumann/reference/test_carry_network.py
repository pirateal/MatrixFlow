import unittest
from carry_network import ripple_add4, lookahead_add4, add8_two_groups

class CarryNetworkTests(unittest.TestCase):
    def test_all_four_bit_inputs(self):
        for a in range(16):
            for b in range(16):
                for cin in (0, 1):
                    self.assertEqual(lookahead_add4(a, b, cin), ripple_add4(a, b, cin), (a, b, cin))

    def test_all_eight_bit_inputs(self):
        for a in range(256):
            for b in range(256):
                for cin in (0, 1):
                    expected = a + b + cin
                    value, carry = add8_two_groups(a, b, cin)
                    self.assertEqual(value, expected & 0xFF, (a, b, cin))
                    self.assertEqual(carry, int(expected > 0xFF), (a, b, cin))

if __name__ == "__main__":
    unittest.main()
