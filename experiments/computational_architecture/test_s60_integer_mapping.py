import random
import unittest

from s60_integer_mapping import (
    MAPPING_ID,
    decode_canonical_unsigned_be,
    encode_canonical_unsigned_be,
    make_unsigned_integer_s60_mapping_registry,
    s60_to_unsigned_be,
    unsigned_be_to_s60,
)
from s60_unsigned_add import encode_integer


class UnsignedIntegerS60MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = make_unsigned_integer_s60_mapping_registry()

    def test_mapping_declares_bijection_and_executable_inverse(self):
        descriptor = self.registry.describe(MAPPING_ID)
        self.assertTrue(descriptor.properties.bijective)
        self.assertTrue(descriptor.properties.injective)
        self.assertTrue(descriptor.properties.surjective)
        self.assertFalse(descriptor.properties.lossy)
        self.assertTrue(descriptor.properties.inverse_available)

    def test_known_base60_boundaries(self):
        fixtures = {
            0: (0,),
            1: (1,),
            59: (59,),
            60: (1, 0),
            61: (1, 1),
            3599: (59, 59),
            3600: (1, 0, 0),
            216000: (1, 0, 0, 0),
        }
        for integer, digits in fixtures.items():
            with self.subTest(integer=integer):
                source = encode_canonical_unsigned_be(integer)
                mapped = self.registry.map(MAPPING_ID, source)
                self.assertEqual(tuple(mapped), digits)
                self.assertEqual(self.registry.invert(MAPPING_ID, mapped), source)

    def test_exhaustive_round_trip_first_100000_nonnegative_integers(self):
        for value in range(100_000):
            source = encode_canonical_unsigned_be(value)
            mapped = self.registry.map(MAPPING_ID, source)
            self.assertEqual(mapped, bytes(encode_integer(value)))
            self.assertEqual(self.registry.invert(MAPPING_ID, mapped), source)

    def test_deterministic_large_integer_round_trips(self):
        rng = random.Random(0x5A60)
        values = [0, 2**64 - 1, 2**128, 2**1024 - 1, 2**4096 + 123456789]
        values.extend(rng.getrandbits(bits) for bits in (257, 511, 1023, 2048, 4095))
        for value in values:
            with self.subTest(bit_length=value.bit_length()):
                source = encode_canonical_unsigned_be(value)
                mapped = unsigned_be_to_s60(source)
                self.assertEqual(s60_to_unsigned_be(mapped), source)
                self.assertEqual(decode_canonical_unsigned_be(source), value)

    def test_noncanonical_integer_byte_encodings_are_rejected(self):
        for payload in (b"", b"\\x00\\x00", b"\\x00\\x01"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    unsigned_be_to_s60(payload)

    def test_noncanonical_or_invalid_s60_sequences_are_rejected(self):
        for payload in (b"", b"\\x00\\x00", b"\\x3c", b"\\xff"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    s60_to_unsigned_be(payload)

    def test_wrong_payload_types_are_rejected(self):
        with self.assertRaises(TypeError):
            unsigned_be_to_s60(bytearray(b"\\x01"))
        with self.assertRaises(TypeError):
            s60_to_unsigned_be(bytearray(b"\\x01"))

    def test_zero_has_one_canonical_encoding(self):
        self.assertEqual(encode_canonical_unsigned_be(0), b"\\x00")
        self.assertEqual(unsigned_be_to_s60(b"\\x00"), b"\\x00")
        self.assertEqual(s60_to_unsigned_be(b"\\x00"), b"\\x00")


if __name__ == "__main__":
    unittest.main()
