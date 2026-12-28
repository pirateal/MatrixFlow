import unittest

from lattice_batch import (
    LatticeResult,
    LatticeTile,
    compute_batch,
    decode_frame,
    encode_request,
)


class LatticeBatchTests(unittest.TestCase):
    def setUp(self):
        self.batch_id = bytes.fromhex("00112233445566778899aabbccddeeff")
        self.tiles = (
            LatticeTile(7, 2, 3, (0, 1, 2, 13, 14, 15), (15, 14, 13, 2, 1, 0)),
            LatticeTile(8, 1, 4, (1, 3, 5, 7), (2, 4, 6, 8)),
        )

    def test_request_round_trip_preserves_fp4_tiles(self):
        frame = encode_request(self.tiles, self.batch_id, 17)
        decoded = decode_frame(frame)
        self.assertFalse(decoded.is_result)
        self.assertEqual(decoded.batch_id, self.batch_id)
        self.assertEqual(decoded.sequence, 17)
        self.assertEqual(decoded.tiles, self.tiles)

    def test_compute_returns_modulo_16_results(self):
        request = encode_request(self.tiles, self.batch_id, 18)
        result = decode_frame(compute_batch(request))
        self.assertTrue(result.is_result)
        self.assertEqual(result.batch_id, self.batch_id)
        self.assertEqual(result.sequence, 18)
        self.assertEqual(
            result.tiles,
            (
                LatticeResult(7, 2, 3, (15, 15, 15, 15, 15, 15)),
                LatticeResult(8, 1, 4, (3, 7, 11, 15)),
            ),
        )

    def test_checksum_covers_header_and_payload(self):
        frame = bytearray(encode_request(self.tiles, self.batch_id, 19))
        frame[24] ^= 0x01
        with self.assertRaisesRegex(ValueError, "checksum"):
            decode_frame(frame)

    def test_truncated_and_trailing_frames_rejected(self):
        frame = encode_request(self.tiles, self.batch_id, 20)
        with self.assertRaises(ValueError):
            decode_frame(frame[:-1])
        with self.assertRaisesRegex(ValueError, "payload length"):
            decode_frame(frame + b"x")

    def test_duplicate_tile_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            encode_request((self.tiles[0], self.tiles[0]), self.batch_id, 21)

    def test_nonzero_odd_value_padding_rejected(self):
        from lattice_batch import _unpack_nibbles
        with self.assertRaisesRegex(ValueError, "padding nibble"):
            _unpack_nibbles(bytes((0x12, 0x31)), 3)

    def test_out_of_range_fp4_values_rejected(self):
        bad = LatticeTile(9, 1, 2, (0, 16), (1, 2))
        with self.assertRaisesRegex(ValueError, "0..15"):
            encode_request((bad,), self.batch_id, 22)


if __name__ == "__main__":
    unittest.main(verbosity=2)
