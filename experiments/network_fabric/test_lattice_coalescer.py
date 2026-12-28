import unittest

from lattice_batch import LatticeTile
from lattice_coalescer import AdaptiveLatticeCoalescer, estimate_request_frame_bytes


def make_tile(tile_id, rows=8, cols=8, seed=0):
    count = rows * cols
    return LatticeTile(
        tile_id,
        rows,
        cols,
        tuple((seed + i) & 15 for i in range(count)),
        tuple((seed * 3 + i * 5) & 15 for i in range(count)),
    )


class LatticeCoalescerTests(unittest.TestCase):
    def test_32_tiles_coalesce_to_one_batch_in_order(self):
        tiles = tuple(make_tile(i, seed=i) for i in range(32))
        coalescer = AdaptiveLatticeCoalescer(max_tiles=32)
        batches = coalescer.coalesce(tiles)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].tiles, tiles)
        self.assertEqual(batches[0].flush_reason, "tile-limit")

    def test_tile_count_limit_splits_without_loss_or_reordering(self):
        tiles = tuple(make_tile(i) for i in range(9))
        coalescer = AdaptiveLatticeCoalescer(max_tiles=4)
        batches = coalescer.coalesce(tiles)
        self.assertEqual([len(batch.tiles) for batch in batches], [4, 4, 1])
        self.assertEqual(
            tuple(tile for batch in batches for tile in batch.tiles), tiles
        )

    def test_byte_limit_flushes_before_exceeding_budget(self):
        tile = make_tile(1)
        one_tile_bytes = estimate_request_frame_bytes(tile)
        coalescer = AdaptiveLatticeCoalescer(
            max_tiles=20,
            max_frame_bytes=72 + 2 * (one_tile_bytes - 72) + 1,
        )
        batches = coalescer.coalesce(tuple(make_tile(i) for i in range(5)))
        self.assertEqual([len(batch.tiles) for batch in batches], [2, 2, 1])
        self.assertTrue(
            all(batch.estimated_request_bytes <= coalescer.max_frame_bytes
                for batch in batches)
        )

    def test_latency_deadline_flushes_partial_batch(self):
        coalescer = AdaptiveLatticeCoalescer(
            max_tiles=10, max_queue_delay_ms=5
        )
        self.assertEqual(coalescer.add(make_tile(1), now=1.0), ())
        emitted = coalescer.add(make_tile(2), now=1.006)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].tiles, (make_tile(1),))
        self.assertEqual(emitted[0].flush_reason, "latency-deadline")
        self.assertEqual(coalescer.pending_tiles, 1)

    def test_duplicate_tile_id_starts_a_new_batch(self):
        tile = make_tile(7)
        other = make_tile(8)
        coalescer = AdaptiveLatticeCoalescer(max_tiles=8)
        self.assertEqual(coalescer.add(tile, now=0), ())
        emitted = coalescer.add(tile, now=0.001)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].tiles, (tile,))
        self.assertEqual(emitted[0].flush_reason, "duplicate-tile-id")
        tail = coalescer.flush(now=0.002)
        self.assertEqual(tail.tiles, (tile,))

    def test_oversized_single_tile_is_rejected(self):
        tile = make_tile(1, rows=16, cols=16)
        coalescer = AdaptiveLatticeCoalescer(
            max_tiles=8, max_frame_bytes=150
        )
        with self.assertRaisesRegex(ValueError, "single tile"):
            coalescer.add(tile, now=0)

    def test_default_policy_allows_up_to_128_tiles(self):
        coalescer = AdaptiveLatticeCoalescer()
        self.assertEqual(coalescer.max_tiles, 128)
        self.assertEqual(coalescer.max_frame_bytes, 64 * 1024)
        self.assertEqual(coalescer.max_queue_delay_ms, 5.0)

    def test_invalid_tile_does_not_flush_due_pending_batch(self):
        coalescer = AdaptiveLatticeCoalescer(
            max_tiles=8, max_frame_bytes=150, max_queue_delay_ms=5
        )
        first = make_tile(1)
        too_large = make_tile(2, rows=16, cols=16)
        coalescer.add(first, now=1.0)
        with self.assertRaisesRegex(ValueError, "single tile"):
            coalescer.add(too_large, now=1.010)
        self.assertEqual(coalescer.pending_tiles, 1)
        flushed = coalescer.flush(now=1.010)
        self.assertEqual(flushed.tiles, (first,))

    def test_zero_delay_flushes_on_next_add(self):
        coalescer = AdaptiveLatticeCoalescer(
            max_tiles=8, max_queue_delay_ms=0
        )
        self.assertEqual(coalescer.add(make_tile(1), now=0), ())
        emitted = coalescer.add(make_tile(2), now=0)
        self.assertEqual(emitted[0].tiles, (make_tile(1),))
        self.assertEqual(emitted[0].flush_reason, "latency-deadline")


if __name__ == "__main__":
    unittest.main(verbosity=2)
