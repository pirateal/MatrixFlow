import random
import unittest

from relation_overlay import (
    CELL_COUNT, EDGE_BITS, Relation, SparseRelationOverlay,
    decode_coord, dense_adjacency_bits, encode_coord,
)


class RelationOverlayTests(unittest.TestCase):
    def test_coordinate_round_trip(self):
        for xyz in ((0, 0, 0), (63, 63, 63), (1, 2, 3), (17, 42, 9)):
            self.assertEqual(decode_coord(encode_coord(*xyz)), xyz)

    def test_multiple_views_share_same_source_payload(self):
        source = encode_coord(4, 5, 6)
        destinations = [encode_coord(7, 8, 9), encode_coord(10, 11, 12)]
        overlay = SparseRelationOverlay([
            Relation(source, 2, destinations[0]),
            Relation(source, 7, destinations[1]),
        ])
        self.assertEqual(overlay.query_sorted(source, 2), [destinations[0]])
        self.assertEqual(overlay.query_sorted(source, 7), [destinations[1]])
        self.assertEqual(overlay.edge_count, 2)
        self.assertEqual(overlay.logical_storage_bits, 2 * EDGE_BITS)

    def test_sorted_query_matches_full_scan(self):
        rng = random.Random(20261225)
        edges = [Relation(rng.randrange(CELL_COUNT), rng.randrange(16),
                          rng.randrange(CELL_COUNT)) for _ in range(5000)]
        overlay = SparseRelationOverlay(edges)
        for _ in range(500):
            source, relation = rng.randrange(CELL_COUNT), rng.randrange(16)
            self.assertEqual(overlay.query_sorted(source, relation),
                             overlay.query_scan(source, relation))

    def test_duplicates_do_not_create_duplicate_edges(self):
        overlay = SparseRelationOverlay()
        edge = (12345, 9, 54321)
        overlay.add(*edge)
        overlay.add(*edge)
        self.assertEqual(overlay.edge_count, 1)
        self.assertEqual(overlay.query_sorted(edge[0], edge[1]), [edge[2]])

    def test_invalid_edges_rejected(self):
        for values in ((CELL_COUNT, 0, 0), (0, 16, 0), (0, 0, CELL_COUNT)):
            with self.assertRaises(ValueError):
                Relation(*values)

    def test_dense_overlay_capacity_is_explicit(self):
        self.assertEqual(dense_adjacency_bits(1), CELL_COUNT * CELL_COUNT)
        self.assertEqual(dense_adjacency_bits(16), 16 * CELL_COUNT * CELL_COUNT)


if __name__ == "__main__":
    unittest.main()
