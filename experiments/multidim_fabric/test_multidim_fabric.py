import unittest

from matrixflow_multidim_fabric import MultidimensionalKnowledgeFabric


class KnowledgeFabricTests(unittest.TestCase):
    def setUp(self):
        self.fabric = MultidimensionalKnowledgeFabric()
        self.a = (0, 1, 2, 3, 4, 5)
        self.b = (1, 1, 2, 3, 4, 5)
        self.c = (2, 1, 2, 3, 4, 5)
        self.d = (3, 1, 2, 3, 4, 5)

    def test_direct_exact_retrieval(self):
        self.fabric.add_answer(self.a, "cold", "stored-value")
        result = self.fabric.lookup(self.a, "cold")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "direct")
        self.assertEqual(result.payload, "stored-value")
        self.assertEqual(result.hops, 0)

    def test_one_and_multi_hop_routing(self):
        self.fabric.add_relationship(self.a, 2, self.b, "cold")
        self.fabric.add_relationship(self.b, 7, self.c, "cold")
        self.fabric.add_answer(self.c, "cold", {"answer": 47})
        result = self.fabric.lookup(self.a, "cold")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "routed")
        self.assertEqual(result.payload, {"answer": 47})
        self.assertEqual(result.path, (self.a, self.b, self.c))
        self.assertEqual(result.hops, 2)

    def test_context_isolation(self):
        self.fabric.add_relationship(self.a, 1, self.b, "cold")
        self.fabric.add_answer(self.b, "hot", "hot-only")
        result = self.fabric.lookup(self.a, "cold")
        self.assertFalse(result.hit)
        self.assertEqual(result.mode, "miss")

    def test_cycle_terminates_and_unreachable_is_miss(self):
        self.fabric.add_relationship(self.a, 1, self.b, "ctx")
        self.fabric.add_relationship(self.b, 1, self.a, "ctx")
        result = self.fabric.lookup(self.a, "ctx", max_hops=20)
        self.assertFalse(result.hit)
        self.assertEqual(result.mode, "miss")
        self.assertLessEqual(result.records_visited, 2)

    def test_hop_limit_is_respected(self):
        self.fabric.add_relationship(self.a, 1, self.b, "ctx")
        self.fabric.add_relationship(self.b, 1, self.c, "ctx")
        self.fabric.add_answer(self.c, "ctx", "found")
        self.assertFalse(self.fabric.lookup(self.a, "ctx", max_hops=1).hit)
        self.assertTrue(self.fabric.lookup(self.a, "ctx", max_hops=2).hit)

    def test_coordinates_and_fp4_relation_validation(self):
        with self.assertRaises(ValueError):
            self.fabric.add_answer((1, 2), "ctx", "bad")
        with self.assertRaises(ValueError):
            self.fabric.add_relationship(self.a, 16, self.b, "ctx")
        with self.assertRaises(ValueError):
            self.fabric.lookup(self.a, "ctx", max_hops=-1)

    def test_metrics(self):
        self.fabric.add_answer(self.a, "ctx", "direct")
        self.fabric.add_relationship(self.b, 3, self.c, "ctx")
        self.fabric.add_answer(self.c, "ctx", "routed")
        self.fabric.lookup(self.a, "ctx")
        self.fabric.lookup(self.b, "ctx")
        self.fabric.lookup(self.d, "ctx")
        metrics = self.fabric.metrics()
        self.assertEqual(metrics["requests"], 3)
        self.assertEqual(metrics["direct_hits"], 1)
        self.assertEqual(metrics["routed_hits"], 1)
        self.assertEqual(metrics["misses"], 1)
        self.assertGreater(metrics["estimated_payload_bytes"], 0)

    def test_hierarchical_wildcard_lookup(self):
        self.fabric.add_hierarchical_answer(
            (7, None, 2, None, 4, None), "ctx", "shared-substructure",
        )
        query = (7, 99, 2, 88, 4, 77)
        result = self.fabric.lookup(query, "ctx")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "hierarchical")
        self.assertEqual(result.payload, "shared-substructure")

    def test_more_specific_hierarchy_overrides_general_pattern(self):
        self.fabric.add_hierarchical_answer((7, None, None, None, None, None), "ctx", "general")
        self.fabric.add_hierarchical_answer((7, 3, None, None, None, None), "ctx", "specific")
        result = self.fabric.lookup((7, 3, 9, 9, 9, 9), "ctx")
        self.assertEqual(result.payload, "specific")

    def test_conflicting_equal_specificity_is_ambiguous_not_guessed(self):
        self.fabric.add_hierarchical_answer((7, None, 2, None, None, None), "ctx", "left")
        self.fabric.add_hierarchical_answer((7, None, None, 3, None, None), "ctx", "right")
        result = self.fabric.lookup((7, 8, 2, 3, 4, 5), "ctx")
        self.assertFalse(result.hit)
        self.assertEqual(result.mode, "ambiguous")

    def test_indexed_and_linear_hierarchy_match_across_all_anchor_axes(self):
        indexed = MultidimensionalKnowledgeFabric()
        linear = MultidimensionalKnowledgeFabric(use_hierarchy_index=False)
        patterns = [
            (7, None, None, None, None, None),
            (None, 8, None, None, None, None),
            (None, None, 9, None, None, None),
            (None, None, None, 10, None, None),
            (None, None, None, None, 11, None),
            (None, None, None, None, None, 12),
            (7, 8, None, None, None, None),
        ]
        for pattern in patterns:
            payload = ("shared", sum(value is not None for value in pattern))
            indexed.add_hierarchical_answer(pattern, "ctx", payload)
            linear.add_hierarchical_answer(pattern, "ctx", payload)
        for query in (
            (7, 8, 9, 10, 11, 12),
            (7, 0, 0, 0, 0, 0),
            (0, 8, 0, 0, 0, 0),
            (0, 0, 9, 0, 0, 0),
            (0, 0, 0, 10, 0, 0),
            (0, 0, 0, 0, 11, 0),
            (0, 0, 0, 0, 0, 12),
            (99, 99, 99, 99, 99, 99),
        ):
            for context in ("ctx", "other"):
                left = indexed.lookup(query, context)
                right = linear.lookup(query, context)
                self.assertEqual(
                    (left.hit, left.mode, left.payload, left.path, left.hops),
                    (right.hit, right.mode, right.payload, right.path, right.hops),
                )


    def test_indexed_hierarchy_matches_linear_under_random_overlap(self):
        import random

        rng = random.Random(90210)
        indexed = MultidimensionalKnowledgeFabric(hierarchy_index_strategy="rarest")
        first_anchor = MultidimensionalKnowledgeFabric(hierarchy_index_strategy="first")
        linear = MultidimensionalKnowledgeFabric(use_hierarchy_index=False)
        for i in range(300):
            pattern = [None] * 6
            anchor = rng.randrange(6)
            pattern[anchor] = rng.randrange(8)
            # Random extra constraints create overlaps and equal-specificity ties.
            for axis in range(6):
                if axis != anchor and rng.random() < 0.25:
                    pattern[axis] = rng.randrange(8)
            payload = ("payload", rng.randrange(5))
            context = "ctx-a" if i % 3 else "ctx-b"
            indexed.add_hierarchical_answer(pattern, context, payload)
            first_anchor.add_hierarchical_answer(pattern, context, payload)
            linear.add_hierarchical_answer(pattern, context, payload)

        for _ in range(500):
            query = tuple(rng.randrange(8) for _ in range(6))
            context = rng.choice(("ctx-a", "ctx-b", "ctx-missing"))
            left = indexed.lookup(query, context)
            right = linear.lookup(query, context)
            first = first_anchor.lookup(query, context)
            signature = (left.hit, left.mode, left.payload)
            self.assertEqual(signature, (right.hit, right.mode, right.payload))
            self.assertEqual(signature, (first.hit, first.mode, first.payload))

    def test_composition_reassembles_precomputed_components(self):
        self.fabric.add_answer(self.a, "ctx", "component-A")
        self.fabric.add_hierarchical_answer((None, 1, 2, None, None, None), "ctx", "component-B")
        self.fabric.add_composition(self.d, (self.a, self.b), "ctx")
        result = self.fabric.lookup(self.d, "ctx")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "composed")
        self.assertEqual(result.payload, ("component-A", "component-B"))

    def test_composition_miss_does_not_invent_component(self):
        self.fabric.add_answer(self.a, "ctx", "present")
        self.fabric.add_composition(self.d, (self.a, self.b), "ctx")
        result = self.fabric.lookup(self.d, "ctx")
        self.assertFalse(result.hit)
        self.assertEqual(result.mode, "miss")


    def test_explicit_composition_precedes_general_hierarchy_pattern(self):
        self.fabric.add_hierarchical_answer((None, 1, 2, None, None, None), "ctx", "generic")
        self.fabric.add_answer(self.a, "ctx", "piece-A")
        self.fabric.add_answer(self.b, "ctx", "piece-B")
        self.fabric.add_composition(self.d, (self.a, self.b), "ctx")
        result = self.fabric.lookup(self.d, "ctx")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "composed")
        self.assertEqual(result.payload, ("piece-A", "piece-B"))

    def test_relationship_route_can_resolve_composed_destination(self):
        self.fabric.add_answer(self.a, "ctx", "left-piece")
        self.fabric.add_answer(self.b, "ctx", "right-piece")
        self.fabric.add_composition(self.c, (self.a, self.b), "ctx")
        self.fabric.add_relationship(self.d, 6, self.c, "ctx")
        result = self.fabric.lookup(self.d, "ctx")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "routed-composed")
        self.assertEqual(result.payload, ("left-piece", "right-piece"))
        self.assertEqual(result.hops, 1)

    def test_composition_validation(self):
        with self.assertRaises(ValueError):
            self.fabric.add_composition(self.a, (), "ctx")
        with self.assertRaises(ValueError):
            self.fabric.add_composition(self.a, (self.a,), "ctx")
        with self.assertRaises(ValueError):
            self.fabric.add_hierarchical_answer((None,) * 6, "ctx", "global")

    def test_routing_can_resolve_hierarchical_destination(self):
        self.fabric.add_relationship(self.a, 4, self.b, "ctx")
        self.fabric.add_hierarchical_answer((1, 1, None, None, None, None), "ctx", "routed-pattern")
        result = self.fabric.lookup(self.a, "ctx")
        self.assertTrue(result.hit)
        self.assertEqual(result.mode, "routed-hierarchical")
        self.assertEqual(result.payload, "routed-pattern")


if __name__ == "__main__":
    unittest.main()
