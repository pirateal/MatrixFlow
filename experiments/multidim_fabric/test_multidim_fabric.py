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


if __name__ == "__main__":
    unittest.main()
