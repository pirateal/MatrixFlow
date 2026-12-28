import unittest

from expert_residency_sim import simulate_lru


class ExpertResidencyTests(unittest.TestCase):
    def test_repeated_route_hits_after_first_load(self):
        report = simulate_lru([[1, 2], [1, 2]], capacity=2, expert_bytes=100)
        self.assertEqual(report["hits"], 2)
        self.assertEqual(report["misses"], 2)
        self.assertEqual(report["evictions"], 0)
        self.assertEqual(report["modelled_backing_payload_bytes"], 200)

    def test_lru_eviction_order(self):
        report = simulate_lru([[1, 2], [1, 3], [2]], capacity=2, expert_bytes=10)
        self.assertEqual(report["hits"], 1)
        self.assertEqual(report["misses"], 4)
        self.assertEqual(report["evictions"], 2)
        self.assertEqual(report["final_resident_expert_ids_lru_to_mru"], [3, 2])

    def test_capacity_cannot_exceed_unique_experts(self):
        routes = [[0, 1, 2], [0, 1, 2]]
        small = simulate_lru(routes, capacity=2, expert_bytes=8)
        large = simulate_lru(routes, capacity=3, expert_bytes=8)
        self.assertEqual(large["misses"], 3)
        self.assertLessEqual(large["misses"], small["misses"])

    def test_invalid_capacity_rejected(self):
        with self.assertRaises(ValueError):
            simulate_lru([[1]], capacity=0, expert_bytes=8)


if __name__ == "__main__":
    unittest.main()
