#!/usr/bin/env python3
import unittest
import numpy as np
from hierarchical_projection_lab import (
    RELATIONS, build_flat_fields, build_local_fields, encode_escape_index,
    make_cluster_ids, make_clustered_targets, memory_layout, retrieve_flat_batch,
    retrieve_hier_batch,
)

class HierarchicalProjectionTests(unittest.TestCase):
    def test_clustered_graph_is_bijective_and_cross_edges_are_explicit(self):
        n, k = 128, 8
        targets, cross = make_clustered_targets(n, k, np.random.default_rng(17), 0.125)
        cluster_ids = make_cluster_ids(n, k)
        self.assertEqual(np.unique(targets).size, n)
        self.assertEqual(cross, np.count_nonzero(cluster_ids != cluster_ids[targets]))
        self.assertEqual(cross, 16)

    def test_equal_budget_layout_accounts_for_router_and_escape(self):
        n, k, dims = 512, 32, 2048
        targets = np.stack([
            make_clustered_targets(n, k, np.random.default_rng(200 + r), 0.10)[0]
            for r in range(RELATIONS)])
        layout = memory_layout(n, k, dims, targets)
        self.assertLessEqual(layout["hierarchical_total_bytes"], layout["flat_budget_bytes"])
        self.assertEqual(layout["hierarchical_total_bytes"],
            layout["local_field_bytes"] + layout["router_bytes"]
            + layout["cluster_directory_bytes"] + layout["escape_index_bytes"])
        self.assertGreaterEqual(layout["field_dim_per_cluster"], 4)

    def test_boundary_edges_are_exact_and_router_uses_query_code(self):
        n, k, dims = 128, 8, 512
        rng = np.random.default_rng(33)
        phase = rng.uniform(-np.pi, np.pi, size=(n, dims)).astype(np.float32)
        codes = np.exp(1j * phase).astype(np.complex64)
        targets = np.stack([
            make_clustered_targets(n, k, np.random.default_rng(500 + r), 0.125)[0]
            for r in range(RELATIONS)])
        cluster_ids = make_cluster_ids(n, k)
        layout = memory_layout(n, k, dims, targets)
        local_dim = layout["field_dim_per_cluster"]
        local_fields = build_local_fields(codes, targets, cluster_ids, local_dim)
        router_phase = rng.uniform(-np.pi, np.pi, size=(k, 16))
        router = np.exp(1j * router_phase).astype(np.complex64)
        entity_router_codes = router[cluster_ids]
        nodes = [np.flatnonzero(cluster_ids == c).astype(np.int32) for c in range(k)]
        keys, values = encode_escape_index(targets, cluster_ids)
        query_ids = np.arange(n, dtype=np.int32)
        relations = np.zeros(n, dtype=np.int32)
        predicted, routed = retrieve_hier_batch(
            query_ids, relations, codes, local_fields, router, entity_router_codes,
            cluster_ids, nodes, local_dim, keys, values,
            router_noise=0.10, rng=np.random.default_rng(71))
        self.assertTrue(np.array_equal(routed, cluster_ids))
        cross = cluster_ids != cluster_ids[targets[0]]
        self.assertTrue(np.array_equal(predicted[cross], targets[0, cross]))
        self.assertTrue(np.all((predicted >= 0) & (predicted < n)))

    def test_flat_reference_returns_valid_entity_ids(self):
        n, dims = 64, 256
        rng = np.random.default_rng(41)
        phase = rng.uniform(-np.pi, np.pi, size=(n, dims)).astype(np.float32)
        codes = np.exp(1j * phase).astype(np.complex64)
        targets = np.stack([
            make_clustered_targets(n, 8, np.random.default_rng(700 + r))[0]
            for r in range(RELATIONS)])
        fields = build_flat_fields(codes, targets)
        ids = np.arange(16, dtype=np.int32)
        rels = np.arange(16, dtype=np.int32) % RELATIONS
        pred = retrieve_flat_batch(ids, rels, codes, fields)
        self.assertEqual(pred.shape, ids.shape)
        self.assertTrue(np.all((pred >= 0) & (pred < n)))

if __name__ == "__main__":
    unittest.main(verbosity=2)
