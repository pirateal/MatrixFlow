#!/usr/bin/env python3
"""PIL-005 hierarchical projection memory: CPU-only synthetic graph study."""
from __future__ import annotations
import argparse, json, math, platform, statistics, time
from pathlib import Path
from typing import Any
import numpy as np

RELATIONS = 4
CLUSTERS = (8, 16, 32, 64)
SEEDS = (1505, 2605)
ROUTER_DIMS = 16
CROSS_FRACTION = 0.10
QUERIES_PER_RELATION = 8
PATH_STARTS = 8

def make_cluster_ids(n_entities: int, n_clusters: int) -> np.ndarray:
    if n_entities % n_clusters:
        raise ValueError("entity count must be divisible by cluster count")
    return np.arange(n_entities, dtype=np.int32) % n_clusters

def make_clustered_targets(n_entities: int, n_clusters: int, rng: np.random.Generator,
                           cross_fraction: float = CROSS_FRACTION) -> tuple[np.ndarray, int]:
    """Create a bijective relation map with controlled cross-cluster edge swaps."""
    cluster_ids = make_cluster_ids(n_entities, n_clusters)
    members = [np.flatnonzero(cluster_ids == c) for c in range(n_clusters)]
    targets = np.empty(n_entities, dtype=np.int32)
    shuffled = []
    for ids in members:
        targets[ids] = rng.permutation(ids).astype(np.int32)
        shuffled.append(rng.permutation(ids).astype(np.int32))
    desired = int(round(n_entities * cross_fraction))
    desired -= desired % 2
    pointers = [0] * n_clusters
    used_pairs = 0
    for _ in range(desired // 2):
        c1 = int(rng.integers(0, n_clusters))
        c2 = int((c1 + 1 + rng.integers(0, n_clusters - 1)) % n_clusters)
        if pointers[c1] >= len(shuffled[c1]) or pointers[c2] >= len(shuffled[c2]):
            continue
        s1, s2 = int(shuffled[c1][pointers[c1]]), int(shuffled[c2][pointers[c2]])
        pointers[c1] += 1
        pointers[c2] += 1
        targets[s1], targets[s2] = targets[s2], targets[s1]
        used_pairs += 1
    actual_cross = int(np.count_nonzero(cluster_ids != cluster_ids[targets]))
    if actual_cross != used_pairs * 2 or np.unique(targets).size != n_entities:
        raise AssertionError("cross-cluster swaps must preserve a bijection")
    return targets, actual_cross

def memory_layout(n_entities: int, n_clusters: int, code_dims: int,
                  targets_by_relation: np.ndarray) -> dict[str, int]:
    """Fit local fields, router, directory and escape edges inside the flat-field budget."""
    cluster_ids = make_cluster_ids(n_entities, n_clusters)
    cross_edges = int(np.count_nonzero(cluster_ids[None, :] != cluster_ids[targets_by_relation]))
    item = np.dtype(np.complex64).itemsize
    flat_budget = RELATIONS * code_dims * item
    router_bytes = n_clusters * ROUTER_DIMS * item
    directory_bytes = n_entities
    escape_bytes = cross_edges * 12
    available = flat_budget - router_bytes - directory_bytes - escape_bytes
    local_dim = available // (RELATIONS * n_clusters * item)
    if local_dim < 4:
        raise ValueError(f"memory budget too small for {n_clusters} clusters ({local_dim} samples/tile)")
    field_bytes = RELATIONS * n_clusters * local_dim * item
    used = field_bytes + router_bytes + directory_bytes + escape_bytes
    if used > flat_budget:
        raise AssertionError("hierarchical memory exceeds flat-field budget")
    return {
        "flat_budget_bytes": int(flat_budget), "field_dim_per_cluster": int(local_dim),
        "local_field_bytes": int(field_bytes), "router_bytes": int(router_bytes),
        "cluster_directory_bytes": int(directory_bytes), "escape_index_bytes": int(escape_bytes),
        "hierarchical_total_bytes": int(used), "budget_slack_bytes": int(flat_budget - used),
        "cross_edge_count": int(cross_edges),
    }

def make_router(n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    return np.exp(1j * rng.uniform(-np.pi, np.pi, size=(n_clusters, ROUTER_DIMS))).astype(np.complex64)

def encode_escape_index(targets_by_relation: np.ndarray,
                        cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    srcs, rels, tgts = [], [], []
    for rel in range(RELATIONS):
        sources = np.flatnonzero(cluster_ids != cluster_ids[targets_by_relation[rel]])
        if sources.size:
            srcs.append(sources.astype(np.int64))
            rels.append(np.full(sources.size, rel, dtype=np.int64))
            tgts.append(targets_by_relation[rel, sources].astype(np.uint32))
    if not srcs:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    keys = np.concatenate(srcs) * RELATIONS + np.concatenate(rels)
    vals = np.concatenate(tgts)
    order = np.argsort(keys)
    return keys[order].astype(np.uint64), vals[order].astype(np.uint32)

def build_flat_fields(codes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    fields = np.empty((RELATIONS, codes.shape[1]), dtype=np.complex64)
    source_ids = np.arange(codes.shape[0])
    for rel in range(RELATIONS):
        fields[rel] = np.sum(codes[source_ids] * codes[targets[rel]], axis=0, dtype=np.complex64)
    return fields

def build_local_fields(codes: np.ndarray, targets: np.ndarray, cluster_ids: np.ndarray,
                       local_dim: int) -> np.ndarray:
    n_clusters = int(cluster_ids.max()) + 1
    fields = np.zeros((RELATIONS, n_clusters, local_dim), dtype=np.complex64)
    source_ids = np.arange(codes.shape[0])
    for cluster in range(n_clusters):
        start, stop = cluster * local_dim, (cluster + 1) * local_dim
        in_cluster = source_ids[cluster_ids == cluster]
        for rel in range(RELATIONS):
            local_sources = in_cluster[cluster_ids[targets[rel, in_cluster]] == cluster_ids[in_cluster]]
            if local_sources.size:
                local_targets = targets[rel, local_sources]
                fields[rel, cluster] = np.sum(
                    codes[local_sources, start:stop] * codes[local_targets, start:stop],
                    axis=0, dtype=np.complex64)
    return fields

def lookup_escape(source_ids: np.ndarray, relations: np.ndarray,
                  keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    query_keys = source_ids.astype(np.uint64) * RELATIONS + relations.astype(np.uint64)
    positions = np.searchsorted(keys, query_keys)
    found = positions < keys.size
    safe = np.minimum(positions, max(keys.size - 1, 0))
    if keys.size:
        found &= keys[safe] == query_keys
        out = np.full(source_ids.size, -1, dtype=np.int32)
        out[found] = values[safe[found]].astype(np.int32)
    else:
        found[:] = False
        out = np.full(source_ids.size, -1, dtype=np.int32)
    return out, found

def retrieve_flat_batch(source_ids: np.ndarray, relations: np.ndarray,
                        codes: np.ndarray, fields: np.ndarray) -> np.ndarray:
    predicted = np.empty(source_ids.size, dtype=np.int32)
    for rel in np.unique(relations):
        take = np.flatnonzero(relations == rel)
        recovered = np.conjugate(codes[source_ids[take]]) * fields[int(rel)]
        scores = np.abs(recovered @ np.conjugate(codes.T))
        predicted[take] = np.argmax(scores, axis=1).astype(np.int32)
    return predicted

def retrieve_hier_batch(source_ids: np.ndarray, relations: np.ndarray, codes: np.ndarray,
                        local_fields: np.ndarray, router: np.ndarray,
                        entity_router_codes: np.ndarray, cluster_ids: np.ndarray,
                        nodes_by_cluster: list[np.ndarray], local_dim: int,
                        escape_keys: np.ndarray, escape_values: np.ndarray,
                        router_noise: float = 0.0,
                        rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.full(source_ids.size, -1, dtype=np.int32)
    # Router input is read from the entity query code; source ID is not used to choose a route.
    route_queries = entity_router_codes[source_ids].copy()
    if router_noise and rng is not None:
        noise = (rng.normal(0.0, router_noise, route_queries.shape) +
                 1j * rng.normal(0.0, router_noise, route_queries.shape)).astype(np.complex64)
        route_queries += noise
    route_scores = np.abs(router @ np.conjugate(route_queries.T))
    routed = np.argmax(route_scores, axis=0).astype(np.int32)
    escaped, is_escape = lookup_escape(source_ids, relations, escape_keys, escape_values)
    predicted[is_escape] = escaped[is_escape]
    for cluster in range(router.shape[0]):
        take = np.flatnonzero((routed == cluster) & ~is_escape)
        if not take.size:
            continue
        start, stop = cluster * local_dim, (cluster + 1) * local_dim
        for rel in np.unique(relations[take]):
            sub = take[relations[take] == rel]
            recovered = np.conjugate(codes[source_ids[sub], start:stop]) * local_fields[int(rel), cluster]
            candidates = nodes_by_cluster[cluster]
            scores = np.abs(recovered @ np.conjugate(codes[candidates, start:stop].T))
            predicted[sub] = candidates[np.argmax(scores, axis=1)]
    return predicted, routed

def make_paths(targets: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    starts = rng.choice(targets.shape[1], size=PATH_STARTS, replace=False).astype(np.int32)
    rel_sequences = rng.integers(0, RELATIONS, size=(4, PATH_STARTS), dtype=np.int32)
    return {"starts": starts.tolist(), "relations": rel_sequences.tolist()}

def evaluate_path_exact(path_case: dict[str, Any], targets: np.ndarray, codes: np.ndarray,
                        flat_fields: np.ndarray | None = None,
                        local_fields: np.ndarray | None = None,
                        router: np.ndarray | None = None,
                        entity_router_codes: np.ndarray | None = None,
                        cluster_ids: np.ndarray | None = None,
                        nodes_by_cluster: list[np.ndarray] | None = None,
                        local_dim: int = 0, escape_keys: np.ndarray | None = None,
                        escape_values: np.ndarray | None = None) -> dict[str, float]:
    starts = np.asarray(path_case["starts"], dtype=np.int32)
    rel_sequences = np.asarray(path_case["relations"], dtype=np.int32)
    current, true_current = starts.copy(), starts.copy()
    exact_so_far = np.ones(starts.size, dtype=bool)
    results = {}
    for depth in range(1, 5):
        rels = rel_sequences[depth - 1]
        truth = targets[rels, true_current]
        if flat_fields is not None:
            pred = retrieve_flat_batch(current, rels, codes, flat_fields)
        else:
            assert local_fields is not None and router is not None and entity_router_codes is not None and cluster_ids is not None
            assert nodes_by_cluster is not None and escape_keys is not None and escape_values is not None
            pred, _ = retrieve_hier_batch(
                current, rels, codes, local_fields, router, entity_router_codes, cluster_ids,
                nodes_by_cluster, local_dim, escape_keys, escape_values)
        exact_so_far &= pred == truth
        current, true_current = pred, truth
        results[f"{depth}_hop_exact_pct"] = float(np.mean(exact_so_far) * 100.0)
    return results

def median_timed(fn, repeats: int = 2) -> tuple[Any, float]:
    durations, result = [], None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = fn()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return result, float(statistics.median(durations))

def evaluate_configuration(n_entities: int, n_clusters: int, seed: int,
                           codes: np.ndarray, router_seed: int) -> dict[str, Any]:
    cluster_ids = make_cluster_ids(n_entities, n_clusters)
    nodes_by_cluster = [np.flatnonzero(cluster_ids == c).astype(np.int32) for c in range(n_clusters)]
    targets, cross_counts = np.empty((RELATIONS, n_entities), dtype=np.int32), []
    for rel in range(RELATIONS):
        targets[rel], count = make_clustered_targets(
            n_entities, n_clusters, np.random.default_rng(seed + 1009 * (rel + 1) + n_clusters * 19))
        cross_counts.append(count)

    # Flat baseline uses the whole field volume. Hierarchy must fit within this same budget.
    flat_fields, flat_build_ms = median_timed(lambda: build_flat_fields(codes, targets))
    flat_field_bytes = RELATIONS * codes.shape[1] * np.dtype(np.complex64).itemsize
    layout = memory_layout(n_entities, n_clusters, codes.shape[1], targets)
    local_dim = layout["field_dim_per_cluster"]
    local_fields, local_build_ms = median_timed(
        lambda: build_local_fields(codes, targets, cluster_ids, local_dim))
    router = make_router(n_clusters, np.random.default_rng(router_seed + n_clusters))
    entity_router_codes = router[cluster_ids].copy()
    escape_keys, escape_values = encode_escape_index(targets, cluster_ids)
    if escape_keys.size * 12 != layout["escape_index_bytes"]:
        raise AssertionError("escape-index byte accounting mismatch")

    query_rng = np.random.default_rng(seed + 8000 + n_clusters)
    query_ids = np.concatenate([
        query_rng.choice(n_entities, size=QUERIES_PER_RELATION, replace=False)
        for _ in range(RELATIONS)]).astype(np.int32)
    query_relations = np.repeat(np.arange(RELATIONS, dtype=np.int32), QUERIES_PER_RELATION)
    true_targets = targets[query_relations, query_ids]
    flat_pred, flat_ms = median_timed(
        lambda: retrieve_flat_batch(query_ids, query_relations, codes, flat_fields))
    router_rng = np.random.default_rng(seed + 9000 + n_clusters)
    def run_hier():
        return retrieve_hier_batch(
            query_ids, query_relations, codes, local_fields, router, entity_router_codes, cluster_ids,
            nodes_by_cluster, local_dim, escape_keys, escape_values,
            router_noise=0.10, rng=router_rng)
    (hier_pred, routed), hier_ms = median_timed(run_hier)
    route_accuracy = float(np.mean(routed == cluster_ids[query_ids]) * 100.0)
    cross_query = cluster_ids[query_ids] != cluster_ids[true_targets]
    avg_scan = float(np.mean(np.where(cross_query, 0.0, n_entities / n_clusters)))
    router_read_bytes = router.nbytes + ROUTER_DIMS * np.dtype(np.complex64).itemsize + 1
    bytes_per_local_query = router_read_bytes + (
        2 * local_dim + (n_entities // n_clusters) * local_dim) * np.dtype(np.complex64).itemsize
    escape_probe_bytes = max(1, math.ceil(math.log2(max(escape_keys.size, 2)))) * 12
    hier_bytes_per_query = float(np.mean(np.where(
        cross_query, router_read_bytes + escape_probe_bytes, bytes_per_local_query)))
    flat_bytes_per_query = float(
        (2 * codes.shape[1] + n_entities * codes.shape[1]) * np.dtype(np.complex64).itemsize)

    sparse_table = targets.T.copy()
    sparse_pred, sparse_ms = median_timed(lambda: sparse_table[query_ids, query_relations])
    paths = make_paths(targets, np.random.default_rng(seed + 12000 + n_clusters))
    flat_paths = evaluate_path_exact(paths, targets, codes, flat_fields=flat_fields)
    hier_paths = evaluate_path_exact(
        paths, targets, codes, local_fields=local_fields, router=router,
        entity_router_codes=entity_router_codes, cluster_ids=cluster_ids,
        nodes_by_cluster=nodes_by_cluster, local_dim=local_dim,
        escape_keys=escape_keys, escape_values=escape_values)

    if layout["hierarchical_total_bytes"] > layout["flat_budget_bytes"]:
        raise AssertionError("hierarchical storage exceeds flat budget")
    return {
        "entities": n_entities, "clusters": n_clusters, "seed": seed,
        "cross_edge_fraction_pct": float(sum(cross_counts) / (RELATIONS * n_entities) * 100.0),
        "flat": {
            "known_top1_pct": float(np.mean(flat_pred == true_targets) * 100.0),
            "candidate_scan_mean": float(n_entities),
            "estimated_bytes_accessed_per_query": flat_bytes_per_query,
            "median_batch_ms": flat_ms, "build_median_ms": flat_build_ms,
            "field_bytes": int(flat_field_bytes), "path_exact": flat_paths},
        "hierarchical": {
            "known_top1_pct": float(np.mean(hier_pred == true_targets) * 100.0),
            "router_top1_pct": route_accuracy, "candidate_scan_mean": avg_scan,
            "estimated_bytes_accessed_per_query": hier_bytes_per_query,
            "median_batch_ms": hier_ms, "build_median_ms": local_build_ms,
            "path_exact": hier_paths, **layout},
        "sparse_exact_baseline": {
            "known_top1_pct": float(np.mean(sparse_pred == true_targets) * 100.0),
            "median_batch_ms": sparse_ms, "bytes": int(sparse_table.nbytes),
            "candidate_scan_mean": 1.0},
        "shared_entity_codebook_bytes": int(codes.nbytes + entity_router_codes.nbytes),
    }

def run_shard(shard_index: int, arch: str, output_dir: Path) -> dict[str, Any]:
    if shard_index not in (0, 1):
        raise ValueError("shard index must be 0 or 1")
    if arch not in ("x86_64", "aarch64"):
        raise ValueError("architecture must be x86_64 or aarch64")
    seed = SEEDS[shard_index]
    graphs = []
    for n_entities, code_dims in ((512, 3072), (2048, 6144)):
        data_rng = np.random.default_rng(seed + n_entities * 7)
        phase = data_rng.uniform(-np.pi, np.pi, size=(n_entities, code_dims)).astype(np.float32)
        codes = np.exp(1j * phase).astype(np.complex64)
        for n_clusters in CLUSTERS:
            graphs.append(evaluate_configuration(
                n_entities, n_clusters, seed, codes, seed + 17000))
    report = {
        "schema": "matrixflow.pil005.hierarchical.v1", "arch": arch,
        "shard": shard_index, "seed": seed, "python": platform.python_version(),
        "numpy": np.__version__, "cpu": platform.processor() or platform.machine(),
        "graphs": graphs}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"pil005-{arch}-{shard_index}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("pil005-results"))
    args = parser.parse_args()
    report = run_shard(args.shard_index, args.arch, args.output_dir)
    print(json.dumps({"arch": report["arch"], "shard": report["shard"], "graphs": len(report["graphs"])}))

if __name__ == "__main__":
    main()
