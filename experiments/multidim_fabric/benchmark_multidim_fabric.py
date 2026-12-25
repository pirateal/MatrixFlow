"""Reproducible CPU comparison of calculation and knowledge-fabric lookup modes.

Timings are descriptive, not CI pass/fail thresholds. All successful modes are
checked against deterministic reference values before they are timed.
"""
from __future__ import annotations

import json
import pickle
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matrixflow_multidim_fabric import MultidimensionalKnowledgeFabric

CONTEXT = "benchmark-v1"
SIZES = (64, 256, 1024)
QUERY_COUNT = 400
SEED = 20261225


def coordinate(index: int, salt: int) -> tuple[int, ...]:
    return (
        index, (index * 7 + salt) % 31, (index * 11 + salt) % 29,
        (index * 13 + salt) % 23, (index * 17 + salt) % 19,
        (index * 19 + salt) % 17,
    )


def reference_value(coord: tuple[int, ...]) -> int:
    # Deliberately small deterministic function; this is a baseline, not a model.
    return sum((axis + 1) * (position + 3) for position, axis in enumerate(coord))


def percentile95(values: list[int]) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]


def timed_ns(operation, queries: list[tuple[int, ...]]) -> dict:
    for query in queries[: min(20, len(queries))]:
        operation(query)
    samples = []
    for query in queries:
        start = time.perf_counter_ns()
        operation(query)
        samples.append(time.perf_counter_ns() - start)
    return {
        "median_ns_per_request": int(statistics.median(samples)),
        "p95_ns_per_request": percentile95(samples),
        "mean_ns_per_request": int(statistics.mean(samples)),
        "requests": len(samples),
    }


def run_size(size: int, rng: random.Random) -> dict:
    coords = [coordinate(i, 0) for i in range(size)]
    queries = [coords[rng.randrange(size)] for _ in range(QUERY_COUNT)]
    expected = {coord: reference_value(coord) for coord in coords}

    flat = dict(expected)
    direct_fabric = MultidimensionalKnowledgeFabric()
    hierarchy_fabric = MultidimensionalKnowledgeFabric()
    hierarchy_linear_fabric = MultidimensionalKnowledgeFabric(use_hierarchy_index=False)
    composition_fabric = MultidimensionalKnowledgeFabric()
    routing_fabric = MultidimensionalKnowledgeFabric()

    component_a = {}
    component_b = {}
    targets = {}
    route_sources = {}
    for i, coord in enumerate(coords):
        value = expected[coord]
        direct_fabric.add_answer(coord, CONTEXT, value)
        pattern = (coord[0], None, None, None, None, None)
        hierarchy_fabric.add_hierarchical_answer(pattern, CONTEXT, value)
        hierarchy_linear_fabric.add_hierarchical_answer(pattern, CONTEXT, value)

        a = coordinate(i, 101)
        b = coordinate(i, 202)
        target = coordinate(i, 303)
        source = coordinate(i, 404)
        component_a[a] = reference_value(a)
        component_b[b] = reference_value(b)
        composition_fabric.add_answer(a, CONTEXT, component_a[a])
        composition_fabric.add_answer(b, CONTEXT, component_b[b])
        composition_fabric.add_composition(target, (a, b), CONTEXT)
        targets[coord] = target

        routing_fabric.add_answer(target, CONTEXT, (component_a[a], component_b[b]))
        routing_fabric.add_relationship(source, i % 16, target, CONTEXT)
        route_sources[coord] = source

    def direct_lookup(query):
        return flat[query]

    def fabric_direct(query):
        result = direct_fabric.lookup(query, CONTEXT)
        assert result.hit and result.payload == expected[query]
        return result.payload

    def hierarchy_lookup(query):
        result = hierarchy_fabric.lookup(query, CONTEXT)
        assert result.hit and result.payload == expected[query]
        return result.payload

    def hierarchy_linear_lookup(query):
        result = hierarchy_linear_fabric.lookup(query, CONTEXT)
        assert result.hit and result.payload == expected[query]
        return result.payload

    def composition_lookup(query):
        target = targets[query]
        result = composition_fabric.lookup(target, CONTEXT)
        want = (component_a[coordinate(query[0], 101)],
                component_b[coordinate(query[0], 202)])
        assert result.hit and result.payload == want
        return result.payload

    def routed_lookup(query):
        source = route_sources[query]
        result = routing_fabric.lookup(source, CONTEXT)
        want = (component_a[coordinate(query[0], 101)],
                component_b[coordinate(query[0], 202)])
        assert result.hit and result.payload == want and result.hops == 1
        return result.payload

    def calculate(query):
        return reference_value(query)

    # Correctness gate before collecting timing data.
    for query in queries:
        assert direct_lookup(query) == calculate(query)
        assert fabric_direct(query) == calculate(query)
        assert hierarchy_lookup(query) == calculate(query)
        assert hierarchy_linear_lookup(query) == calculate(query)
        assert len(composition_lookup(query)) == 2
        assert len(routed_lookup(query)) == 2

    # Approximate serialized representation sizes; not Python heap or SRAM size.
    serialised = {
        "flat_exact_table_pickle_bytes": len(pickle.dumps(flat, protocol=5)),
        "hierarchy_records_pickle_bytes": len(pickle.dumps(hierarchy_fabric._hierarchy, protocol=5)),
        "hierarchy_index_pickle_bytes": len(pickle.dumps(dict(hierarchy_fabric._hierarchy_index), protocol=5)),
        "composition_records_pickle_bytes": len(pickle.dumps(composition_fabric._compositions, protocol=5)),
        "routing_records_pickle_bytes": len(pickle.dumps(routing_fabric._edges, protocol=5))
            + len(pickle.dumps(routing_fabric._answers, protocol=5)),
    }
    timings = {
        "conventional_calculation": timed_ns(calculate, queries),
        "flat_exact_dict": timed_ns(direct_lookup, queries),
        "fabric_exact_lookup": timed_ns(fabric_direct, queries),
        "fabric_hierarchical_linear_scan": timed_ns(hierarchy_linear_lookup, queries),
        "fabric_hierarchical_indexed": timed_ns(hierarchy_lookup, queries),
        "fabric_composition": timed_ns(composition_lookup, queries),
        "fabric_one_hop_routing": timed_ns(routed_lookup, queries),
    }
    return {
        "stored_records": size,
        "query_count": len(queries),
        "hit_rate": 1.0,
        "correctness": "PASS",
        "timings": timings,
        "serialised_bytes_estimate": serialised,
    }



def run_hierarchy_stress(pattern_count: int, anchor_mode: str, rng: random.Random) -> dict:
    """Compare indexed and scan lookup under balanced/skewed anchors and misses."""
    indexed = MultidimensionalKnowledgeFabric(hierarchy_index_strategy="rarest")
    first_anchor = MultidimensionalKnowledgeFabric(hierarchy_index_strategy="first")
    linear = MultidimensionalKnowledgeFabric(use_hierarchy_index=False)
    domain = 16
    for i in range(pattern_count):
        if anchor_mode == "balanced":
            anchor_axis = i % 6
        elif anchor_mode == "skewed":
            anchor_axis = 0 if i % 10 else (i // 10) % 6
        else:
            raise ValueError("unknown anchor mode")
        anchor_value = (i // 6) % domain
        pattern = [None] * 6
        pattern[anchor_axis] = anchor_value
        # Add a second constraint to create overlapping and selective patterns.
        second_axis = (anchor_axis + 1 + (i % 4)) % 6
        pattern[second_axis] = (i * 7) % domain
        payload = ("pattern-family", anchor_axis, anchor_value, pattern[second_axis])
        indexed.add_hierarchical_answer(pattern, CONTEXT, payload)
        first_anchor.add_hierarchical_answer(pattern, CONTEXT, payload)
        linear.add_hierarchical_answer(pattern, CONTEXT, payload)

    queries = []
    for i in range(QUERY_COUNT):
        coord = tuple(rng.randrange(domain) for _ in range(6))
        # Half the requests use a context with no stored patterns: explicit misses.
        context = CONTEXT if i % 2 == 0 else "absent-context"
        queries.append((coord, context))

    def invoke(fabric, item):
        coord, context = item
        result = fabric.lookup(coord, context)
        return result.hit, result.mode, result.payload

    # Differential correctness gate across every query before timing.
    for item in queries:
        expected = invoke(linear, item)
        assert invoke(indexed, item) == expected
        assert invoke(first_anchor, item) == expected

    def indexed_call(item):
        return invoke(indexed, item)

    def linear_call(item):
        return invoke(linear, item)

    indexed_timing = timed_ns(indexed_call, queries)
    linear_timing = timed_ns(linear_call, queries)
    first_anchor_timing = timed_ns(lambda item: invoke(first_anchor, item), queries)
    hit_count = sum(invoke(indexed, item)[0] for item in queries)
    candidate_counts = [
        indexed.lookup(coord, context).records_visited
        for coord, context in queries
    ]
    candidate_summary = {
        "median_candidates_examined": int(statistics.median(candidate_counts)),
        "p95_candidates_examined": percentile95(candidate_counts),
        "max_candidates_examined": max(candidate_counts),
    }
    return {
        "pattern_count": pattern_count,
        "anchor_distribution": anchor_mode,
        "query_count": len(queries),
        "hit_rate": hit_count / len(queries),
        "indexed_candidate_work": candidate_summary,
        "correctness": "PASS",
        "linear_scan": linear_timing,
        "first_anchor_index": first_anchor_timing,
        "adaptive_rarest_anchor_index": indexed_timing,
        "observed_reduction": round(
            linear_timing["median_ns_per_request"] /
            max(1, indexed_timing["median_ns_per_request"]), 2
        ),
    }


def main() -> None:
    rng = random.Random(SEED)
    report = {
        "benchmark": "MatrixFlow Multidimensional Knowledge Fabric CPU comparison",
        "seed": SEED,
        "python": sys.version.split()[0],
        "method": "single-request perf_counter_ns; warmup; median/p95; correctness checked first",
        "limitations": [
            "CPU runner timing is noisy and not a hardware speedup claim",
            "pickle sizes are serialized-size estimates, not RAM, cache, SRAM, or silicon area",
            "the calculation baseline is a deliberately small six-axis integer function",
            "hierarchy stress compares indexed and linear lookup on identical mixed-hit/miss requests",
            "composition and routing return reusable component tuples, not the scalar calculation result",
        ],
        "results": [run_size(size, rng) for size in SIZES],
        "hierarchy_stress": [
            run_hierarchy_stress(size, mode, rng)
            for size in (256, 1024, 4096)
            for mode in ("balanced", "skewed")
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
