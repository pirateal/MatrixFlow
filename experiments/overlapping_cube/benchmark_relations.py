"""Small deterministic CPU comparison; timing is descriptive, not a gate."""
import random
import statistics
import time

from relation_overlay import CELL_COUNT, Relation, SparseRelationOverlay


def timed(fn, queries, repeats=5):
    samples = []
    expected = None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = [fn(s, r) for s, r in queries]
        samples.append(time.perf_counter_ns() - start)
        if expected is None:
            expected = result
        else:
            assert result == expected
    return int(statistics.median(samples)), int(max(samples))


def main():
    rng = random.Random(20261225)
    edge_count, query_count = 12000, 500
    edges = [Relation(rng.randrange(CELL_COUNT), rng.randrange(16),
                      rng.randrange(CELL_COUNT)) for _ in range(edge_count)]
    overlay = SparseRelationOverlay(edges)
    queries = [(rng.randrange(CELL_COUNT), rng.randrange(16))
               for _ in range(query_count)]
    scan = timed(overlay.query_scan, queries)
    sorted_lookup = timed(overlay.query_sorted, queries)
    print(f"edges={overlay.edge_count} queries={query_count}")
    print(f"logical_edge_storage={overlay.logical_storage_bits} bits "
          f"({overlay.logical_storage_bits / 8:.1f} bytes; 40 bits/edge)")
    print(f"full_scan median={scan[0]} ns max={scan[1]} ns")
    print(f"sorted_range median={sorted_lookup[0]} ns max={sorted_lookup[1]} ns")
    if sorted_lookup[0]:
        print(f"median_ratio_scan_over_sorted={scan[0] / sorted_lookup[0]:.2f}x")
    print("Note: Python timings include interpreter overhead; not hardware speedup.")


if __name__ == "__main__":
    main()
