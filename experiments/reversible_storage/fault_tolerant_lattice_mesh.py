"""Fault-tolerant 2x2 MatrixFlow pair-cube mesh model.

Four pair-cubes form a square ring. Four spanning trees are available, each
omitting one ring link. A single failed link is bypassed by selecting a tree
that does not use it. A failed pair-cube is replaced by a standby recomputation
from the shared eight-basis state. This is a deterministic topology/fault
simulation, not a physical network or measured latency benchmark.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

try:
    from .matrixflow_lattice_reconstruction import MatrixFlowLattice
except ImportError:
    from matrixflow_lattice_reconstruction import MatrixFlowLattice

LINKS = {
    "top": (0, 1),
    "right": (1, 3),
    "bottom": (2, 3),
    "left": (0, 2),
}
TREE_ORDER = ("top", "right", "bottom", "left")
CUBE_IDS = (0, 1, 2, 3)


class NoAvailableRoute(RuntimeError):
    """Raised when the remaining links cannot form a supported route."""


class FaultTolerantLatticeMesh:
    def __init__(self):
        self.lattice = MatrixFlowLattice()

    def _validate_failures(self, failed_cubes, failed_links):
        cubes = tuple(failed_cubes)
        links = tuple(failed_links)
        if len(set(cubes)) != len(cubes) or any(type(x) is not int or x not in CUBE_IDS for x in cubes):
            raise ValueError("failed_cubes must contain unique cube IDs 0..3")
        if len(set(links)) != len(links) or any(x not in LINKS for x in links):
            raise ValueError("failed_links must contain unique known link names")
        return set(cubes), set(links)

    def _partial(self, request, cube_id):
        a, b = 2 * cube_id, 2 * cube_id + 1
        pair = (request >> (2 * cube_id)) & 0b11
        return ((self.lattice.basis[a] if pair & 1 else 0) ^
                (self.lattice.basis[b] if pair & 2 else 0))

    def route(self, request, failed_cubes=(), failed_links=()):
        if type(request) is not int or not 0 <= request < 256:
            raise ValueError("request must be an unsigned 8-bit integer")
        down_cubes, down_links = self._validate_failures(failed_cubes, failed_links)

        partials = []
        for cube_id in CUBE_IDS:
            # A standby recomputes exactly the failed cube's two-bit contribution.
            partials.append(self._partial(request, cube_id))

        selected_tree = None
        for omitted in TREE_ORDER:
            candidate = tuple(link for link in TREE_ORDER if link != omitted)
            if down_links.isdisjoint(candidate):
                selected_tree = candidate
                break
        if selected_tree is None:
            raise NoAvailableRoute("no spanning route remains after link failures")

        adjacency = {node: [] for node in CUBE_IDS}
        for link in selected_tree:
            a, b = LINKS[link]
            adjacency[a].append((b, link))
            adjacency[b].append((a, link))

        transmissions = []
        def reduce_tree(node, parent):
            value = partials[node]
            for child, link in adjacency[node]:
                if child == parent:
                    continue
                value ^= reduce_tree(child, node)
                transmissions.append(link)
            return value

        output = reduce_tree(0, None)
        return {
            "request": request,
            "output": output,
            "partials": tuple(partials),
            "selected_tree": selected_tree,
            "transmissions": tuple(transmissions),
            "link_hops": len(transmissions),
            "rerouted": bool(down_links),
            "standby_recomputations": len(down_cubes),
            "failed_cubes": tuple(sorted(down_cubes)),
            "failed_links": tuple(sorted(down_links)),
        }


def benchmark_summary():
    mesh = FaultTolerantLatticeMesh()
    baseline = [mesh.route(r) for r in range(256)]
    expected = [mesh.lattice.reconstruct(r).output for r in range(256)]
    scenarios = 0
    exact = True
    max_standby = 0
    for cubes in ((), (0,), (1,), (2,), (3,)):
        for links in ((), ("top",), ("right",), ("bottom",), ("left",)):
            # Test baseline, each single fault and every cube+link combination.
            if len(cubes) > 1 or len(links) > 1:
                continue
            for request in range(256):
                result = mesh.route(request, cubes, links)
                exact = exact and result["output"] == expected[request]
                max_standby = max(max_standby, result["standby_recomputations"])
                scenarios += 1
    outputs = [item["output"] for item in baseline]
    return {
        "schema_version": 1,
        "mesh": "2x2-square-ring",
        "requests": 256,
        "unique_outputs": len(set(outputs)),
        "available_spanning_trees": 4,
        "single_link_failure_cases": 4 * 256,
        "single_cube_failure_cases": 4 * 256,
        "combined_single_cube_and_link_failure_cases": 16 * 256,
        "total_verified_scenarios": scenarios,
        "all_fault_scenarios_exact": exact,
        "max_standby_recomputations_per_request": max_standby,
        "link_hops_per_successful_route": 3,
        "shared_basis_bytes": 64,
        "output_sha256": hashlib.sha256(
            b"".join(value.to_bytes(8, "little") for value in outputs)
        ).hexdigest(),
        "fault_model": "one failed ring link and/or any one failed pair-cube; standby recomputes from shared basis",
        "limitation": "topology simulation only; no physical network latency, bandwidth, or hardware redundancy measured",
    }


def write_report(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(benchmark_summary(), sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(benchmark_summary(), sort_keys=True, indent=2))
