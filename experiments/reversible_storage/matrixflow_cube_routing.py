"""Explicit cube-to-cube routing for MatrixFlow's 8-bit selector experiment."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json
from pathlib import Path
try:
    from .matrixflow_lattice_reconstruction import MatrixFlowLattice, OUTPUT_MASK, REQUEST_BITS
except ImportError:
    from matrixflow_lattice_reconstruction import MatrixFlowLattice, OUTPUT_MASK, REQUEST_BITS

@dataclass(frozen=True)
class Cube:
    cube_id: int
    level: int
    zero_exit: int | None
    one_exit: int | None
    transform_mask: int

@dataclass(frozen=True)
class RouteResult:
    request: int
    output: int
    visited_cubes: tuple[int, ...]
    decisions: tuple[int, ...]
    selector_bits: int
    hops: int
    @property
    def digest(self) -> str:
        return hashlib.sha256(self.output.to_bytes(8, "little")).hexdigest()

class CubeRouteFabric:
    """Eight binary decision cubes; each conditionally applies a shared mask."""
    def __init__(self) -> None:
        lattice = MatrixFlowLattice()
        self.cubes = tuple(Cube(i, i, i + 1 if i < 7 else None,
                                i + 1 if i < 7 else None, lattice.basis[i])
                           for i in range(REQUEST_BITS))
    @property
    def shared_transform_bytes(self) -> int:
        return len(self.cubes) * 8
    def route(self, request: int) -> RouteResult:
        if type(request) is not int or not 0 <= request < 256:
            raise ValueError("request must be an unsigned 8-bit integer")
        state, current = 0, 0
        visited, decisions = [], []
        while current is not None:
            cube = self.cubes[current]
            bit = (request >> cube.level) & 1
            visited.append(cube.cube_id); decisions.append(bit)
            if bit: state ^= cube.transform_mask
            current = cube.one_exit if bit else cube.zero_exit
        return RouteResult(request, state & OUTPUT_MASK, tuple(visited),
                           tuple(decisions), REQUEST_BITS, len(visited))
    def enumerate_all(self) -> tuple[RouteResult, ...]:
        return tuple(self.route(i) for i in range(256))

def benchmark_summary() -> dict[str, object]:
    fabric = CubeRouteFabric()
    results = fabric.enumerate_all()
    unique = len({r.output for r in results})
    return {
        "architecture": "eight-stage-binary-cube-route",
        "requests": len(results), "unique_outputs": unique,
        "cube_count": len(fabric.cubes), "decisions_per_request": 8,
        "route_hops": sorted({r.hops for r in results}),
        "selector_bits_per_request": 8, "selector_bytes_per_request": 1,
        "shared_transform_bytes": fabric.shared_transform_bytes,
        "direct_output_table_bytes": 256 * 8,
        "shared_storage_reduction": (256 * 8) // fabric.shared_transform_bytes,
        "all_routes_visit_all_cubes": all(r.visited_cubes == tuple(range(8)) for r in results),
        "all_outputs_unique": unique == 256,
        "output_sha256": hashlib.sha256(b"".join(r.output.to_bytes(8, "little") for r in results)).hexdigest(),
        "route_sha256": hashlib.sha256(json.dumps(
            [(r.request, r.visited_cubes, r.decisions, r.output) for r in results],
            separators=(",", ":")).encode()).hexdigest(),
    }

def write_report(path: str) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(benchmark_summary(), sort_keys=True, indent=2) + "\n")

if __name__ == "__main__":
    print(json.dumps(benchmark_summary(), sort_keys=True, indent=2))
