"""Exhaustive tests for MatrixFlow cube routing."""
from matrixflow_cube_routing import CubeRouteFabric, benchmark_summary

def test_all_routes():
    fabric = CubeRouteFabric()
    results = fabric.enumerate_all()
    assert len(results) == 256
    assert len({r.output for r in results}) == 256
    assert all(r.hops == 8 and r.visited_cubes == tuple(range(8)) for r in results)
    assert all(len(r.decisions) == 8 for r in results)

def test_matches_basis_model():
    from matrixflow_lattice_reconstruction import MatrixFlowLattice
    fabric, lattice = CubeRouteFabric(), MatrixFlowLattice()
    for request in range(256):
        assert fabric.route(request).output == lattice.reconstruct(request).output

def test_invalid_requests():
    fabric = CubeRouteFabric()
    for value in (-1, 256, True, 1.0, "1"):
        try: fabric.route(value)
        except ValueError: pass
        else: raise AssertionError(f"accepted invalid request: {value!r}")

def test_report():
    r = benchmark_summary()
    assert r["unique_outputs"] == 256 and r["selector_bytes_per_request"] == 1
    assert r["shared_transform_bytes"] == 64 and r["shared_storage_reduction"] == 32
    assert r["all_routes_visit_all_cubes"] and r["all_outputs_unique"]

if __name__ == "__main__":
    for fn in (test_all_routes, test_matches_basis_model, test_invalid_requests, test_report):
        fn(); print("PASS", fn.__name__)
