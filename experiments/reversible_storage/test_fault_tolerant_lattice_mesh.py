try:
    from .fault_tolerant_lattice_mesh import FaultTolerantLatticeMesh, NoAvailableRoute, benchmark_summary
    from .matrixflow_lattice_reconstruction import MatrixFlowLattice
except ImportError:
    from fault_tolerant_lattice_mesh import FaultTolerantLatticeMesh, NoAvailableRoute, benchmark_summary
    from matrixflow_lattice_reconstruction import MatrixFlowLattice


def test_exhaustive_single_fault_matrix():
    mesh = FaultTolerantLatticeMesh()
    reference = MatrixFlowLattice()
    for request in range(256):
        expected = reference.reconstruct(request).output
        assert mesh.route(request)["output"] == expected
        for cube in range(4):
            result = mesh.route(request, failed_cubes=(cube,))
            assert result["output"] == expected
            assert result["standby_recomputations"] == 1
        for link in ("top", "right", "bottom", "left"):
            result = mesh.route(request, failed_links=(link,))
            assert result["output"] == expected
            assert result["rerouted"] and result["link_hops"] == 3
        for cube in range(4):
            for link in ("top", "right", "bottom", "left"):
                result = mesh.route(request, failed_cubes=(cube,), failed_links=(link,))
                assert result["output"] == expected
                assert result["standby_recomputations"] == 1 and result["rerouted"]


def test_no_route_with_two_failed_links():
    mesh = FaultTolerantLatticeMesh()
    for pair in (("top", "bottom"), ("left", "right"), ("top", "right")):
        try:
            mesh.route(17, failed_links=pair)
        except NoAvailableRoute:
            pass
        else:
            raise AssertionError(f"expected no route for {pair}")


def test_invalid_inputs():
    mesh = FaultTolerantLatticeMesh()
    for request in (-1, 256, True, 1.0, "1"):
        try:
            mesh.route(request)
        except ValueError:
            pass
        else:
            raise AssertionError(request)
    for cubes, links in (((4,), ()), ((0, 0), ()), ((), ("bad",)), ((), ("top", "top"))):
        try:
            mesh.route(0, cubes, links)
        except ValueError:
            pass
        else:
            raise AssertionError((cubes, links))


def test_report():
    report = benchmark_summary()
    assert report["requests"] == report["unique_outputs"] == 256
    assert report["total_verified_scenarios"] == 6400
    assert report["all_fault_scenarios_exact"]
    assert report["available_spanning_trees"] == 4
    assert report["link_hops_per_successful_route"] == 3


if __name__ == "__main__":
    for test in (test_exhaustive_single_fault_matrix, test_no_route_with_two_failed_links, test_invalid_inputs, test_report):
        test()
        print("PASS", test.__name__)
