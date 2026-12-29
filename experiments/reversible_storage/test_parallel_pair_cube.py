try:
    from .parallel_pair_cube_fabric import ParallelPairCubeFabric,benchmark_summary
    from .matrixflow_lattice_reconstruction import MatrixFlowLattice
except ImportError:
    from parallel_pair_cube_fabric import ParallelPairCubeFabric,benchmark_summary
    from matrixflow_lattice_reconstruction import MatrixFlowLattice

def test_all():
    f=ParallelPairCubeFabric(); ref=MatrixFlowLattice(); rows=f.enumerate_all()
    assert len(rows)==256 and len({r["output"] for r in rows})==256
    for r in rows: assert r["output"]==ref.reconstruct(r["request"]).output
    assert all(len(r["partials"])==4 and len(r["merge_levels"])==2 for r in rows)
def test_invalid():
    f=ParallelPairCubeFabric()
    for x in (-1,256,True,1.0,"1"):
        try: f.route(x)
        except ValueError: pass
        else: raise AssertionError(x)
def test_accounting():
    r=benchmark_summary()
    assert r["logical_critical_path_layers"]==3 and r["serial_cube_reference_layers"]==8
    assert r["shared_transform_bytes"]==64 and r["intermediate_partial_state_bytes"]==32
    assert r["all_outputs_unique"] and r["all_routes_match_serial_reference"]
if __name__=="__main__":
    for fn in (test_all,test_invalid,test_accounting): fn(); print("PASS",fn.__name__)
