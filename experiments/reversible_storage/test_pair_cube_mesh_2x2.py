try:
    from .pair_cube_mesh_2x2 import PairCubeMesh2x2,benchmark_summary
except ImportError:
    from pair_cube_mesh_2x2 import PairCubeMesh2x2,benchmark_summary
def test_routes():
    m=PairCubeMesh2x2()
    for a,b in m.enumerate_all():
        assert a["output"]==b["output"]==m.fabric.route(a["request"])["output"]
        assert len(a["partials"])==4 and len(b["partials"])==4
def test_invalid():
    try: PairCubeMesh2x2().route(1,"diagonal")
    except ValueError: pass
    else: raise AssertionError("invalid route accepted")
def test_metrics():
    r=benchmark_summary()
    assert r["unique_outputs"]==256 and r["alternative_routes_per_request"]==2
    assert r["both_routes_exactly_equal"] and r["all_routes_match_reference"]
    assert r["shared_local_partial_bytes"]==32 and r["route_specific_first_level_bytes"]==16
if __name__=="__main__":
    for fn in (test_routes,test_invalid,test_metrics):fn();print("PASS",fn.__name__)
