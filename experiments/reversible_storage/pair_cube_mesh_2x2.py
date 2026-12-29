"""2x2 pair-cube mesh with two equivalent alternative merge routes."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
try:
    from .parallel_pair_cube_fabric import ParallelPairCubeFabric
except ImportError:
    from parallel_pair_cube_fabric import ParallelPairCubeFabric
class PairCubeMesh2x2:
    def __init__(self): self.fabric=ParallelPairCubeFabric()
    def route(self,request,topology="horizontal-then-vertical"):
        if topology not in ("horizontal-then-vertical","vertical-then-horizontal"): raise ValueError("unknown mesh route")
        base=self.fabric.route(request); p=base["partials"]
        first=(p[0]^p[1],p[2]^p[3]) if topology=="horizontal-then-vertical" else (p[0]^p[2],p[1]^p[3])
        return {"request":request,"route":topology,"partials":p,"first_level":first,"output":first[0]^first[1]}
    def enumerate_all(self):
        return tuple((self.route(i,"horizontal-then-vertical"),self.route(i,"vertical-then-horizontal")) for i in range(256))
def benchmark_summary():
    m=PairCubeMesh2x2(); rows=m.enumerate_all(); outputs=[a["output"] for a,b in rows]
    return {"schema_version":1,"mesh_dimensions":[2,2],"pair_cube_count":4,"requests":256,"unique_outputs":len(set(outputs)),
      "alternative_routes_per_request":2,"both_routes_exactly_equal":all(a["output"]==b["output"] for a,b in rows),
      "all_routes_match_reference":all(a["output"]==m.fabric.route(a["request"])["output"] for a,b in rows),
      "shared_local_partial_states_per_request":4,"shared_local_partial_bytes":32,
      "route_specific_first_level_states_per_route":2,"route_specific_first_level_bytes":16,
      "logical_compute_layers":3,"shared_transform_bytes":64,
      "route_topologies":["horizontal-then-vertical","vertical-then-horizontal"],
      "output_sha256":hashlib.sha256(b"".join(x.to_bytes(8,"little") for x in outputs)).hexdigest(),
      "note":"alternative algebraic merge routes; topology model, not physical network latency"}
def write_report(path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(benchmark_summary(),sort_keys=True,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":print(json.dumps(benchmark_summary(),indent=2,sort_keys=True))
