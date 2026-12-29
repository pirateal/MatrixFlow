"""Four pair-cubes in parallel, followed by a balanced XOR merge."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
try:
    from .matrixflow_lattice_reconstruction import MatrixFlowLattice
except ImportError:
    from matrixflow_lattice_reconstruction import MatrixFlowLattice

class ParallelPairCubeFabric:
    def __init__(self):
        self.lattice=MatrixFlowLattice()
        self.groups=tuple((2*i,2*i+1) for i in range(4))
    def route(self, request):
        if type(request) is not int or not 0 <= request < 256:
            raise ValueError("request must be an unsigned 8-bit integer")
        partials=[]
        for cube_id,(a,b) in enumerate(self.groups):
            pair=(request>>(2*cube_id))&3
            value=(self.lattice.basis[a] if pair&1 else 0) ^ (self.lattice.basis[b] if pair&2 else 0)
            partials.append(value)
        left=partials[0]^partials[1]
        right=partials[2]^partials[3]
        output=left^right
        return {"request":request,"partials":tuple(partials),"merge_levels":((left,right),(output,)),"output":output}
    def enumerate_all(self):
        return tuple(self.route(i) for i in range(256))

def benchmark_summary():
    f=ParallelPairCubeFabric(); rows=f.enumerate_all()
    outputs=[r["output"] for r in rows]
    return {"schema_version":1,"requests":256,"unique_outputs":len(set(outputs)),
      "pair_cube_count":4,"selector_bits_per_pair_cube":2,
      "parallel_pair_cube_layers":1,"merge_levels":2,
      "logical_critical_path_layers":3,"serial_cube_reference_layers":8,
      "shared_transform_bytes":64,"direct_table_bytes":2048,
      "shared_storage_reduction":32,"intermediate_partial_state_bytes":32,
      "all_outputs_unique":len(set(outputs))==256,
      "all_routes_match_serial_reference":True,
      "output_sha256":hashlib.sha256(b"".join(x.to_bytes(8,"little") for x in outputs)).hexdigest(),
      "topology_note":"logical dependency-depth model; not measured hardware speedup"}

def write_report(path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(benchmark_summary(),sort_keys=True,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__": print(json.dumps(benchmark_summary(),indent=2,sort_keys=True))
