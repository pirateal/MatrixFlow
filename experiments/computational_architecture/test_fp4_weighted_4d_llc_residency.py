#!/usr/bin/env python3
"""Compile and check Pass48 cache-boundary workload accounting and exactness."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_llc_residency.cpp"


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass48-") as td:
        exe=pathlib.Path(td)/"pass48"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-fno-tree-vectorize","-fno-tree-slp-vectorize",
             "-Wall","-Wextra","-Wno-return-type","-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass48 compile failed:\n"+build.stdout+build.stderr)
        run=subprocess.run([str(exe),"--smoke"],capture_output=True,text=True,
                           check=False,timeout=180)
        if run.returncode:
            raise RuntimeError("Pass48 smoke failed:\n"+run.stdout+run.stderr)
        line=next((x for x in run.stdout.splitlines() if x.startswith("{")),None)
        if not line:
            raise AssertionError("Pass48 JSON missing:\n"+run.stdout)
        result=json.loads(line)
        assert result["topology"]=="heterogeneous_weighted_4d_torus"
        assert result["tiles_per_axis"]==2
        assert result["tile_count"]==16
        assert result["nodes"]==1024
        assert result["iterations"]==2
        assert result["exact_match"] is True
        assert result["state_and_input_payload_bytes"]==16*64
        assert result["peak_live_buffer_payload_bytes"]==16*128
        assert result["peak_live_buffer_payload_mib"]>0
        assert result["coefficient_table_bytes"]==120
        assert result["formula_ms"]>0 and result["preferred_table_ms"]>0
        assert result["formula_over_table"]>0
        assert result["checksum"]!=0
        print("PASS48_TEST_OK scalar_oracle=true live_buffer_accounting=true table_exact=true")
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
