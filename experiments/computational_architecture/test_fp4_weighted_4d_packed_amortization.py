#!/usr/bin/env python3
"""Compile and validate the real weighted 4D lattice in byte and bit-plane layouts."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_packed_amortization.cpp"

def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass38-") as td:
        exe=pathlib.Path(td)/"pass38"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-mavx2","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass38 compile failed:\n"+build.stdout+build.stderr)
        run=subprocess.run(
            [str(exe),"--smoke"],
            capture_output=True,text=True,check=False,timeout=90)
        if run.returncode:
            raise RuntimeError("Pass38 run failed:\n"+run.stdout+run.stderr)
        lines=run.stdout.splitlines()
        cpu=next((line for line in lines if line.startswith("MATRIXFLOW_PASS38_CPU ")),None)
        result_line=next((line for line in lines if line.startswith("{")),None)
        if not cpu or "avx2_supported=true" not in cpu or "avx2_kernel_compiled=true" not in cpu:
            raise AssertionError("Pass38 CPU/AVX2 report missing: "+str(cpu))
        if not result_line:
            raise AssertionError("Pass38 JSON result missing: "+run.stdout)
        result=json.loads(result_line)
        assert result["topology"]=="heterogeneous_weighted_4d_torus"
        assert result["tiles_per_axis"]==2
        assert result["nodes"]==1024 and result["iterations"]==2
        assert result["exact_match"] is True
        assert result["byte_state_and_input_bytes"]==2048
        assert result["bitplane_state_and_input_bytes"]==1024
        assert result["avx2_byte_ms"]>0
        assert result["bitsliced_resident_ms"]>0
        assert result["bitsliced_pack_once_e2e_ms"]>0
        print("PASS38_TEST_OK weighted_4d_avx2_bitsliced_exact=true")
        print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
