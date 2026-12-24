#!/usr/bin/env python3
"""Compile and verify Pass47's invariant 64x8 coefficient table."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_precomputed_coefficients.cpp"


def run_case(exe,args,side,iterations):
    run=subprocess.run([str(exe),*args],capture_output=True,text=True,check=False,timeout=180)
    if run.returncode:
        raise RuntimeError("Pass47 execution failed:\n"+run.stdout+run.stderr)
    line=next((value for value in run.stdout.splitlines() if value.startswith("{")),None)
    if not line:
        raise AssertionError("Pass47 JSON result missing:\n"+run.stdout)
    result=json.loads(line)
    assert result["topology"]=="heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["exact_match"] is True
    assert result["coefficient_table_exact"] is True
    assert result["coefficient_table_bytes"]==120
    assert result["formula_coefficients_ms"]>0
    assert result["precomputed_coefficients_ms"]>0
    assert result["formula_over_precomputed"]>0
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass47-") as td:
        exe=pathlib.Path(td)/"pass47"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-fno-tree-vectorize","-fno-tree-slp-vectorize",
             "-Wall","-Wextra","-Wno-return-type","-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass47 compile failed:\n"+build.stdout+build.stderr)
        smoke=run_case(exe,["--smoke"],2,2)
        side3=run_case(exe,["--tiles","3","--iterations","3","--repeats","3"],3,3)
        print("PASS47_TEST_OK all_120_residue_coefficients_exact=true full_lattice_exact=true")
        print(json.dumps({"smoke":smoke,"side3":side3},indent=2))


if __name__=="__main__":
    main()
