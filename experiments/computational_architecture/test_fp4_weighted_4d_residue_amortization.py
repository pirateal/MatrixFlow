#!/usr/bin/env python3
"""Compile and validate Pass65 end-to-end residue-table amortisation."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_residue_amortization.cpp"


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=360)
    if run.returncode:
        raise RuntimeError("Pass65 execution failed:\n"+run.stdout+run.stderr)
    rows=[json.loads(line) for line in run.stdout.splitlines()
          if line.startswith("{")]
    assert len(rows)==1,run.stdout
    result=rows[0]
    assert result["topology"]=="weighted_heterogeneous_4d_torus"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["repeats"]==3
    assert result["residue_table_bytes"]==side**4
    assert result["table_build_ms"]>0
    assert result["computed_kernel_ms"]>0
    assert result["precomputed_kernel_ms"]>0
    assert result["precomputed_total_ms"]>=result["precomputed_kernel_ms"]
    assert result["end_to_end_speedup_including_build"]>0
    assert result["exact_match"] is True
    assert result["checksum"]!=0
    assert result["sink"]!=0
    # The combined total must be the kernel plus one-time setup, within print precision.
    assert abs(result["precomputed_total_ms"]-
               (result["table_build_ms"]+result["precomputed_kernel_ms"]))<2e-6
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass65-") as td:
        exe=pathlib.Path(td)/"pass65"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-Wall","-Wextra",
             "-Wno-return-type","-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass65 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            results.append(run_case(exe,side,iterations))
        print("PASS65_TEST_OK scalar_oracle=true residue_build_included=true sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
