#!/usr/bin/env python3
"""Compile and validate Pass51 bounded-loop partition comparison."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_bounded_partition.cpp"


def run_case(exe,side,iterations,workers):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3","--threads",str(workers)],
        capture_output=True,text=True,check=False,timeout=240)
    if run.returncode:
        raise RuntimeError("Pass51 execution failed:\n"+run.stdout+run.stderr)
    line=next((v for v in run.stdout.splitlines() if v.startswith("{")),None)
    if not line:
        raise AssertionError("Pass51 JSON result missing:\n"+run.stdout)
    result=json.loads(line)
    assert result["topology"]=="heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["requested_workers"]==workers
    assert result["axis_effective_workers"]==min(workers,side)
    assert result["bounded_effective_workers"]==min(workers,side**4)
    assert result["exact_match"] is True
    assert result["hardware_concurrency"]>=1
    assert result["serial_ms"]>0
    assert result["axis_partition_ms"]>0
    assert result["bounded_partition_ms"]>0
    assert result["axis_speedup"]>0
    assert result["bounded_speedup"]>0
    assert result["bounded_over_axis"]>0
    assert result["coefficient_table_bytes"]==120
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass51-") as td:
        exe=pathlib.Path(td)/"pass51"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass51 compile failed:\n"+build.stdout+build.stderr)

        cases=[]
        for workers in (1,2,4,6,12):
            cases.append((2,2,workers))
        for workers in (1,2,4,6,12):
            cases.append((3,3,workers))
        for workers in (1,2,4,6,12):
            cases.append((4,2,workers))
        results=[run_case(exe,*case) for case in cases]
        print("PASS51_TEST_OK scalar_oracle=true sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
