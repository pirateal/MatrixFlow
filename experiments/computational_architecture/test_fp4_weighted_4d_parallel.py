#!/usr/bin/env python3
"""Compile and validate Pass49's persistent-worker weighted 4D kernel."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_parallel.cpp"


def run_case(exe,args,side,iterations,workers):
    run=subprocess.run([str(exe),*args],capture_output=True,text=True,
                       check=False,timeout=240)
    if run.returncode:
        raise RuntimeError("Pass49 execution failed:\n"+run.stdout+run.stderr)
    line=next((v for v in run.stdout.splitlines() if v.startswith("{")),None)
    if not line:
        raise AssertionError("Pass49 JSON result missing:\n"+run.stdout)
    result=json.loads(line)
    assert result["topology"]=="heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["requested_workers"]==workers
    assert result["effective_workers"]==min(workers,side)
    assert result["exact_match"] is True
    assert result["hardware_concurrency"]>=1
    assert result["single_thread_ms"]>0
    assert result["parallel_ms"]>0
    assert result["speedup_vs_single_thread"]>0
    assert result["coefficient_table_bytes"]==120
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass49-") as td:
        exe=pathlib.Path(td)/"pass49"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass49 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for workers in (1,2,4,6,8,12):
            results.append(run_case(
                exe,["--tiles","2","--iterations","2","--repeats","3",
                     "--threads",str(workers)],2,2,workers))
        for workers in (1,2,4,6,12):
            results.append(run_case(
                exe,["--tiles","3","--iterations","3","--repeats","3",
                     "--threads",str(workers)],3,3,workers))
        for workers in (1,2,4,6):
            results.append(run_case(
                exe,["--tiles","4","--iterations","2","--repeats","3",
                     "--threads",str(workers)],4,2,workers))
        print("PASS49_TEST_OK scalar_oracle=true sides_2_3_4_exact=true workers=1,2,4,6,8,12")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
