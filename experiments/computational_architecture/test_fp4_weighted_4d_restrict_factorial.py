#!/usr/bin/env python3
"""Compile and validate Pass61 read/write restrict factorial variants."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_restrict_factorial.cpp"


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=360)
    if run.returncode:
        raise RuntimeError("Pass61 execution failed:\n"+run.stdout+run.stderr)
    rows=[json.loads(line) for line in run.stdout.splitlines()
          if line.startswith("{")]
    assert len(rows)==1,run.stdout
    result=rows[0]
    assert result["topology"]=="heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["repeats"]==3
    assert result["active_four_array_bytes"]==side**4*32*4
    assert result["hardware_concurrency"]>=1
    for field in ("direct_ms","read_restrict_ms","write_restrict_ms","all_restrict_ms",
                  "read_restrict_gain","write_restrict_gain","all_restrict_gain"):
        assert result[field]>0
    assert result["exact_match"] is True
    assert result["coefficient_table_bytes"]==120
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass61-") as td:
        exe=pathlib.Path(td)/"pass61"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass61 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            results.append(run_case(exe,side,iterations))
        print("PASS61_TEST_OK scalar_oracle=true read_write_restrict_variants_exact=true sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
