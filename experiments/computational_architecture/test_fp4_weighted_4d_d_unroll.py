#!/usr/bin/env python3
"""Compile and validate Pass55 innermost d-axis unroll candidates."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_d_unroll.cpp"
FACTORS=(1,2,4,8)


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=300)
    if run.returncode:
        raise RuntimeError("Pass55 execution failed:\n"+run.stdout+run.stderr)
    rows=[json.loads(line) for line in run.stdout.splitlines()
          if line.startswith("{")]
    assert len(rows)==len(FACTORS),run.stdout
    seen=set()
    for row in rows:
        assert row["topology"]=="heterogeneous_weighted_4d_torus"
        assert row["tiles_per_axis"]==side
        assert row["nodes"]==side**4*64
        assert row["iterations"]==iterations
        assert row["repeats"]==3
        assert row["d_unroll_factor"] in FACTORS
        assert row["d_unroll_factor"] not in seen
        seen.add(row["d_unroll_factor"])
        assert row["hardware_concurrency"]>=1
        assert row["serial_ms"]>0
        assert row["unrolled_ms"]>0
        assert row["speedup_vs_serial"]>0
        assert row["exact_match"] is True
        assert row["coefficient_table_bytes"]==120
        assert row["checksum"]!=0
    assert seen==set(FACTORS)
    return rows


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass55-") as td:
        exe=pathlib.Path(td)/"pass55"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass55 compile failed:\n"+build.stdout+build.stderr)

        all_rows=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            all_rows.extend(run_case(exe,side,iterations))
        print("PASS55_TEST_OK scalar_oracle=true d_unroll=1,2,4,8 sides_2_3_4_exact=true")
        print(json.dumps(all_rows,indent=2))


if __name__=="__main__":
    main()
