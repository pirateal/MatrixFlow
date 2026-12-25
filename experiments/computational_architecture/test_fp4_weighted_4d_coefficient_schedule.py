#!/usr/bin/env python3
"""Compile and validate Pass66 coefficient-schedule precomputation."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_coefficient_schedule.cpp"


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=360)
    if run.returncode:
        raise RuntimeError("Pass66 execution failed:\n"+run.stdout+run.stderr)
    rows=[json.loads(line) for line in run.stdout.splitlines()
          if line.startswith("{")]
    assert len(rows)==1,run.stdout
    r=rows[0]
    assert r["topology"]=="weighted_heterogeneous_4d_torus"
    assert r["tiles_per_axis"]==side
    assert r["nodes"]==side**4*64
    assert r["iterations"]==iterations
    assert r["repeats"]==3
    assert r["residue_table_bytes"]==side**4
    assert r["coefficient_schedule_bytes"]==side**4*8
    for field in ("residue_build_ms","coefficient_schedule_build_ms",
                  "computed_kernel_ms","residue_kernel_ms",
                  "coefficient_schedule_kernel_ms","computed_total_ms",
                  "residue_total_ms","coefficient_schedule_total_ms",
                  "residue_end_to_end_speedup",
                  "coefficient_schedule_end_to_end_speedup"):
        assert r[field]>0
    assert r["residue_total_ms"]>=r["residue_kernel_ms"]
    assert r["coefficient_schedule_total_ms"]>=r["coefficient_schedule_kernel_ms"]
    assert abs(r["residue_total_ms"]-(r["residue_build_ms"]+r["residue_kernel_ms"]))<2e-6
    assert abs(r["coefficient_schedule_total_ms"]-
               (r["coefficient_schedule_build_ms"]+
                r["coefficient_schedule_kernel_ms"]))<2e-6
    assert r["exact_match"] is True
    assert r["checksum"]!=0
    assert r["sink"]!=0
    return r


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass66-") as td:
        exe=pathlib.Path(td)/"pass66"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-Wall","-Wextra",
             "-Wno-return-type","-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass66 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            results.append(run_case(exe,side,iterations))
        print("PASS66_TEST_OK scalar_oracle=true residue_and_coefficient_schedules_exact=true sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
