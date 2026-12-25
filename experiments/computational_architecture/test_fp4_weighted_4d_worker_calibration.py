#!/usr/bin/env python3
"""Compile and test Pass52 per-size worker calibration."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_worker_calibration.cpp"
OPTIONS=(1,2,4,6,8,12)


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=300)
    if run.returncode:
        raise RuntimeError("Pass52 execution failed:\n"+run.stdout+run.stderr)

    rows=[]
    for line in run.stdout.splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
    measurements=[x for x in rows if x["record"]=="worker_measurement"]
    recommendations=[x for x in rows if x["record"]=="worker_recommendation"]
    assert len(measurements)==len(OPTIONS),run.stdout
    assert len(recommendations)==1,run.stdout

    for result,workers in zip(measurements,OPTIONS):
        assert result["tiles_per_axis"]==side
        assert result["nodes"]==side**4*64
        assert result["iterations"]==iterations
        assert result["repeats"]==3
        assert result["requested_workers"]==workers
        assert result["effective_workers"]==workers
        assert result["available_logical_processors"]>=1
        assert result["median_ms"]>0
        assert result["serial_ms"]>0
        assert result["speedup_vs_serial"]>0
        assert result["exact_match"] is True
        assert result["coefficient_table_bytes"]==120
        assert result["checksum"]!=0

    recommendation=recommendations[0]
    assert recommendation["tiles_per_axis"]==side
    assert recommendation["available_logical_processors"]>=1
    assert recommendation["recommended_workers"] in OPTIONS
    assert recommendation["best_measured_workers"] in OPTIONS
    assert recommendation["best_speedup_vs_serial"]>0
    assert recommendation["worker_limit_from_logical_processors"]>=1
    assert recommendation["best_measured_workers"]<=recommendation["worker_limit_from_logical_processors"]
    assert recommendation["raw_fastest_workers_including_oversubscription"] in OPTIONS
    assert recommendation["raw_fastest_speedup_including_oversubscription"]>0
    assert recommendation["minimum_gain_threshold"]==1.05
    assert recommendation["exact_match"] is True
    assert recommendation["coefficient_table_bytes"]==120
    assert recommendation["checksum"]!=0

    eligible=[x for x in measurements
              if x["requested_workers"]<=recommendation["worker_limit_from_logical_processors"]]
    best=max(eligible,key=lambda x:x["speedup_vs_serial"])
    raw_best=max(measurements,key=lambda x:x["speedup_vs_serial"])
    assert recommendation["best_measured_workers"]==best["requested_workers"]
    assert recommendation["raw_fastest_workers_including_oversubscription"]==raw_best["requested_workers"]
    expected_recommendation=(best["requested_workers"]
        if best["speedup_vs_serial"]>=1.05 else 1)
    assert recommendation["recommended_workers"]==expected_recommendation
    return rows


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass52-") as td:
        exe=pathlib.Path(td)/"pass52"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass52 compile failed:\n"+build.stdout+build.stderr)

        all_rows=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            all_rows.extend(run_case(exe,side,iterations))
        print("PASS52_TEST_OK scalar_oracle=true candidates=1,2,4,6,8,12")
        print(json.dumps(all_rows,indent=2))


if __name__=="__main__":
    main()
