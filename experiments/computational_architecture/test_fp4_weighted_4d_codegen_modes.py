#!/usr/bin/env python3
"""Compile and validate Pass62 compiler code-generation mode benchmark."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_codegen_modes.cpp"


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3","--variant","test_conservative"],
        capture_output=True,text=True,check=False,timeout=360)
    if run.returncode:
        raise RuntimeError("Pass62 execution failed:\n"+run.stdout+run.stderr)
    rows=[json.loads(line) for line in run.stdout.splitlines()
          if line.startswith("{")]
    assert len(rows)==1,run.stdout
    result=rows[0]
    assert result["topology"]=="heterogeneous_weighted_4d_torus"
    assert result["build_variant"]=="test_conservative"
    assert result["tiles_per_axis"]==side
    assert result["nodes"]==side**4*64
    assert result["iterations"]==iterations
    assert result["repeats"]==3
    assert result["active_four_array_bytes"]==side**4*32*4
    assert result["hardware_concurrency"]>=1
    assert result["kernel_ms"]>0
    assert result["exact_match"] is True
    assert result["coefficient_table_bytes"]==120
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass62-") as td:
        exe=pathlib.Path(td)/"pass62"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass62 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            results.append(run_case(exe,side,iterations))
        print("PASS62_TEST_OK scalar_oracle=true conservative_codegen_exact=true sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
