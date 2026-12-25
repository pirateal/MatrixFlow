#!/usr/bin/env python3
"""Compile and validate Pass60 restrict-pointer code generation."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_restrict_pointers.cpp"


def run_case(exe,side,iterations):
    run=subprocess.run(
        [str(exe),"--tiles",str(side),"--iterations",str(iterations),
         "--repeats","3"],
        capture_output=True,text=True,check=False,timeout=360)
    if run.returncode:
        raise RuntimeError("Pass60 execution failed:\n"+run.stdout+run.stderr)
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

    for field in ("standard_state_mod64","standard_input_mod64",
                  "standard_buffer0_mod64","standard_buffer1_mod64"):
        assert 0<=result[field]<64
        assert result[field]%8==0
    for field in ("aligned_state_mod64","aligned_input_mod64",
                  "aligned_buffer0_mod64","aligned_buffer1_mod64"):
        assert result[field]==0

    assert result["hardware_concurrency"]>=1
    for field in ("standard_direct_ms","standard_restrict_ms",
                  "aligned_direct_ms","aligned_restrict_ms"):
        assert result[field]>0
    for field in ("restrict_gain_vs_standard","aligned_direct_gain_vs_standard",
                  "aligned_restrict_gain_vs_standard","restrict_alignment_interaction"):
        assert result[field]>0
    assert result["exact_match"] is True
    assert result["coefficient_table_bytes"]==120
    assert result["checksum"]!=0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass60-") as td:
        exe=pathlib.Path(td)/"pass60"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-pthread","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass60 compile failed:\n"+build.stdout+build.stderr)

        results=[]
        for side,iterations in ((2,2),(3,3),(4,2)):
            results.append(run_case(exe,side,iterations))
        print("PASS60_TEST_OK scalar_oracle=true restrict_alias_contract_exact=true aligned_mod64=0 sides_2_3_4_exact=true")
        print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
