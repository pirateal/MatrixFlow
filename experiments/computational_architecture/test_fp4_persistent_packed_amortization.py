#!/usr/bin/env python3
"""Compile and validate Pass37 packed-state amortization comparisons."""
import pathlib
import re
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_persistent_packed_amortization.cpp"

def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass37-") as td:
        exe=pathlib.Path(td)/"pass37"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-mavx2","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass37 compile failed:\n"+build.stdout+build.stderr)
        run=subprocess.run(
            [str(exe),"--smoke","--max-rounds","8","--repeats","3"],
            capture_output=True,text=True,check=False,timeout=60)
        if run.returncode:
            raise RuntimeError("Pass37 execution failed:\n"+run.stdout+run.stderr)
        rows=[x for x in run.stdout.splitlines() if x.startswith("PASS37_RESULT ")]
        break_even=[x for x in run.stdout.splitlines() if x.startswith("PASS37_BREAK_EVEN ")]
        if len(rows)!=12:
            raise AssertionError(f"Expected 12 smoke comparisons, got {len(rows)}")
        if len(break_even)!=3:
            raise AssertionError(f"Expected three break-even summaries, got {len(break_even)}")
        for row in rows:
            if "exact_match=true" not in row:
                raise AssertionError("Exactness marker missing: "+row)
            for key in ("avx2_byte_ms=","bitsliced_resident_ms=","bitsliced_pack_once_e2e_ms=",
                        "avx2_over_resident=","avx2_over_pack_once_e2e="):
                if not re.search(re.escape(key)+r"[0-9]+\.[0-9]+",row):
                    raise AssertionError("Missing numeric "+key+": "+row)
        print("PASS37_TEST_OK comparisons=12 exact_avx2_resident_and_packed=true")
        print(run.stdout)

if __name__=="__main__":
    main()
