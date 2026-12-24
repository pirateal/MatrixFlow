#!/usr/bin/env python3
"""Compile and validate Pass45 end-to-end weighted 4D ANF execution."""
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SOURCE=ROOT/"fp4_weighted_4d_anf_packed_e2e.cpp"


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass45-") as td:
        exe=pathlib.Path(td)/"pass45"
        build=subprocess.run(
            ["c++","-O3","-std=c++17","-mavx2","-fno-tree-vectorize",
             "-fno-tree-slp-vectorize","-Wall","-Wextra","-Wno-return-type",
             "-pedantic",str(SOURCE),"-o",str(exe)],
            capture_output=True,text=True,check=False)
        if build.returncode:
            raise RuntimeError("Pass45 compile failed:\n"+build.stdout+build.stderr)
        run=subprocess.run([str(exe),"--smoke"],capture_output=True,text=True,
                           check=False,timeout=180)
        if run.returncode:
            raise RuntimeError("Pass45 smoke failed:\n"+run.stdout+run.stderr)
        lines=run.stdout.splitlines()
        cpu=next((line for line in lines if line.startswith("MATRIXFLOW_PASS45_CPU ")),None)
        line=next((line for line in lines if line.startswith("{")),None)
        if not cpu or "avx2_supported=true" not in cpu or "avx2_kernel_compiled=true" not in cpu:
            raise AssertionError("Pass45 CPU feature report missing: "+str(cpu))
        if not line:
            raise AssertionError("Pass45 JSON missing:\n"+run.stdout)
        result=json.loads(line)
        assert result["topology"]=="heterogeneous_weighted_4d_torus"
        assert result["tiles_per_axis"]==2
        assert result["nodes"]==1024 and result["iterations"]==2
        assert result["exact_match"] is True
        assert result["production_coeff_table_anf"] is True
        assert result["coefficient_table_bytes"] == 120
        assert result["byte_state_and_input_bytes"]==2048
        assert result["bitplane_state_and_input_bytes"]==1024
        for key in ("avx2_byte_ms","pass14_resident_bit_slice_ms",
                    "anf_resident_bit_slice_ms","anf_pack_compute_unpack_e2e_ms",
                    "avx2_over_anf_e2e","pass14_over_anf_resident"):
            assert result[key]>0
        print("PASS45_TEST_OK avx2_pass14_anf_and_full_e2e_exact=true")
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
