import json
import pathlib
import subprocess
import tempfile

SRC = pathlib.Path(__file__).with_name("fp4_weighted_4d_avx2.cpp")

def main():
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "fp4_weighted_4d_avx2"
        subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-Wall", "-Wextra", "-Wno-return-type", "-pedantic", str(SRC), "-o", str(exe)], check=True)
        result = json.loads(subprocess.check_output([str(exe), "--smoke"], text=True))
        assert result["topology"] == "weighted_heterogeneous_4d_torus_avx2"
        assert result["nodes"] == 2 * 2 * 2 * 2 * 64
        assert result["iterations"] == 2 and result["exact_match"]
        assert result["scalar_ms"] > 0 and result["avx2_ms"] > 0
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
