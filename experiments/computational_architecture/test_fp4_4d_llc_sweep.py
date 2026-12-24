import json
import pathlib
import subprocess
import tempfile

SRC = pathlib.Path(__file__).with_name("fp4_4d_llc_sweep.cpp")

def main():
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "fp4_4d_llc_sweep"
        subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-Wno-return-type", str(SRC), "-o", str(exe)], check=True)
        result = json.loads(subprocess.check_output([str(exe), "--smoke"], text=True, stderr=subprocess.DEVNULL))
        assert result["experiment"] == "4d_fp4_llc_capacity_sweep"
        assert len(result["results"]) == 2
        for row in result["results"]:
            assert row["nodes"] == row["tiles"] * 64
            assert row["estimated_peak_working_set_bytes"] == row["tiles"] * 128
            assert row["median_ms"] > 0
            assert row["node_iterations_per_second"] > 0
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
