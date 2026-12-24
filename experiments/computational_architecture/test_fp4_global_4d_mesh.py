import json
import pathlib
import subprocess
import tempfile

SRC = pathlib.Path(__file__).with_name("fp4_global_4d_mesh.cpp")

def main():
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "fp4_global_4d"
        subprocess.run(["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-pedantic", str(SRC), "-o", str(exe)], check=True)
        result = json.loads(subprocess.check_output([str(exe), "--smoke"], text=True))
        assert result["topology"] == "globally_connected_tiled_4d_torus"
        assert result["tiles_per_axis"] == 2
        assert result["tile_shape"] == "2x2x4x4"
        assert result["nodes"] == 2 * 2 * 2 * 2 * 64
        assert result["iterations"] == 2
        assert result["exact_match"]
        assert result["state_bytes"] * 2 == result["byte_reference_state_bytes"]
        assert result["scalar_ms"] > 0 and result["bitsliced_ms"] > 0
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
