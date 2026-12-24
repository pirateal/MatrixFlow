#!/usr/bin/env python3
import json
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent
SRC=ROOT/"bitsliced_fp4_engine.cpp"

def main():
    with tempfile.TemporaryDirectory() as td:
        exe=pathlib.Path(td)/"bitsliced_fp4"
        subprocess.run(["c++","-O3","-std=c++17","-Wall","-Wextra","-pedantic",str(SRC),"-o",str(exe)],check=True)
        result=json.loads(subprocess.check_output([str(exe),"--smoke"],text=True))
        assert result["nodes"]==4099  # includes a partial 64-node block
        assert len(result["results"])==5
        assert result["bitplane_bytes"]==result["blocks"]*32
        for row in result["results"]:
            assert row["exact_match"]
            assert row["byte_ms"]>0 and row["bitsliced_ms"]>0
        print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
