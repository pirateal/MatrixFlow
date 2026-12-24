import json, pathlib, subprocess, tempfile
SRC = pathlib.Path(__file__).with_name("fp4_three_way_benchmark.cpp")
def main():
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "fp4_three_way"
        subprocess.run(["c++","-O3","-march=native","-std=c++17","-Wall","-Wextra","-Wno-return-type","-pedantic",str(SRC),"-o",str(exe)],check=True)
        result=json.loads(subprocess.check_output([str(exe),"--smoke"],text=True))
        assert result["experiment"]=="pass18_same_process_three_way"
        assert result["exact_match"] and result["nodes"]==1024 and result["iterations"]==2
        for key in ("scalar_byte_ms","avx2_byte_ms","bitsliced_end_to_end_ms"):
            assert result[key]>0
        print(json.dumps(result,indent=2))
if __name__=="__main__": main()
