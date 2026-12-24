import json,pathlib,subprocess,tempfile
SRC=pathlib.Path(__file__).with_name("fp4_morton_layout.cpp")
def main():
 with tempfile.TemporaryDirectory() as td:
  exe=pathlib.Path(td)/"morton"
  subprocess.run(["c++","-O3","-march=native","-std=c++17","-Wno-return-type",str(SRC),"-o",str(exe)],check=True)
  r=json.loads(subprocess.check_output([str(exe),"--smoke"],text=True))
  assert r["experiment"]=="pass19_4d_morton_tile_order" and r["exact_match"]
  assert r["nodes"]==1024 and r["row_major_ms"]>0 and r["morton_ms"]>0
  print(json.dumps(r,indent=2))
if __name__=="__main__":main()
