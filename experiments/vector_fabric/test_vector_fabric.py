import csv, pathlib, subprocess, tempfile, unittest
SOURCE=pathlib.Path(__file__).with_name("vector_fabric.cpp")
class VectorFabricSmokeTest(unittest.TestCase):
 def test_cpu_build_and_checksum_benchmark(self):
  with tempfile.TemporaryDirectory() as tmp:
   binary=pathlib.Path(tmp)/"vector_fabric"
   subprocess.run(["g++","-O2","-std=c++17","-pthread",str(SOURCE),"-o",str(binary)],check=True)
   result=subprocess.run([str(binary),"--quick","--threads","2","--reps","3"],check=True,capture_output=True,text=True,timeout=60)
   rows=list(csv.DictReader(result.stdout.splitlines()))
   self.assertEqual(len(rows),2)
   for row in rows:
    self.assertGreater(int(row["command_bytes"]),0)
    self.assertGreater(int(row["rgba_frame_bytes"]),int(row["command_bytes"]))
    self.assertEqual(len(row["checksum"]),16)
    for key in ("direct_1t_ms","direct_mt_ms","vector_decode_mt_ms"): self.assertGreater(float(row[key]),0)
if __name__=="__main__": unittest.main()
