#!/usr/bin/env python3
import argparse,array,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("--binary",required=True); a=p.parse_args()
binary=str(Path(a.binary).resolve()); w,h,it=384,256,180
with tempfile.TemporaryDirectory() as td:
 root=Path(td); serial=root/"serial.raw"
 subprocess.run([binary,str(w),str(h),str(it),"0","1",str(serial),str(root/"serial.json")],check=True)
 shards=[]
 for i in range(4):
  raw=root/f"worker-{i}.raw"
  subprocess.run([binary,str(w),str(h),str(it),str(i),"4",str(raw),str(root/f"worker-{i}.json")],check=True)
  v=array.array("H"); v.frombytes(raw.read_bytes()); shards.append(v)
 expected=array.array("H"); expected.frombytes(serial.read_bytes())
 actual=array.array("H",[0])*(w*h); tile=64; nx=(w+tile-1)//tile; ny=(h+tile-1)//tile
 for tid in range(nx*ny):
  owner=tid%4; tx=tid%nx; ty=tid//nx
  for y in range(ty*tile,min((ty+1)*tile,h)):
   for x in range(tx*tile,min((tx+1)*tile,w)):
    idx=y*w+x; actual[idx]=shards[owner][idx]
 if actual!=expected: raise SystemExit("4-worker tile assembly mismatch")
 print("PASS: four CPU workers reproduce serial output exactly")
