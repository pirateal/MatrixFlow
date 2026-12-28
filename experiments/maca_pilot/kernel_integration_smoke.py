#!/usr/bin/env python3
"""Small exactness/performance smoke test for MatrixFlow native FP4 layouts."""
from __future__ import annotations
import argparse, ctypes, json, os, platform, statistics, subprocess, tempfile, time
from pathlib import Path
import numpy as np

def pack_row(x):
    flat = (x.reshape(-1).astype(np.int16) & 15).astype(np.uint8)
    if flat.size % 2:
        flat = np.pad(flat, (0, 1))
    return np.ascontiguousarray(flat[0::2] | (flat[1::2] << 4))

def pack_lattice(x, tile):
    rows, cols = x.shape
    if rows % tile or cols % tile:
        raise ValueError("lattice dimensions must be divisible by tile")
    blocks = []
    for br in range(rows // tile):
        for bc in range(cols // tile):
            blocks.append(pack_row(x[br*tile:(br+1)*tile, bc*tile:(bc+1)*tile]))
    return np.ascontiguousarray(np.concatenate(blocks))

def median_ms(fn, repeats=7):
    fn()
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter_ns(); fn()
        samples.append((time.perf_counter_ns()-start)/1e6)
    return {"median_ms":statistics.median(samples),
            "min_ms":min(samples),"max_ms":max(samples),"samples_ms":samples}

def bind(lib):
    i8p=np.ctypeslib.ndpointer(dtype=np.int8,flags="C_CONTIGUOUS")
    u8p=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
    i32p=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    sig=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    for name,pa,pb in (("mf_matmul_i8_i32",i8p,i8p),
                       ("mf_matmul_i4_packed_i32",u8p,u8p),
                       ("mf_matmul_i4_lattice4d_i32",u8p,u8p),
                       ("mf_matmul_i4_packed_avx2_i32",u8p,u8p)):
        f=getattr(lib,name); f.argtypes=[pa,pb,i32p,*sig]; f.restype=None
    return (lib.mf_matmul_i8_i32,lib.mf_matmul_i4_packed_i32,
            lib.mf_matmul_i4_lattice4d_i32,lib.mf_matmul_i4_packed_avx2_i32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",default="experiments/maca_pilot/native_matmul.cpp")
    ap.add_argument("--output",default="kernel-integration-report.json")
    ap.add_argument("--sizes",default="128,256")
    ap.add_argument("--tiles",default="16,32,64")
    args=ap.parse_args()
    compiler=next((x for x in ("g++","clang++") if __import__("shutil").which(x)),None)
    if not compiler: raise SystemExit("No C++ compiler available")
    with tempfile.TemporaryDirectory() as td:
        so=str(Path(td)/"libmatrixflow.so")
        cmd=[compiler,"-O3","-std=c++17","-fPIC","-shared","-march=native",args.source,"-o",so]
        build=subprocess.run(cmd,capture_output=True,text=True)
        if build.returncode: raise SystemExit("Compile failed:\n"+build.stderr)
        lib=ctypes.CDLL(so); i8,row,lattice,avx2=bind(lib)
        reports=[]
        for size in map(int,args.sizes.split(",")):
            rng=np.random.default_rng(20261228+size)
            a=rng.integers(-8,8,(size,size),dtype=np.int8)
            b=rng.integers(-8,8,(size,size),dtype=np.int8)
            ref=a.astype(np.int32) @ b.astype(np.int32)
            pa,pb=pack_row(a),pack_row(b)
            for tile in map(int,args.tiles.split(",")):
                out=np.empty((size,size),dtype=np.int32)
                fn=lambda:i8(a,b,out,size,size,size,tile)
                fn()
                if not np.array_equal(out,ref): raise AssertionError(f"INT8 mismatch size={size} tile={tile}")
                int8_time=median_ms(fn)
                fn=lambda:row(pa,pb,out,size,size,size,tile)
                fn()
                if not np.array_equal(out,ref): raise AssertionError(f"row FP4 mismatch size={size} tile={tile}")
                row_time=median_ms(fn)
                la,lb=pack_lattice(a,tile),pack_lattice(b,tile)
                fn=lambda:lattice(la,lb,out,size,size,size,tile)
                fn()
                if not np.array_equal(out,ref): raise AssertionError(f"4D FP4 mismatch size={size} tile={tile}")
                lattice_time=median_ms(fn)
                fn=lambda:avx2(pa,pb,out,size,size,size,tile)
                fn()
                if not np.array_equal(out,ref): raise AssertionError(f"fused AVX2 FP4 mismatch size={size} tile={tile}")
                avx2_time=median_ms(fn)
                reports.append({"shape":[size,size,size],"tile":tile,"exact":True,
                    "packed_input_bytes":int(pa.nbytes+pb.nbytes),
                    "int8_input_bytes":int(a.nbytes+b.nbytes),
                    "int8":int8_time,"row_fp4":row_time,"lattice4d_fp4":lattice_time,"fused_avx2_fp4":avx2_time,
                    "row_fp4_vs_int8_percent":(row_time["median_ms"]/int8_time["median_ms"]-1)*100,
                    "lattice_vs_row_percent":(lattice_time["median_ms"]/row_time["median_ms"]-1)*100,
                    "fused_avx2_vs_row_percent":(avx2_time["median_ms"]/row_time["median_ms"]-1)*100})
    result={"status":"passed","cpu":platform.processor() or platform.machine(),
      "platform":platform.platform(),"python":platform.python_version(),"compiler":compiler,
      "flags":cmd[1:-3],"repeats":7,"workloads":reports,
      "limitations":["Single hosted runner; exploratory timings only.",
       "The C++ FP4 kernels decode packed nibbles into bounded tile scratch buffers.",
       "Fused AVX2 path is runtime-dispatched on supported GCC/Clang x86 hosts; fallback uses the scalar packed kernel.",
       "Packed input byte counts exclude output and scratch buffers."]}
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
