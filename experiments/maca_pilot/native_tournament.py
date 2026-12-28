#!/usr/bin/env python3
"""Compile, verify and benchmark fixed native INT8 and packed-FP4 CPU kernels."""
import argparse
import ctypes
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

TILES = (16, 32, 64)
M, K, N = 384, 256, 320
REPEATS = 9


def stats(values):
    med = statistics.median(values)
    return {"median_ms": med,
            "mad_ms": statistics.median(abs(x-med) for x in values),
            "min_ms": min(values), "max_ms": max(values), "samples_ms": values}


def measure(fn):
    fn()
    values = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns()-start)/1e6)
    return stats(values)


def pack_signed4(matrix):
    """Pack signed -8..7 values, low nibble first, row by row."""
    values = (matrix.astype(np.int16) & 0x0f).astype(np.uint8)
    if values.shape[1] % 2:
        values = np.pad(values, ((0, 0), (0, 1)))
    return np.ascontiguousarray(values[:, 0::2] | (values[:, 1::2] << 4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="experiments/maca_pilot/native_matmul.cpp")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise SystemExit("No C++ compiler found")
    source = Path(args.source).resolve()
    with tempfile.TemporaryDirectory(prefix="maca-native-") as temp:
        library_path = Path(temp) / "libmaca_native.so"
        command = [compiler,"-O3","-std=c++17","-fPIC","-shared","-march=native",
                   str(source),"-o",str(library_path)]
        build = subprocess.run(command,capture_output=True,text=True)
        if build.returncode:
            raise SystemExit("Native compile failed:\\n"+build.stderr)
        library = ctypes.CDLL(str(library_path))
        i8_kernel = library.mf_matmul_i8_i32
        fp4_kernel = library.mf_matmul_i4_packed_i32
        i8_ptr = np.ctypeslib.ndpointer(dtype=np.int8,flags="C_CONTIGUOUS")
        u8_ptr = np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
        i32_ptr = np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
        i8_kernel.argtypes=[i8_ptr,i8_ptr,i32_ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        fp4_kernel.argtypes=[u8_ptr,u8_ptr,i32_ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        i8_kernel.restype=None
        fp4_kernel.restype=None

        rng=np.random.default_rng(20261228)
        a=rng.integers(-8,8,size=(M,K),dtype=np.int8)
        b=rng.integers(-8,8,size=(K,N),dtype=np.int8)
        reference=a.astype(np.int32) @ b.astype(np.int32)
        packed_a,packed_b=pack_signed4(a),pack_signed4(b)
        int8_candidates,fp4_candidates=[],[]
        for tile in TILES:
            out8=np.empty((M,N),dtype=np.int32)
            fn8=lambda tile=tile,out=out8:i8_kernel(a,b,out,M,N,K,tile)
            fn8()
            if not np.array_equal(reference,out8):
                raise SystemExit(f"INT8 tile {tile} failed exact int32 equality")
            int8_candidates.append({"tile":tile,"correct":True,**measure(fn8)})

            out4=np.empty((M,N),dtype=np.int32)
            fn4=lambda tile=tile,out=out4:fp4_kernel(packed_a,packed_b,out,M,N,K,tile)
            fn4()
            if not np.array_equal(reference,out4):
                raise SystemExit(f"FP4 tile {tile} failed exact int32 equality")
            fp4_candidates.append({"tile":tile,"correct":True,**measure(fn4)})

        # Convert once outside timing; reuse output for the NumPy int32 baseline.
        a32,b32=a.astype(np.int32),b.astype(np.int32)
        dense_out=np.empty((M,N),dtype=np.int32)
        dense=measure(lambda:np.matmul(a32,b32,out=dense_out))
        win8=min(int8_candidates,key=lambda x:x["median_ms"])
        win4=min(fp4_candidates,key=lambda x:x["median_ms"])
        with open(args.hardware,encoding="utf-8") as handle:
            hardware=json.load(handle)
        original_bytes=int(a.nbytes+b.nbytes)
        packed_bytes=int(packed_a.nbytes+packed_b.nbytes)
        report={
          "schema_version":2,"kernel_family":"fixed_c++17_tiled_low_bit_matmul",
          "compiler":compiler,"compile_flags":["-O3","-std=c++17","-fPIC","-shared","-march=native"],
          "workload":{"a_shape":[M,K],"b_shape":[K,N],"logical_dtype":"signed_fp4_values_-8_to_7",
                      "accumulator_dtype":"int32","seed":20261228,"repeats":REPEATS,
                      "numpy_version":np.__version__,"python_version":platform.python_version()},
          "hardware_profile":hardware,"correct":True,"dense_numpy_int32":dense,
          "baseline_method":"NumPy int32 matmul; conversion excluded from timing; reusable output buffer",
          "int8":{"candidates":int8_candidates,"winner_tile":win8["tile"],
                  "winner_median_ms":win8["median_ms"],
                  "winner_vs_dense_percent":(win8["median_ms"]/dense["median_ms"]-1)*100},
          "fp4_packed":{"encoding":"two signed two's-complement 4-bit values per byte; low nibble first",
             "candidates":fp4_candidates,"winner_tile":win4["tile"],
             "winner_median_ms":win4["median_ms"],
             "winner_vs_dense_percent":(win4["median_ms"]/dense["median_ms"]-1)*100,
             "winner_vs_int8_percent":(win4["median_ms"]/win8["median_ms"]-1)*100,
             "input_bytes":{"int8_a_and_b":original_bytes,"packed_fp4_a_and_b":packed_bytes,
                            "storage_reduction_percent":(1-packed_bytes/original_bytes)*100}},
          "interpretation":"Exact equality is required. Negative timing deltas mean faster. FP4 timings include nibble decoding; single-runner results are exploratory."
        }
        with open(args.output,"w",encoding="utf-8") as handle: json.dump(report,handle,indent=2)
        print(json.dumps(report,indent=2))


if __name__=="__main__": main()
