#!/usr/bin/env python3
"""Compile the bounded four-axis MatrixFlow FP4 netlist into a binary LUT."""
import argparse
import json
import struct
from pathlib import Path

DOMAIN = 1 << 16
MAGIC = b"MFLUT1\0\0"

def rol4(v, n):
    n &= 3
    return ((v << n) | (v >> (4 - n if n else 4))) & 15 if n else v & 15

def validate(spec):
    if spec.get("format") != "matrixflow-fp4-lut-netlist-v1":
        raise ValueError("unsupported netlist format")
    if spec.get("input_widths") != [4, 4, 4, 4]:
        raise ValueError("this compiler target requires four FP4 axes")
    perms = spec.get("node_permutations")
    expected = [[0,1,2,3],[1,2,3,0],[2,3,0,1],[3,0,1,2]]
    if perms != expected:
        raise ValueError("unexpected node permutation topology")
    if spec.get("transform_polynomial") != [1,3,5]:
        raise ValueError("unsupported FP4 transform polynomial")
    if spec.get("axis_rotate_left") != [0,1,2,3]:
        raise ValueError("unsupported axis rotation schedule")
    if spec.get("priority_weights") != [1,3,5,7]:
        raise ValueError("unsupported priority weights")
    if spec.get("output_width") != 12:
        raise ValueError("output width must be 12")
    expected_reduction = {"grant":"all","drop":"any","route":"xor",
                          "priority":"sum_mod16","signature":"xor_low_nibble"}
    if spec.get("reduction") != expected_reduction:
        raise ValueError("unsupported fabric reduction")
    return perms

def node(values):
    x, y, z, w = [((v*v + 3*v + 5) & 15) for v in values]
    mixed = (x ^ rol4(y,1) ^ rol4(z,2) ^ rol4(w,3)) & 15
    priority = (x + 3*y + 5*z + 7*w + mixed) & 15
    route = (mixed ^ (priority >> 1)) & 3
    grant = int(((priority + x + z) & 3) != 0)
    drop = int(((y ^ w ^ mixed) & 8) != 0)
    return mixed | (priority << 4) | (route << 8) | (grant << 10) | (drop << 11)

def compile_entry(key, permutations):
    axes = [(key >> 12) & 15, (key >> 8) & 15,
            (key >> 4) & 15, key & 15]
    ns = [node([axes[i] for i in perm]) for perm in permutations]
    grant = 1
    drop = 0
    route = 0
    priority = 0
    signature = 0
    for n in ns:
        grant &= (n >> 10) & 1
        drop |= (n >> 11) & 1
        route ^= (n >> 8) & 3
        priority += (n >> 4) & 15
        signature ^= n
    return (grant | (drop << 1) | ((route & 3) << 2) |
            ((priority & 15) << 4) | ((signature & 15) << 8))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--netlist", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.netlist).read_text(encoding="utf-8"))
    permutations = validate(spec)
    values = [compile_entry(k, permutations) for k in range(DOMAIN)]
    out = Path(args.output)
    with out.open("wb") as f:
        f.write(MAGIC)
        for value in values:
            f.write(struct.pack("<H", value))
    print(f"MATRIXFLOW_LUT_COMPILE_PASS domain={DOMAIN} output_bits=12 "
          f"payload_bytes={DOMAIN*2} file_bytes={len(MAGIC)+DOMAIN*2} "
          f"output={out}")

if __name__ == "__main__":
    main()
