#!/usr/bin/env python3
"""MF-01: deterministic FP4 circuit-fabric reference and short benchmark."""
from __future__ import annotations
import argparse
import random
import time

NODES = 64
MASK = 0x0F

def node_formula(a: int, b: int, node_id: int) -> int:
    return ((a * 3) ^ (b * 5) ^ (node_id * 7)) & MASK

def build_tables():
    return [[node_formula(a, b, n) for a in range(16) for b in range(16)]
            for n in range(NODES)]

def eval_lut(tables, inputs):
    return [tables[n][(a << 4) | b]
            for n, (a, b) in enumerate(inputs)]

def eval_specialized(inputs):
    return [node_formula(a, b, n) for n, (a, b) in enumerate(inputs)]

def pack_nibbles(table):
    packed = bytearray(128)
    for i, value in enumerate(table):
        if i & 1:
            packed[i >> 1] |= (value & MASK) << 4
        else:
            packed[i >> 1] = value & MASK
    return packed

def eval_packed(packed_tables, inputs):
    out = []
    for n, (a, b) in enumerate(inputs):
        index = (a << 4) | b
        byte = packed_tables[n][index >> 1]
        out.append((byte >> (4 if index & 1 else 0)) & MASK)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=0.20)
    args = parser.parse_args()
    rng = random.Random(0x4D463031)
    tables = build_tables()
    packed = [pack_nibbles(t) for t in tables]
    inputs = [(rng.randrange(16), rng.randrange(16)) for _ in range(NODES)]
    expected = eval_specialized(inputs)
    assert eval_lut(tables, inputs) == expected
    assert eval_packed(packed, inputs) == expected
    print("MF-01 correctness: PASS")
    print(f"nodes={NODES}; FP4 inputs=0..15; entries/node=256; packed bytes/node=128")
    for name, fn in (
        ("specialized", lambda: eval_specialized(inputs)),
        ("byte_lut", lambda: eval_lut(tables, inputs)),
        ("packed_nibble_lut", lambda: eval_packed(packed, inputs)),
    ):
        iterations = 0
        start = time.perf_counter()
        deadline = start + max(0.01, args.seconds)
        while time.perf_counter() < deadline:
            result = fn()
            iterations += 1
        elapsed = time.perf_counter() - start
        assert result == expected
        print(f"{name}: {iterations * NODES / elapsed:,.0f} node-evals/s "
              f"({iterations:,} sweeps; {elapsed:.3f}s)")

if __name__ == "__main__":
    main()
