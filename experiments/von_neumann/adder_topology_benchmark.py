#!/usr/bin/env python3
"""Portable, dependency-free adder topology correctness and timing harness.
Run: python adder_topology_benchmark.py [--random-cases N] [--seed N]
This is a software model, not a gate-level or physical-design benchmark.
"""
from __future__ import annotations
import argparse, json, random, time
from typing import Callable


def ripple(a: int, b: int, cin: int, width: int) -> tuple[int, int]:
    carry, out = cin, 0
    for bit in range(width):
        x, y = (a >> bit) & 1, (b >> bit) & 1
        p = x ^ y
        out |= (p ^ carry) << bit
        carry = (x & y) | (p & carry)
    return out, carry


def block_cla(a: int, b: int, cin: int, width: int, block: int = 4) -> tuple[int, int]:
    p = [(a >> i & 1) ^ (b >> i & 1) for i in range(width)]
    g = [(a >> i & 1) & (b >> i & 1) for i in range(width)]
    group_pairs = []
    for base in range(0, width, block):
        group_g, group_p = 0, 1
        for i in range(base, min(base + block, width)):
            group_g = g[i] | (p[i] & group_g)
            group_p &= p[i]
        group_pairs.append((group_g, group_p))
    # Lookahead equation computes every block carry from all preceding groups.
    group_carries = [cin]
    for j in range(1, len(group_pairs) + 1):
        carry, propagate = 0, 1
        for k in range(j - 1, -1, -1):
            gg, gp = group_pairs[k]
            carry |= propagate & gg
            propagate &= gp
        group_carries.append(carry | (propagate & cin))
    out = 0
    for group_index, base in enumerate(range(0, width, block)):
        c = group_carries[group_index]
        for i in range(base, min(base + block, width)):
            out |= (p[i] ^ c) << i
            c = g[i] | (p[i] & c)
    return out, group_carries[-1]


def brent_kung(a: int, b: int, cin: int, width: int) -> tuple[int, int]:
    p = [(a >> i & 1) ^ (b >> i & 1) for i in range(width)]
    g = [(a >> i & 1) & (b >> i & 1) for i in range(width)]
    G, P = g[:], p[:]
    stride = 1
    while stride < width:
        step, old_g, old_p = stride * 2, G[:], P[:]
        for i in range(step - 1, width, step):
            G[i] = old_g[i] | (old_p[i] & old_g[i-stride])
            P[i] = old_p[i] & old_p[i-stride]
        stride *= 2
    stride = width // 4
    while stride >= 1:
        step, old_g, old_p = stride * 2, G[:], P[:]
        for i in range(3 * stride - 1, width, step):
            G[i] = old_g[i] | (old_p[i] & old_g[i-stride])
            P[i] = old_p[i] & old_p[i-stride]
        stride //= 2
    carries = [cin] + [G[i] | (P[i] & cin) for i in range(width)]
    out = sum((p[i] ^ carries[i]) << i for i in range(width))
    return out, carries[-1]


def kogge_stone(a: int, b: int, cin: int, width: int) -> tuple[int, int]:
    p = [(a >> i & 1) ^ (b >> i & 1) for i in range(width)]
    g = [(a >> i & 1) & (b >> i & 1) for i in range(width)]
    G, P, stride = g[:], p[:], 1
    while stride < width:
        old_g, old_p = G[:], P[:]
        for i in range(stride, width):
            G[i] = old_g[i] | (old_p[i] & old_g[i-stride])
            P[i] = old_p[i] & old_p[i-stride]
        stride *= 2
    carries = [cin] + [G[i] | (P[i] & cin) for i in range(width)]
    out = sum((p[i] ^ carries[i]) << i for i in range(width))
    return out, carries[-1]


def matrixflow_hierarchical_4(a: int, b: int, cin: int, width: int) -> tuple[int, int]:
    """4-bit local lattice operators composed as group generate/propagate pairs."""
    p = [(a >> i & 1) ^ (b >> i & 1) for i in range(width)]
    g = [(a >> i & 1) & (b >> i & 1) for i in range(width)]
    groups = []
    for base in range(0, width, 4):
        gg, gp = 0, 1
        for i in range(base, min(base + 4, width)):
            gg = g[i] | (p[i] & gg)
            gp &= p[i]
        groups.append((gg, gp))
    group_carries = [cin]
    for gg, gp in groups:
        group_carries.append(gg | (gp & group_carries[-1]))
    out, final_carry = 0, cin
    for group_index, base in enumerate(range(0, width, 4)):
        c = group_carries[group_index]
        for i in range(base, min(base + 4, width)):
            out |= (p[i] ^ c) << i
            c = g[i] | (p[i] & c)
        final_carry = c
    return out, final_carry


def reference(a: int, b: int, cin: int, width: int) -> tuple[int, int]:
    total = a + b + cin
    return total & ((1 << width) - 1), (total >> width) & 1


def directed(width: int):
    mask = (1 << width) - 1
    aa = int('10' * ((width + 1) // 2), 2) & mask
    bb = int('01' * ((width + 1) // 2), 2) & mask
    values = [0, 1, 2, mask, mask - 1, aa, bb, 1 << (width - 1)]
    cases = {(a, b, c) for a in values for b in values for c in (0, 1)}
    cases.update([(mask, 1, 0), (mask >> 1, 1, 0), (mask, 0, 1), (0, 0, 0)])
    return sorted(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--random-cases', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=20261224)
    args = parser.parse_args()
    algorithms: dict[str, Callable] = {
        'ripple': ripple, 'block_cla_4': block_cla,
        'brent_kung_prefix': brent_kung, 'kogge_stone_prefix': kogge_stone,
        'matrixflow_hierarchical_4': matrixflow_hierarchical_4,
    }
    report = {'seed': args.seed, 'random_cases_per_width': args.random_cases,
              'note': 'Python functional/timing model only; not synthesized PPA.', 'results': []}
    rng = random.Random(args.seed)
    for width in (8, 16, 32, 64):
        cases = directed(width)
        if width == 8:
            cases = [(a, b, c) for a in range(256) for b in range(256) for c in (0, 1)]
        else:
            cases += [(rng.getrandbits(width), rng.getrandbits(width), rng.randrange(2))
                      for _ in range(args.random_cases)]
        for name, function in algorithms.items():
            start, checksum = time.perf_counter(), 0
            for a, b, cin in cases:
                actual, expected = function(a, b, cin, width), reference(a, b, cin, width)
                if actual != expected:
                    raise AssertionError({'algorithm': name, 'width': width, 'a': a, 'b': b,
                                          'cin': cin, 'actual': actual, 'expected': expected})
                checksum ^= actual[0] ^ (actual[1] << width)
            elapsed = time.perf_counter() - start
            report['results'].append({'width': width, 'algorithm': name, 'vectors': len(cases),
                                      'elapsed_seconds': round(elapsed, 6),
                                      'vectors_per_second': round(len(cases) / elapsed),
                                      'checksum': checksum, 'status': 'PASS'})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
