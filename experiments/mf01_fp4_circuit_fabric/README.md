# MF-01 — FP4 Circuit Fabric (CPU-first)

## Question

Can a fixed, programmable FP4 node fabric execute repeated small computations with less memory traffic or lower latency than equivalent specialized CPU code?

This is an experiment, not an assumed speedup. Lookup tables may be slower than arithmetic because of indexing, dependency chains, and cache effects.

## Node definition

Each node accepts two 4-bit values, a and b, and returns one 4-bit value:

    y = LUT[node][(a << 4) | b]

There are 16 × 16 = 256 possible input pairs. Since each output is a nibble, a complete table occupies 128 bytes when two outputs are packed per byte. A 64-node fabric therefore needs 8 KiB of packed tables.

The first prototype uses a deterministic function to populate the tables, allowing an exact specialized-arithmetic reference. Later experiments can load arbitrary truth tables.

## Phase 1 deliverables

- mf01_fp4_fabric.py: Python correctness reference and short benchmark.
- mf01_fp4_fabric.cpp: dependency-free C++17 benchmark.
- Three equivalent paths: specialized arithmetic, byte-addressed LUT, packed-nibble LUT.
- Deterministic inputs, correctness assertions, and short default runs.

## Run

    python experiments/mf01_fp4_circuit_fabric/mf01_fp4_fabric.py

    g++ -O3 -march=native -std=c++17 mf01_fp4_fabric.cpp -o mf01_fp4_fabric
    ./mf01_fp4_fabric 0.20

Compile without -march=native when building a portable baseline. Record compiler version and flags with every result.

## Measurement rules

1. Correctness must pass before timing is considered.
2. Keep each run short; repeat a few times rather than launching a large sweep.
3. Compare node evaluations per second, not just loop iterations.
4. Record CPU model, compiler, flags, OS, and whether the process was pinned.
5. Separate table construction from steady-state execution.
6. Do not claim a cache or energy advantage without measuring it.

## Next steps after Phase 1

- Add 8×8, 16×16, and 32×32 topology sizes.
- Add a real dependency graph and controlled feedback only after the independent-node baseline is stable.
- Add AVX2/SIMD variants and hardware-counter collection where available.
- Then test multi-core partitioning. Do not mix network/distributed overhead into the first benchmark.

## Initial hypothesis

The packed representation halves table storage relative to byte outputs (128 B versus 256 B per node), but adds nibble extraction. Whether this improves performance is an empirical question.
