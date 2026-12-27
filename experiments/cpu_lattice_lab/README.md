# MatrixFlow CPU Lattice Lab

This lab separates exact arithmetic, representation transforms, and performance
claims. Every optimized path is checked against an exact reference before timing
results are accepted.

## Implemented CPU paths

- Packed signed INT4 dot-product reference (two's-complement nibbles).
- Optional AVX2 packed dot-product and tiled GEMM baselines.
- Decode-once INT4 GEMM baseline, including full unpack cost.
- **Staged tile-reuse INT4 GEMM:** decodes active A and B tiles into scratch
  buffers, then reuses each decoded A value across the output-column tile and
  each decoded B value across the output-row tile. Sweeps 2x2, 2x4, 2x8,
  4x2, 4x4, 4x8, 8x2, 8x4 and 8x8 output tiles with K tiles of 32.
- **Staged AVX2 multi-output INT4 GEMM:** stages B tiles in reduction-major order
  and maps eight AVX2 lanes to eight output columns. Each A value is broadcast
  once per reduction coordinate and multiplied against eight B values while
  eight independent int32 accumulators remain in registers. The benchmark
  compares the complete staged scalar and AVX2 paths, plus the packed reference,
  across M tiles of 2/4/8 and K tiles of 32/64. It runs only on AVX2 workflow
  variants and checks exact output equality before timing.

- **Nonlinear 4D FP4 lattice transform:** a triangular cross-axis mapping over
  Z16. Each coordinate is a nibble; later axes depend nonlinearly on earlier
  axes. The inverse is applied in reverse order and exhaustively checked over
  all 16^4 = 65,536 possible cells.

The 4D experiment is a structural correctness proof, not a performance or
compression claim. It establishes an exactly reversible nonlinear coordinate
mixing primitive that can be used as a building block for subsequent
lattice-compute experiments.

## Run locally

~~~~
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic experiments/cpu_lattice_lab/staged_reuse_int4_gemm.cpp -o staged_reuse_int4_gemm
./staged_reuse_int4_gemm 128 5

g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic experiments/cpu_lattice_lab/cross_lattice_fp4.cpp -o cross_lattice_fp4
./cross_lattice_fp4
~~~~

The existing packed and AVX2 baselines can be built using the commands in the
source files and the workflow.

## Measurement rules

- Compare speed only within the same runner and build.
- Include decode/staging cost; do not compare a pre-decoded kernel alone with a
  packed end-to-end path.
- Keep hardware details and working-set sizes with each result.
- Treat exactness and speed as separate outcomes.
- A representation is useful for acceleration only if the complete
  load/decode/compute/store path improves latency or data movement.

## CI execution

Four GitHub-hosted Ubuntu jobs run portable and AVX2 builds on Ubuntu 22.04 and
24.04. Each job has a 15-minute hard timeout, runs bounded correctness and
benchmark sweeps, and uploads compact text artifacts. The previous two-hour
soak loop has been removed from this workflow; endurance testing is a separate,
opt-in activity rather than part of normal development.
