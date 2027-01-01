# Director A — Hardware and Kernel Engineering

Owns HyperCloud hardware qualification and native computational kernels.

## Responsibilities
- CPU, cache, memory, NUMA and virtualization discovery.
- Portable C11 reference kernels.
- Cache blocking, loop ordering, fusion and register reuse experiments.
- SIMD feature detection and architecture-specific dispatch.
- Compiler diagnostics, disassembly and JIT feasibility.
- Repeatability, correctness gates and performance reporting.

## First execution sequence
1. Inventory the actual host runner.
2. Compile the portable GEMM laboratory.
3. Compare scalar and blocked kernels on identical data.
4. Sweep matrix sizes and tile sizes.
5. Compare native execution with QEMU TCG separately.
6. Extend to memory scan and pointer chase using existing cache diagnostics.

## Rules
- CPU-only; no CUDA or GPU runtimes.
- Never assume KVM is available.
- Never execute AVX/NEON/SVE without runtime feature detection.
- Correctness and reproducibility precede speed claims.
- VM-visible cache sizes do not imply exclusive physical cache ownership.
- Preserve raw reports as workflow artifacts.
