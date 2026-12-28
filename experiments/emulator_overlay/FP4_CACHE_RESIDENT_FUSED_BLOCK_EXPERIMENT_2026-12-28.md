# MatrixFlow FP4 Cache-Resident Fused Block — Experiment

## Question

Can the FP4 block reduce intermediate materialization by keeping its circuit state resident in cache and replacing an addressable per-tile scratch array with block-local temporary values?

This is a targeted experiment, not a claim that CPU cache becomes reconfigurable logic. The representation remains software bit-slicing on ordinary server CPUs.

## Compared paths

1. Scratch-array FP4: existing fused block schedule, with nine named mf_word64 scratch slots per tile.
2. Block-local FP4: same operation order and bit-plane primitives, but intermediates are local values inside one fused function. The compiler may keep some values in registers; generated assembly is needed to verify spills.
3. Scalar C: native 64-bit operations on each lane, serving as the correctness and performance reference.

All paths use the same deterministic initial values, recurrent state update, operation sequence and round counts. FP4 packing and unpacking are measured separately and included in end-to-end FP4 totals. The benchmark reports kernel-only and end-to-end times.

## Profiles

- 1 tile × 12,000 rounds
- 16 tiles × 2,500 rounds
- 128 tiles × 700 rounds

The state footprint per FP4 path is reported. Input, state, and scratch arrays are intentionally small; this is a compact cache-residency probe, not a broad capacity sweep.

## Validation and interpretation

The workflow runs on x86-64 and ARM64 GitHub-hosted runners. Every profile must produce matching checksums for scratch-array FP4, block-local FP4 and scalar C.

A local-temporary speedup is meaningful only if it survives the complete pack + kernel + unpack measurement. A faster kernel with a slower total is not an end-to-end win. The compiler may still spill local temporaries to stack; inspect generated assembly before attributing any improvement to register residency.

No hardware performance counters are claimed. Wall-clock timings are short microbenchmarks and should be interpreted as comparative evidence on the named runner guests, not universal CPU performance.

## Decision criteria

- If local FP4 improves kernel time but not end-to-end time, packing/unpacking remains a dominant barrier.
- If local FP4 is similar to scratch-array FP4, the compiler likely already scalar-replaced the fixed-index scratch array, or the primitive loops dominate.
- If local FP4 wins end-to-end on both architectures, inspect assembly and add a small cache/working-set probe before expanding the design.
- If both FP4 variants remain slower than scalar C, retain this as a negative result and move the next effort to a more compact circuit representation or a native scalar fast path.

## Reproduction

Run the GitHub Actions workflow **MatrixFlow FP4 Cache-Resident Fused Block** on branch matrixflow-three-architecture-lab.
