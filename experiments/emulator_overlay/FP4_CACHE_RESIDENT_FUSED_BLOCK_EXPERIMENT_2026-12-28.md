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


## Measured results — GitHub Actions run 52289251120

Run: https://github.com/actions/runs/52289251120

Both x86-64 and ARM64 jobs completed successfully. All three checksums matched on both architectures.

### x86-64 — AMD EPYC 9V45 guest

| Tiles | Scratch FP4 total | Local FP4 total | Scalar C | Local vs scalar |
|---:|---:|---:|---:|---:|
| 1 | 0.003977 s | 0.003511 s | 0.000232 s | 0.066× |
| 16 | 0.012802 s | 0.012287 s | 0.000653 s | 0.053× |
| 128 | 0.033922 s | 0.030045 s | 0.001481 s | 0.049× |

The block-local version improves on the scratch-array FP4 path by about 11.7%, 4.0%, and 11.4% respectively, but remains roughly 15–20× slower than scalar C.

### ARM64 — Neoverse-V3 guest

| Tiles | Scratch FP4 total | Local FP4 total | Scalar C | Local vs scalar |
|---:|---:|---:|---:|---:|
| 1 | 0.004374 s | 0.005326 s | 0.000898 s | 0.169× |
| 16 | 0.016417 s | 0.017843 s | 0.002995 s | 0.168× |
| 128 | 0.039241 s | 0.042663 s | 0.006737 s | 0.158× |

On ARM64, block-local temporaries are slower than the scratch-array implementation by about 21.8%, 8.7%, and 8.7%. They are about 5.9–6.3× slower than scalar C.

### Interpretation

The local-temporary transformation is architecture-dependent and does not deliver a general win. It modestly helps x86-64, but regresses ARM64. This suggests that explicit local values do not automatically become cheaper register-resident state; register pressure, compiler allocation and spills may outweigh the avoided scratch-array addressing.

The measured pack/unpack costs are small relative to the FP4 kernel in these particular profiles. Therefore the main bottleneck is not just conversion: the 64-plane software operations and their carry/compare recurrences are expensive compared with native 64-bit scalar arithmetic.

The 128-tile FP4 state alone is 64 KiB per path. The full live working set is larger because it also includes packed inputs, scratch values and scalar reference arrays. This experiment did not collect cache-miss or hardware-counter data, so it does not prove which cache level contains every structure.

### Decision

Do not adopt block-local temporaries as the universal evaluator. Keep the scratch-array path as the portable reference and treat the local version as an x86-specific candidate pending assembly/spill inspection. The next useful investigation is not a larger SIMD sweep: inspect generated code and reduce the number of bit-plane operations per guest operation, or introduce a hybrid path that executes arithmetic-heavy operations natively while retaining FP4 for logic-dense regions.

Artifacts:
- x86-64: https://github.com/actions/runs/52289251120/artifacts/18047936281
- ARM64: https://github.com/actions/runs/52289251120/artifacts/18046058845
