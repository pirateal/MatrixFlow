# MatrixFlow FP4 Multi-Accumulator Benchmark Results (2026-12-28)

## Result

**PASS on both x86-64 and ARM64.** Four independent recurrent bit-sliced accumulators each execute a dependent 14-operation chain. All three profiles on both architectures match the scalar reference checksum exactly.

- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52286708455
- x86-64 runner job: AMD EPYC 9V45, four guest-visible CPUs.
- ARM64 runner job: ARM Neoverse-N2, four guest-visible CPUs.
- Artifacts: [workflow artifacts](https://github.com/pirateal/MatrixFlow/actions/runs/52286708455)
- Source: `matrixflow_tcg_fp4_multiaccum.c`
- Workflow: `.github/workflows/matrixflow-fp4-multiaccum.yml`

## Method

Each profile maintains four independent recurrent accumulators. Every accumulator holds 64 lanes of 64-bit values in bit-sliced form. Each round advances all four chains through the same 14 operations:

ADD, XOR, SHL 3, SUB, OR, SAR 2, AND, ADD, ULT, XOR, SHR 5, ADD, NE, OR.

The input operands are packed once, all four bit-sliced states remain persistent across rounds, and results are unpacked once. The scalar reference runs the same per-lane operation sequence. The final aggregate checksums must match for the workflow to pass.

Profiles:
- 1 tile × 4 accumulators × 12,000 rounds = 3.072 million value-rounds.
- 16 tiles × 4 accumulators × 2,500 rounds = 10.24 million value-rounds.
- 128 tiles × 4 accumulators × 700 rounds = 22.9376 million value-rounds.

A value-round is one 64-bit lane advanced through the full 14-operation chain, not one instruction.

## Measurements

### x86-64 — AMD EPYC 9V45 guest

| Profile | FP4 total (s) | Scalar total (s) | FP4 value-rounds/s (M) | Scalar value-rounds/s (M) | Speedup |
|---|---:|---:|---:|---:|---:|
| 1 tile | 0.0114257 | 0.0671322 | 268.87 | 45.76 | 5.88× |
| 16 tiles | 0.0439671 | 0.2198667 | 232.90 | 46.57 | 5.00× |
| 128 tiles | 0.1065852 | 0.5030633 | 215.20 | 45.60 | 4.72× |

### ARM64 — Neoverse-N2 guest

| Profile | FP4 total (s) | Scalar total (s) | FP4 value-rounds/s (M) | Scalar value-rounds/s (M) | Speedup |
|---|---:|---:|---:|---:|---:|
| 1 tile | 0.0222827 | 0.0889173 | 137.87 | 34.55 | 3.99× |
| 16 tiles | 0.0769641 | 0.2960740 | 133.05 | 34.59 | 3.85× |
| 128 tiles | 0.1825321 | 0.6630234 | 125.66 | 34.60 | 3.63× |

Checksums match on both architectures:
- 1 tile: `55453fcf7064032b`
- 16 tiles: `e8b0502579e47279`
- 128 tiles: `6d12ef8e75ad7c0c`

## Interpretation

The multi-accumulator test removes the assumption that only one independent chain is active. The measured speed advantage remains on both ISA families: 4.72×–5.88× on the x86-64 runner and 3.63×–3.99× on the ARM64 runner.

This is consistent with the persistent representation hypothesis: amortizing conversion across many operations allows the bit-sliced circuit representation to perform useful work without repeated pack/unpack overhead. Four independent chains provide a more realistic scheduling shape than a single dependency chain, but this remains a microbenchmark and not a complete TCG basic-block workload.

The results do not establish exclusive physical runner resources, equal CPU frequency, equal power, explicit SIMD usage, or end-to-end QEMU acceleration. The runners are different virtualized environments. The code uses portable C bit-plane operations and compiler targeting via `-march=native`; it does not directly invoke AVX or SVE intrinsics.

## Next engineering step

Inspect the generated x86-64 and AArch64 assembly and add a mixed TCG-like basic-block benchmark with:
- independent arithmetic chains,
- data dependencies between selected operations,
- register-like temporary reuse,
- conditional/select operations,
- a small number of memory loads/stores.

Keep the same scalar differential oracle and checksum checks. Do not integrate as a default QEMU backend until a narrow QEMU TCG adapter passes differential tests and demonstrates an application-level benefit.
