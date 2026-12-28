# MatrixFlow FP4 Compiler Code-Generation Audit (2026-12-28)

## Result

The code-generation audit completed successfully on both GitHub-hosted runner architectures.

- Workflow: https://github.com/actions/runs/52287096482
- x86-64 artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52287096482/artifacts/18044574689
- ARM64 artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52287096482/artifacts/18045942689
- Workflow source: `.github/workflows/matrixflow-fp4-codegen-audit.yml`

Artifacts contain compiler/host information, optimized assembly, full disassembly, GCC vectorization diagnostics and an instruction-family summary.

## Observations

### x86-64 guest

- Guest CPU model: AMD EPYC 9V45.
- Generated code contains YMM register references and AVX-family instructions.
- Audit summary: 1,552 YMM-register references, 1,199 AVX-family mnemonic matches, zero ZMM-register references.
- GCC reports a loop in the adapter source vectorized using 32-byte vectors.
- The pack loops and more complex bit-plane loops have missed-vectorization diagnostics.

The YMM/ZMM distinction matters: this run shows 256-bit YMM use, not evidence of ZMM-width AVX-512 execution in the inspected binary. The broad AVX-family mnemonic count is a text scan, not a performance counter.

### ARM64 guest

- Guest CPU model: Neoverse-V3.
- Generated code contains Advanced SIMD/NEON vector-register references.
- Audit summary: 748 vector-register references in the inspected disassembly.
- No SVE/SVE2 mnemonics were detected by the audit's selected mnemonic scan.
- GCC reports a loop in the adapter source vectorized using 16-byte vectors.
- Pack loops and several complex bit-plane loops have missed-vectorization diagnostics.

The SVE scan is a targeted mnemonic scan, not a formal proof that no SVE instruction can exist anywhere in the binary. The inspected hot path is predominantly ordinary AArch64 scalar instructions plus Advanced SIMD operations.

## Important code-generation finding

The generated assembly shows repeated memory-management work around the generic operation evaluator:
- `memset` calls or inlined memset sequences around operation results.
- `memcpy` calls/copies for intermediate bit-plane values.
- Large temporary register arrays and stack-resident bit-plane state.
- Some arithmetic and Boolean loops are scalarized rather than vectorized.

This aligns with the mixed TCG-like benchmark: the FP4 version is close to scalar on x86 and slower on ARM. The generic `eval64` interface clears the 512-byte output object before dispatching each operation, even when the operation will overwrite all planes or only needs to write a single predicate bit. Temporary materialization and clearing are avoidable costs.

The audit does not yet attribute a percentage of runtime to each cost. No hardware performance counters were collected.

## Optimization direction

Build a fused block-level FP4 evaluator that:
1. Removes the generic opcode switch from the hot block.
2. Writes only the bit planes each operation actually needs.
3. Avoids blanket 512-byte clears when the output is fully defined by the operation.
4. Keeps intermediates in a compact set of named bit-plane registers and reuses storage.
5. Uses explicit host-vector primitives only after a portable fused baseline exists.
6. Preserves the scalar block as the differential oracle.

The next benchmark should compare three implementations side by side:
- ordinary scalar C block,
- current generic FP4 evaluator,
- fused FP4 block evaluator.

Run the same profiles on x86-64 and ARM64 and report conversion cost separately from the persistent block kernel. Do not infer application-level QEMU performance from these results.
