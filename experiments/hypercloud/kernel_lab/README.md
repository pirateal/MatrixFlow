# HyperCloud Kernel Lab

CPU-only experiments for native host kernels, cache/memory diagnostics, tensor contraction order and bounded kernel selection.

## Experiments

- `gemm_kernel_lab.c`: deterministic INT64 GEMM; scalar reference vs cache-blocked implementation, exact element comparison and checksum.
- `tensor_contraction_lab.c`: exact integer `A[m,k] * B[k,n] * C[n,p]`; compares left/right association against an independent direct reference, estimates FLOP costs and reports median timings.
- `matrixflow_kernel_registry.h/.c`: small C ABI for statically linked precompiled kernels. The initial registry contains scalar and unrolled modulo-2^32 `add_u32` implementations. Selection validates the operation and architecture, checks feature requirements and minimum work size, and never loads or executes external code.
- `test_kernel_registry.c`: checks small/large selection, exact outputs, unknown operations and unknown architectures.

Memory diagnostics reuse `experiments/cache/cache_workset_bench.c`, which reports dependent pointer-chase latency and sequential scan bandwidth for working sets from 4 KiB through 16 MiB.

## Reproduce locally

```bash
cc -O3 -std=c11 -Wall -Wextra -Werror experiments/hypercloud/kernel_lab/gemm_kernel_lab.c -o gemm
./gemm 256 32 3

cc -O3 -std=c11 -Wall -Wextra -Werror experiments/hypercloud/kernel_lab/tensor_contraction_lab.c -o tensor
./tensor 64 16 64 16 3
./tensor 16 64 16 64 3

cc -O3 -std=c11 -Wall -Wextra -Werror -pedantic \
  -Iexperiments/hypercloud/kernel_lab \
  experiments/hypercloud/kernel_lab/matrixflow_kernel_registry.c \
  experiments/hypercloud/kernel_lab/test_kernel_registry.c -o registry-test
./registry-test

cc -O3 -std=c11 -Wall -Wextra -Werror \
  experiments/cache/cache_workset_bench.c -o cache-workset
./cache-workset --accesses 250000 --repeats 3
```

The unified GitHub Actions workflow runs these tests on x86-64 and ARM64, alongside FP4/MCCE correctness and existing HyperCloud test suites. Results, compiler vectorization reports, assembly and hardware inventory are uploaded as per-architecture artifacts.

## Interpretation

The contraction-order experiment demonstrates that operation ordering can change cost substantially for non-square intermediate shapes. The current implementation is a correctness-first dense integer prototype, not a general tensor-network optimizer.

The registry is intentionally a small safe prototype. It has no arbitrary JIT, plugin loading, downloaded executable code or claims of architecture-specific SIMD acceleration. Its current unrolled kernel is a compiler-visible optimization candidate, not yet proven faster than scalar. Promotion requires repeatable benchmarks on each target architecture.


## Initial backend measurements

The cross-architecture run `53172779966` exercised scalar, AVX2, AVX-512, NEON and SVE paths over seven working sets. Every backend produced matching checksums.

- x86-64 at 4 KiB: scalar about 1.57 Gops/s, AVX2 56.0 Gops/s, AVX-512 124.0 Gops/s.
- x86-64 at 16 MiB: scalar about 1.55 Gops/s, AVX2 23.8 Gops/s, AVX-512 25.9 Gops/s.
- ARM64 at 4 KiB: scalar about 1.86 Gops/s, NEON 12.0 Gops/s, SVE 12.1 Gops/s.
- ARM64 at 16 MiB: scalar about 1.82 Gops/s, NEON 11.1 Gops/s, SVE 10.7 Gops/s.

These are preliminary single-allocation measurements of this FP4 lane workload. They show substantial SIMD acceleration, but the larger working-set results are bandwidth-limited and the AVX2/AVX-512 gap narrows.

The add-kernel registry microbenchmark showed that four-way manual unrolling is not a universal win. It is slower on small arrays and has no consistent ARM64 advantage. The current policy therefore keeps ARM64 on the scalar implementation and selects the x86 unrolled candidate only from 1,048,576 elements upward, where two independent allocations showed a small positive signal. The candidate remains experimental pending broader repeatability.


- `tensor_chain_planner.py`: dynamic-programming matrix-chain/tensor-chain contraction-order planner with exact integer cost accounting and reconstructed parenthesization.
- `test_tensor_chain_planner.py`: validates the classic six-matrix reference (15,125 multiply-accumulates), cross-checks short chains against exhaustive search, and rejects invalid dimensions.

The unified workflow runs the planner tests on both x86-64 and ARM64 and verifies the classic reference result. This planner currently handles dense matrix chains; arbitrary tensor-network hypergraphs and contraction-width constraints remain future work.
