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
