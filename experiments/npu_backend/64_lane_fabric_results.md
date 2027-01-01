# MatrixFlow 64-lane bit-sliced fabric test results

Date: 2027-01-02 (UTC date in GitHub Actions: 2027-01-01)
Branch: `matrixflow-npu-heterogeneous-research-v1`
GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/53164682084
Commit tested: `72db313a822d865f8de1c217b6f280e1aeaf5fb6`

## Correctness

Both native runner architectures passed:
- 16 LUT2 truth-table functions across 64 bit positions.
- Exhaustive four-bit ALU operation/input combinations (16 × 16 × 4 = 1,024).
- MF4-0 tiny instruction-core execution: gate-built ALU matched scalar reference, including final registers, program counter and retired instruction count.
- The earlier fused C ABI test: 1,024 exhaustive combinations, 65,536 deterministic randomized inputs and null/empty argument validation.
- Benchmark output checksums matched between scalar and bit-sliced implementations at every tested size.

| Runner | Architecture | Result |
|---|---|---|
| GitHub Ubuntu | x86_64 | PASS |
| GitHub Ubuntu ARM | aarch64 | PASS |

## Large-case compute-kernel measurements

The largest case used 1,048,576 independent four-bit ALU lanes. The benchmark reports lane-results per second. The bit-sliced implementation processes 64 independent lanes in parallel across 64-bit planes.

| Architecture | Scalar reference | 64-lane bit-sliced | Kernel ratio |
|---|---:|---:|---:|
| x86_64 | 186.67 M lane-results/s | 12.35 B lane-results/s | 66.2× |
| aarch64 | 307.26 M lane-results/s | 21.87 B lane-results/s | 71.2× |

The checksums were identical on each architecture:
`e92963d144aa0a28`.

The bit-sliced tile working set reported by the benchmark was 1,835,008 bytes for the 1,048,576-lane case, compared with 4,194,304 logical input bytes in the scalar representation.

## Important benchmark boundary

These ratios are **compute-kernel measurements, not end-to-end application speedups**. The existing benchmark packs the inputs into bit planes before timing, times the scalar and bit-sliced compute loops separately, and unpacks/checks the bit-sliced output after the timed section. It does not include input packing, output unpacking, allocation, network transfer, or a Qualcomm runtime launch.

The result demonstrates that this CPU bit-sliced representation can exploit 64-bit word parallelism and a compact tile layout on both x86_64 and ARM64. It does not demonstrate an NPU speedup, and the 64 logical lanes are software bit lanes, not 64 physical NPU cores.

## Next experiment

Add a fair end-to-end benchmark that times pack + compute + unpack against the scalar reference, then define a QNN UDO tensor contract for the same operation. Only after that should we compare with HTP execution on a supported Qualcomm device.
