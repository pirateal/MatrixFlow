# MatrixFlow Native C11 Cache Compute Lab

This experiment moves the first cache/layout and cell-width comparisons into a
small dependency-free C11 executable. It is a native CPU benchmark, not an FPGA
measurement and not a claim that working-set size alone identifies cache hits.

## Build and run

On Ubuntu x86-64 or ARM64 with a C11 compiler:

```bash
cc -std=c11 -O3 -Wall -Wextra -Werror \
  experiments/hardware_pool/native_cache_compute.c \
  -o /tmp/matrixflow-native-cache-compute

/tmp/matrixflow-native-cache-compute --self-test
/tmp/matrixflow-native-cache-compute --quick
/tmp/matrixflow-native-cache-compute
```

The Python qualification wrapper performs the same strict compile, runs the
self-test, runs the quick benchmark, and checks that all expected result lines
are verified:

```bash
python3 experiments/hardware_pool/test_native_cache_compute.py
python3 experiments/hardware_pool/test_native_cache_compute.py --full
```

## Compared paths

* **FP4 byte baseline:** one byte per cell, 4-bit inputs, addition modulo 16.
* **FP4 packed:** two 4-bit results per byte, same modulo-16 semantics.
* **FP8 byte carry:** one byte per cell, the same 4-bit inputs but the full
  0..30 addition result is retained. This is MatrixFlow byte-cell arithmetic,
  not IEEE E4M3/E5M2 floating point.
* **Traversal:** linear, 4 KiB tiled, and 64-byte lane-interleaved reads over
  the same generated FP4 byte-baseline output.

Each kernel reports monotonic elapsed time, cells/s, storage bytes, checksum,
and a 64-bit FNV-1a content hash. The self-test unpacks the packed FP4 output
and compares every cell against the byte baseline, then checks traversal
checksums. The hash is a compact regression fingerprint, not a cryptographic
integrity claim; distributed campaign tasks continue to use SHA-256.

## Working sets and host inventory

The full run uses 64 KiB, 512 KiB, 4 MiB and 16 MiB arrays. The quick CI run
uses 64 KiB and 512 KiB to keep runner time short. CI now runs the full
four-size set on both architectures. The program records the
kernel-reported machine architecture and reads Linux cache level, type, size,
and coherency-line-size metadata from sysfs when exposed.

These requested working-set sizes are not assumed to map to particular cache
levels. Hosted runners are virtualized and may share host resources. Results
are affected by CPU model, compiler, frequency policy, thermal state, runner
contention, and memory placement. Compare repeated runs on the same runner
class and retain raw logs.

## Hardware counters

The CI workflow attempts Linux `perf stat` for cycles, instructions,
cache-references and cache-misses. Counter access is optional: hosted-runner
kernel policy, PMU virtualization, event support or permissions may deny it.
The job records unavailable status rather than failing or fabricating values.
A successful `perf stat` invocation is still subject to the runner's virtual
PMU semantics; record the actual host and event output.

## CI

`.github/workflows/matrixflow-native-cache-compute-c11.yml` builds and runs
on hosted Ubuntu x86-64 and ARM64. It uploads per-architecture logs and
counter-attempt output. This is a native C11 cross-architecture CI comparison;
it does not yet submit these kernels as remote Hypercloud task capabilities.
The next integration step is to wrap these fixed, bounded native workloads
behind the existing HardwarePool allowlist and leases, after the local C11
results are stable.

## Interpretation boundary

The packed FP4 path halves output storage relative to the FP4 byte baseline,
but bit packing may add instruction and indexing overhead. FP8 byte-carry
has different arithmetic semantics and must not be treated as an apples-to-
apples correctness substitute for modulo-16 FP4. Timing alone does not prove
a cache hit-rate improvement. Use available PMU counters and controlled
same-host repetitions before drawing cache-performance conclusions.


## Initial hosted-runner results (2027-01-01)

Workflow run [#53132049590](https://github.com/pirateal/MatrixFlow/actions/runs/53132049590)
completed successfully on both runner architectures. Each architecture passed
the strict C11 build, the 100,003-cell exhaustive packed/unpacked self-test,
and all 12 arithmetic plus 12 traversal result checks across the four working
sets.

| Measurement | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---:|---:|
| Guest-visible L1 data cache | 48 KiB | 64 KiB |
| Guest-visible L2 cache | 2 MiB | 3 MiB |
| Guest-visible L3 cache | 480 MiB | 96 MiB |
| 16 MiB FP4 byte baseline | 7.346 ms | 6.944 ms |
| 16 MiB packed FP4 | 20.020 ms | 14.865 ms |
| 16 MiB FP8 byte-carry | 7.995 ms | 7.767 ms |
| 16 MiB linear traversal | 3.720 ms | 2.645 ms |
| 16 MiB tiled traversal | 2.763 ms | 2.654 ms |
| 16 MiB line-interleaved traversal | 36.218 ms | 15.780 ms |

Interpretation is intentionally narrow:

* Packed FP4 used exactly half the output storage, and every unpacked cell
  matched the byte FP4 baseline. In this scalar C implementation, packing was
  slower (about 2.7x on this x86 guest and 2.1x on this ARM guest). This is a
  useful baseline for later SIMD/vectorized packing, not evidence that FP4 is
  intrinsically slower.
* The 16 MiB tiled traversal was about 1.35x faster than linear on the x86
  guest, while effectively tied with linear on ARM. The interleaved traversal
  was substantially slower on both. This suggests access-order overhead is
  material, but does not prove cache misses or a universal tile advantage.
* The FP8 byte-carry kernel has different arithmetic semantics (retains the
  carry) and is reported for throughput/container comparison only.
* Hardware PMU counters were unavailable on both hosted guests because
  `perf stat` could not access the requested events. No cache-miss counts are
  claimed. Cache sizes above are guest-visible sysfs inventory, not a guarantee
  of exclusive physical cache allocation.

Raw logs and counter-attempt output are retained in the workflow artifacts:
[x86-64](https://github.com/pirateal/MatrixFlow/actions/runs/53132049590/artifacts/18398995470)
and [ARM64](https://github.com/pirateal/MatrixFlow/actions/runs/53132049590/artifacts/18398167440).
