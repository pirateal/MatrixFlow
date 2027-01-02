# FP4 descriptor packing experiment — 2027-01-02

## Question

Does storing each LUT2 truth-table descriptor as a packed four-bit FP4 value
improve execution compared with one byte per descriptor?

## Method

The same 2-D north/west-dependent LUT circuit is executed in row-major order.
The only changed representation is the descriptor array:

- Byte representation: one byte per LUT2 descriptor (upper four bits unused).
- Packed FP4 representation: two four-bit descriptors per byte, with a nibble
  extraction in the hot loop.

The benchmark verifies the complete output arrays and checksums. Seven samples
alternate execution order; larger grids use repeated executions per sample.
It tests grids from 32 x 32 through 4096 x 4096 (16,777,216 LUT nodes).

## Initial results

Packed FP4 descriptors halve descriptor storage exactly. For example, the
largest grid uses 16 MiB of byte descriptors versus 8 MiB of packed descriptors.

However, the speed results are mixed. Small grids generally favour byte
descriptors because nibble extraction adds instructions without meaningful
memory-pressure relief. At larger sizes the packed form is sometimes slightly
faster and sometimes slightly slower. The current measurements do not establish
a reliable speed advantage from packing alone.

This is still a useful result: FP4's strongest immediate benefit is storage
density. To turn that into a speed benefit, MatrixFlow likely needs to process
packed descriptors in groups (bit-slicing/SIMD), fuse descriptor decode with
evaluation, or reduce other working-set traffic so that the saved bytes affect
the actual bottleneck.

## Limitations

- Single virtualised x86 host; no ARM comparison yet.
- No cache-miss counters were available.
- Byte outputs and boundary inputs are unchanged; only descriptors are packed.
- Timing is exploratory and shows host variability.

## Next experiment

Compare scalar nibble extraction with vectorised/bit-sliced evaluation over
multiple LUT nodes, while preserving exhaustive truth-table equivalence.


## Representative timing sample

A repeated sample on the same virtualised Xeon host produced these byte-time /
packed-time ratios (above 1 favours packed FP4):

| Grid | Nodes | Ratio |
|---|---:|---:|
| 256 x 256 | 65,536 | 0.92x |
| 512 x 512 | 262,144 | 1.09x |
| 1,024 x 1,024 | 1,048,576 | 0.98x |
| 2,048 x 2,048 | 4,194,304 | 1.04x |
| 4,096 x 4,096 | 16,777,216 | 0.98x |

These values reinforce the conclusion: packed FP4 reliably halves descriptor
bytes, but scalar nibble extraction does not yet yield a reliable throughput
improvement. Small percentage differences should be treated as measurement
noise or host-specific behaviour until independently repeated on dedicated
x86 and ARM machines.
