# Pass 8 — 64-Way Bit-Sliced FP4 Logic

## Representation

A block of 64 logical FP4 nodes is represented by four 64-bit words:
`P[0]` stores bit zero for all nodes, `P[1]` bit one, and so on. Node i is reconstructed from bit i of the four planes.

This is a change in execution representation, not a different numeric format. Each node remains a four-bit symbol in 0..15. A bitwise CPU instruction can update 64 node lanes at once.

## Operations

- XOR and AND: one 64-bit operation per bit plane.
- Z16 addition: bit-sliced ripple-carry Boolean equations; carry is lane-local because each bit position in a word represents a separate node.
- GF(16) multiplication: polynomial convolution using plane-wise AND/XOR, then reduction modulo x^4+x+1.
- Nonlinear S-box: multiplicative inverse x^14 in GF(16), followed by the affine bit rotation/XOR map used in Pass 7.

The GF(16) arithmetic is not Z16 arithmetic and neither is IEEE FP4.

## Correctness strategy

The test uses 4,099 symbols, intentionally leaving a partial final 64-node block. It decodes the bit-sliced results and compares every output against a scalar byte-per-symbol oracle for all five operations.

## Performance methodology

The executable compares byte-per-symbol scalar processing with bit-sliced block processing. Input encoding is performed before timing, so the benchmark measures the operator kernel rather than conversion. Output allocation is included in both paths. Timings are medians of repeated runs and are specific to the GitHub CPU runner.

The bit-sliced path stores 32 bytes per 64 nodes, versus 64 bytes in the byte reference. Its 4-bit-per-node payload is 2× smaller. This comparison does not include an external interface's encoding/decoding costs.

## First GitHub CPU benchmark

The 1,048,576-node benchmark passed exact output comparisons for all five operators. Each 64-node block occupied 32 bytes of bit planes, for 524,288 bytes total versus 1,048,576 bytes in the byte-per-symbol reference.

| Operation | Byte reference (ms) | Bit-sliced (ms) | Measured ratio |
|---|---:|---:|---:|
| XOR | 0.855 | 0.0272 | 31.47× |
| AND | 0.923 | 0.0241 | 38.33× |
| Z16 addition | 0.750 | 0.0385 | 19.49× |
| GF16 multiply | 2.164 | 0.0676 | 32.01× |
| GF16 inverse-affine S-box | 18.510 | 0.0989 | 187.24× |

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/51549050801

### Important interpretation

These are promising results, but they are not yet a universal speedup claim. The scalar byte reference performs one operation per node; the bit-sliced version performs the same independent operation across 64 lanes using 64-bit Boolean instructions. This is the intended bit-parallel comparison. The S-box ratio is especially inflated by the scalar reference's per-symbol inverse search, whereas the bit-sliced path uses a fixed Boolean network. A fair production comparison should also include optimised byte/SIMD baselines and conversion/interface costs.

The result establishes that the four-plane representation is exact and can exploit substantial within-word parallelism on a conventional CPU. The next test should fuse recurrent neighbour interactions while keeping bit planes resident, rather than benchmark isolated operators alone.

## Interpretation

Bit-slicing is especially promising for Boolean logic because each machine word carries 64 independent lanes. Arithmetic and nonlinear transforms require more instructions, but can still exploit the same lane parallelism. The next architecture step is to fuse multiple lattice operations so intermediate bit planes remain resident in registers/cache instead of repeatedly decoding and re-encoding symbols.

No claim of clockless or zero-energy computation is implied: this is synchronous CPU execution that increases work per instruction through spatial bit-parallel representation.
