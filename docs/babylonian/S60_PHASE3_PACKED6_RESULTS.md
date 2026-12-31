# S60 Phase 3 Hosted Results — Packed-Six Arithmetic

**Date:** 2026-12-31  
**Workflow:** https://github.com/pirateal/MatrixFlow/actions/runs/52913119655  
**Branch:** `matrixflow-babylonian-s60-v1`  
**Tested commit:** `32834b280371c5e7a1ff49a33760f6cc3354aab9`

## Validation

- Ubuntu x86-64: success.
- Ubuntu ARM64: success.
- Python tests: 15/15 passed on both architectures.
- Native byte-digit and packed-six addition outputs matched exactly for all
  five working-set sizes on both architectures.
- Both native benchmarks compiled with warnings treated as errors.
- JSON Lines output validation passed.
- Artifacts: x86-64 `18308591031`; ARM64 `18308493817`.

## Measurements

Each item is an eight-digit S60 addition. The packed implementation reads
six-bit digits and writes a packed result inside the timed kernel. The byte
implementation uses one byte per digit. Values are median nanoseconds per
eight-digit item from nine timed samples. Speedup is byte time divided by
packed-six time; below 1.0 means packed-six is slower.

| Items | Operand bytes (byte / packed) | x86 byte ns/item | x86 packed6 ns/item | x86 speedup | ARM byte ns/item | ARM packed6 ns/item | ARM speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 / 3,072 | 4.338 | 27.873 | 0.156 | 6.184 | 16.928 | 0.365 |
| 4,096 | 32,768 / 24,576 | 4.287 | 27.729 | 0.155 | 6.167 | 16.915 | 0.365 |
| 32,768 | 262,144 / 196,608 | 4.308 | 32.700 | 0.132 | 6.167 | 18.004 | 0.343 |
| 262,144 | 2,097,152 / 1,572,864 | 4.317 | 33.774 | 0.128 | 6.167 | 18.034 | 0.342 |
| 1,048,576 | 8,388,608 / 6,291,456 | 4.331 | 31.931 | 0.136 | 6.170 | 18.084 | 0.341 |

Packed-six uses exactly 75% of the byte-digit storage (a 25% reduction) for
these complete digit arrays.

## Interpretation

1. Packed-six achieves the expected 25% storage reduction.
2. The current per-digit bit extraction/read-modify-write implementation is
   much slower: approximately 6.4–7.8 times slower on x86-64 and 2.7–2.9
   times slower on ARM64 for this eight-digit arithmetic kernel.
3. The benchmark is compute-heavy at these sizes and does not establish the
   point at which reduced memory traffic could compensate for bit manipulation.
4. This result rejects the current scalar packed-six arithmetic kernel as a
   performance default. It does not reject packed-six as a storage or transport
   format, nor does it reject block-unpack/vector-process/repack strategies.
5. A next implementation should decode a block into byte digits or machine
   words, perform many operations while unpacked, and repack once. Measure
   both compute-only and full end-to-end costs.

## Next design decision

Keep byte-per-digit as the S60 arithmetic baseline for now. Retain packed-six
for compact storage and network payload experiments. Prototype block-level
unpacking and vectorized processing before attempting to optimize individual
six-bit random-access operations.
