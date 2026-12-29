# MFVOL2 Stage 5 — Double-/Triple-Wind Transform Search

Status: implementation committed; native x86-64/ARM64 runner validation pending.

## Purpose

Measure whether composing several reversible integer-domain transforms before entropy coding exposes structure that a single transform misses. "Wind" is MatrixFlow research terminology: one exact reversible transform. Double wind is an ordered pair; triple wind is an ordered triple.

## Implemented transforms

1. Delta modulo 256.
2. Causal XOR difference.
3. 16-byte lane transpose.
4. Byte reversal.
5. Causal integer lattice prediction residual.
6. Bit-plane transpose (bitshuffle).

The harness searches all ordered chains of one, two and three distinct transforms per 4 KiB tile. It compares candidates against raw storage and direct zlib level 9. Chain metadata and framing overhead are charged in the candidate size. A candidate is retained only if it beats raw.

Every chosen chain is decoded by applying inverse transforms in reverse order. The original tile must match byte-for-byte. Per-tile choices, chain selections, sizes and SHA-256 hashes are reported.

## Files

- `experiments/reversible_storage/mfvol2_wind_search.py`
- `experiments/reversible_storage/compare_mfvol2_wind.py`
- `docs/storage/MATRIXFLOW_COMPUTATIONAL_STORAGE_RESEARCH_PROGRAM.md`
- Workflow: `.github/workflows/matrixflow-reversible-storage-lab.yml`

## Test corpus

The same four 256 KiB sources from Stage 4 are divided into 64 tiles:
- recurrence-generated lattice;
- approximately 1% sparse modifications;
- deterministic random;
- mixed recurrence/sparse/random/constant tiles.

The workflow runs on native x86-64 and ARM64 and compares exact chain decisions, encoded sizes and hashes.

## Important limits

This is a bounded search over a small transform registry, not a general compression guarantee. It does not yet serialize a production MFW record, integrate with MFVOL2 controller record kinds, use ANS, or account for distributed replication/parity. It also does not yet test held-out real-world data. Those are separate gates.

The lattice predictor residual is causal: its forward transform computes predictions from already reconstructed source bytes, and its inverse rebuilds those bytes in order. This makes the mapping exactly invertible.

## Interpretation

A triple-wind chain may be larger or slower than a single wind. Transform depth is not inherently beneficial. The controller must select by total measured cost, not by the number of passes. If no chain beats raw, raw is the correct answer.
