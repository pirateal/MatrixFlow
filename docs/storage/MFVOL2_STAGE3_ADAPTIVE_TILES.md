# MFVOL2 Stage 3 — Adaptive multidimensional tile experiment

**Status:** prototype integrated into the reversible-storage research workflow  
**Branch:** `matrixflow-reversible-multidimensional-storage-v1`  
**Scope:** independent tile-level representation selection; not yet a new on-disk MFVOL2 record format.

## Motivation

Stage 2 selects one representation for an entire 256 KiB logical block. Real data may contain multiple structures in the same block. Stage 3 tests whether subdividing a block into 4 KiB tiles allows each region to choose its own representation without sacrificing exactness.

## Prototype

`experiments/reversible_storage/mfvol2_adaptive_tiles.py` divides each 256 KiB block into 64 tiles of 4 KiB. Each tile is evaluated independently:

- raw tile bytes;
- bounded Stage 2A formula + 256-byte seed + exact sparse XOR residual.

A 12-byte tile descriptor is charged to every tile before comparing costs. The smaller complete tile representation is selected. The decoder follows the recorded tile map and reconstructs exact logical bytes. Unknown representations, truncated payloads and length mismatches fail closed.

The benchmark corpus contains:
- formula-generated lattice data;
- the same lattice with deterministic sparse modifications;
- deterministic random data;
- a mixed block alternating among those three tile classes.

The report records per-tile choices, logical bytes, payload bytes, descriptor bytes, estimated physical bytes, raw baseline, ratio and source/reconstruction SHA-256.

## Important accounting boundary

This first experiment charges the per-tile descriptor but does not yet serialize the tile map into the MFVOL2 append-only record format. Therefore `estimated_physical_bytes` is an explicit prototype estimate, not a measured on-disk volume size. It also excludes outer MFVOL2 record framing, volume indexes, filesystem allocation, redundancy and formula-library distribution. Stage 3 must not claim deployed storage savings until those costs are integrated and measured.

## Cross-architecture gate

The x86-64 and ARM64 jobs emit `mfvol2/adaptive-tile-report.json`. The comparator checks architecture identity, schema, tile size, representation decisions, tile maps, physical accounting and exact hashes. Timing is not included in semantic comparison.

## Next gate

If this experiment passes, integrate a serialized tile directory and tile payloads into a new typed MFVOL2 record, then measure the actual append-only volume size including all outer framing and generation history. Also add adversarial tests for malformed tile maps, duplicate/missing tile indices, invalid lengths and decoder bounds. Do not change MFVOL2 v2 interpretation in place; version any on-disk extension explicitly.
