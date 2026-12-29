# MFVOL2 Stage 3B — Serialized adaptive tile record

**Status:** prototype and native x86-64/ARM64 tests added; CI result pending.  
**Format scope:** experimental payload magic `MFT3`, version 1. This is not yet an enabled MFVOL2 controller record kind.

## Record layout

The prototype encodes a fixed-size logical block as:

1. Header: magic, version, tile count and logical byte count.
2. Canonical directory: one fixed-size entry per tile, containing sequential tile index, representation ID, logical length, encoded payload length and SHA-256 of reconstructed tile bytes.
3. Concatenated tile payloads.
4. SHA-256 over the complete header, directory and payload region.

Tiles are 4 KiB; a full 256 KiB block has 64 tiles. Each tile chooses either raw bytes or the bounded Stage 2A seed/formula/XOR-residual envelope. The decoder rejects unknown versions and representation IDs, noncanonical tile order, invalid lengths, truncation, trailing bytes, whole-record checksum mismatch and reconstructed tile hash mismatch.

## Accounting

Unlike Stage 3A's estimated per-tile accounting, this prototype measures the actual serialized payload length, including the header, directory, tile payloads and trailing digest. It still excludes the outer MFVOL2 append-only record header/trailer, volume index, filesystem allocation, replication and any separately stored formula-library cost. Those must be included before claiming end-to-end volume savings.

## Validation

`test_mfvol2_tiled_record.py` runs on both native architectures and emits per-corpus record sizes and hashes. The cross-architecture comparator requires identical serialized record sizes, record hashes, source hashes and malformed-input rejection status.

Datasets: formula-generated, sparse-modified, deterministic random and mixed-tile blocks.

## Integration gate

Only after the cross-architecture run passes should this payload be integrated as a new typed controller record. Preserve raw fallback, generation history and append-only commit semantics. Do not reinterpret existing MFVOL2 v2 records in place; any permanent format extension requires an explicit version/record-kind decision and migration tests.
