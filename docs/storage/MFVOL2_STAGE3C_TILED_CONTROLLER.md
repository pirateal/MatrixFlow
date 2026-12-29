# MFVOL2 Stage 3C — Tiled records integrated into the controller

**Status:** implementation and cross-architecture validation pending.  
**Branch:** `matrixflow-mfvol2-tiled-controller-v1`.

## Controller integration

Stage 3C adds `TILED_BLOCK = 3` as a new record kind while retaining the existing MFVOL2 v2 volume header and record framing. Existing raw (kind 1) and computed (kind 2) records retain their previous interpretation. The tiled payload remains the bounded `MFT3` version-1 format defined in Stage 3B.

The controller accepts `representation="tiled"` on `write_block`, stores the complete serialized tile payload inside the normal append-only record, and transparently reconstructs it through `read_block`. The outer payload SHA-256, sequence, generation, commit trailer and logical-block length remain authoritative. No arbitrary code execution is introduced: tile formula decoding uses the closed Stage 2A registry.

## Validation and accounting

`test_mfvol2_tiled_records.py` tests four 256 KiB datasets: formula-generated, sparse-modified, deterministic random and mixed tiles. It records the actual tiled payload length plus the outer MFVOL2 record header and commit trailer. The report also captures complete volume size after a second generation.

The integration test exercises tiled writes and exact reads; raw replacement as a later generation; logical seek, rewind and spacing; remount and full verification; incomplete-tail truncation; and committed-payload corruption rejection.

The cross-architecture comparator requires matching record kinds, payload and outer-record sizes, volume size, source/reconstructed hashes, and recovery invariants on x86-64 and ARM64.

## Compatibility boundary

This is an additive record-kind extension within the experimental MFVOL2 v2 controller. It does not reinterpret existing raw or computed records. A future stable format specification should explicitly freeze kind-3 semantics and document reader compatibility before external deployment.

## Next gate

Do not claim end-to-end storage savings from the inner MFT3 payload alone. Stage 3C measures outer-record and volume-size costs, but filesystem allocation, replication, checkpoints, formula-library distribution and indexing remain outside the measurement. After native CI passes, investigate automatic representation selection among raw, computed and tiled records without changing existing defaults.
