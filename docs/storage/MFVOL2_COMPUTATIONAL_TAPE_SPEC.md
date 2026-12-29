# MFVOL2 — MatrixFlow Computational Tape Specification (Draft)

**Status:** experimental design, Stage 1 controller prototype  
**Branch:** `matrixflow-reversible-multidimensional-storage-v1`  
**Predecessor:** MFVOL1 append-only record prototype  
**Compatibility:** MFVOL2 is a new format; MFVOL1 remains readable by its existing reader and is not silently reinterpreted.

## 1. Purpose

MFVOL2 treats a storage volume as an append-oriented tape with a controller that can locate, verify, reconstruct, and navigate logical data blocks. A logical block may be stored raw or represented by a computational description. The controller must preserve exact original bytes regardless of representation.

The format is not a claim of general-purpose compression. A shorter representation is possible only when the data has exploitable structure or shares information with other stored records. All comparisons must include the complete per-volume and shared-description cost.

## 2. Design principles

1. **Exactness first.** A successful read returns the original byte sequence or a clear integrity/reconstruction error.
2. **Raw is always valid.** Every block can fall back to raw storage.
3. **Append-only commit discipline.** Records become visible only after a complete commit marker and integrity check.
4. **Logical/physical separation.** A logical block address is independent of its append position.
5. **Controller-mediated access.** Applications use logical read/write/seek operations rather than parsing physical records.
6. **Cross-architecture determinism.** Encodings and reconstructed bytes must match on x86-64 and ARM64. Timing is reported separately.
7. **Bounded resource use.** Validate lengths, coordinates, nesting depth and decoder work before allocating or executing.
8. **No implicit execution.** Formula records are data/metadata in Stage 1. No arbitrary executable code is loaded from a volume.
9. **No silent repair.** Corruption is reported unless a future explicitly tested redundancy scheme can repair it.
10. **No main-branch merge without approval.**

## 3. Logical block model

Initial benchmark profile:

- Logical block size: 262,144 bytes (256 KiB).
- 100 logical blocks per benchmark volume (25 MiB original payload).
- Six unsigned 32-bit logical coordinates: `(x, y, z, t, p, c)`.
- A block identity is the coordinate tuple plus a generation number.
- Duplicate coordinates are allowed only as newer generations; the directory selects the latest committed generation while older records remain available for rewind/history.
- Partial final application blocks are represented with an explicit logical length and deterministic padding policy; padding is never returned as user data.

The initial controller may use an in-memory directory rebuilt by scanning the tape. A persistent directory/index record is a later optimization and must be reconstructible from committed records.

## 4. Physical record classes

MFVOL2 records are typed and versioned:

| Record | Meaning |
|---|---|
| VOLUME_MANIFEST | Volume identity, geometry, feature flags and format parameters |
| RAW_BLOCK | Exact untransformed block bytes |
| SEED | Seed material referenced by a reconstruction descriptor |
| FORMULA_DESCRIPTOR | Bounded declarative formula identifier and parameters |
| RESIDUAL | Exact correction bytes/positions for a reconstructed block |
| BLOCK_DESCRIPTOR | Logical address, generation, representation and references |
| CHECKPOINT | Controller/index snapshot with covered sequence range |
| JOURNAL | Transaction/commit metadata |
| INTEGRITY | Optional future group digest or parity metadata |

A block descriptor must identify all dependencies needed to reconstruct that block. Dependencies must resolve to earlier committed records in the same volume for Stage 1. Cross-volume references are deferred.

## 5. Record framing and commit

Each record contains:

- Record magic and format version.
- Monotonic sequence number.
- Record type and flags.
- Six-dimensional logical address where applicable.
- Generation and logical payload length where applicable.
- Encoded payload length.
- SHA-256 digest of the payload.
- Payload.
- Commit trailer containing a fixed magic and matching sequence.

A record is committed only when its full framing, payload digest and matching trailer validate. An incomplete final record may be truncated to the previous valid commit boundary. A malformed or digest-invalid committed record is corruption and must not be skipped as though it were an interrupted tail.

The existing MFVOL1 framing is not changed in place. MFVOL2 implementation must define its own constants and tests.

## 6. Controller command contract

Initial synchronous API:

- `mount(path)`: validate volume header and scan committed records.
- `unmount()`: close controller state cleanly.
- `write_block(coords, data, representation="raw")`: append a new generation and publish it only after commit.
- `read_block(coords, generation=None)`: return exact logical bytes.
- `seek(coords)`: position the logical cursor.
- `rewind()`: position before the first logical record.
- `space_forward(count=1)` / `space_backward(count=1)`: move through logical block history.
- `verify()`: validate framing, payload hashes, dependency references and reconstructed block hashes.
- `checkpoint()`: append a rebuildable index snapshot.
- `restore_checkpoint(id)`: rebuild controller state from a valid checkpoint plus later committed records.

Stage 1 implements raw blocks, logical addressing, generations, sequential navigation, scanning, verification and torn-tail recovery. Formula/seed/residual reconstruction and persistent checkpoints are separate subsequent stages.

## 7. Representation selection and accounting

A future adaptive encoder evaluates candidates per block or tile:

- Raw.
- Shared dictionary/reference.
- Seed + bounded formula + exact residual.
- Reversible transform + conventional lossless coder.
- Previous generation + exact delta.
- Other explicitly registered deterministic codecs.

Candidate selection minimizes **total incremental volume bytes**, not just payload bytes. Include descriptor, seed, residual, formula-library growth, indexes, checksums, alignment, and protection overhead. Shared costs are charged once at volume scope and amortized transparently across blocks.

If no candidate is smaller or safe, store RAW_BLOCK.

## 8. Recursive description encoding

Recursive description encoding is an experiment, not a format requirement. Each encoded layer must declare its input length, output length, decoder identity/version, dependencies and digest. Stop adding layers when the complete next-layer representation is not smaller. Enforce a maximum nesting depth and reject cycles or unresolved dependencies.

## 9. Integrity, recovery and security boundaries

Stage 1 uses per-record SHA-256 and commit trailers. It does not claim ECC, parity repair, authenticated encryption, tamper-proof metadata, or distributed replication. Those require separately specified and fault-injected stages.

Decoder inputs are untrusted. Formula descriptors must use a closed registry of bounded operations, integer widths, dimensions and iteration limits. No `eval`, dynamic module import, shell execution, or arbitrary native code execution is permitted.

## 10. Benchmark plan

A reproducible 100-block, 25 MiB corpus contains:

- 20 deterministic procedural/generated blocks.
- 20 structured matrix blocks.
- 20 blocks with controlled modifications.
- 20 repeated/related-pattern blocks.
- 20 cryptographically generated random blocks.

Report for each block and volume:

- Original logical bytes.
- Physical bytes, including all records and metadata.
- Representation and dependency IDs.
- Exactness and SHA-256.
- Encode/decode time and throughput.
- Random-access latency and sequential throughput.
- Peak memory and controller scan time.
- Recovery behavior under torn-write and bit-flip injection.

Compare raw, conventional lossless compression, and computational representations. Never describe a generator descriptor as general-purpose compression.

## 11. Validation gates

Stage 1 passes only if:

1. 100 blocks can be written and read byte-for-byte.
2. Duplicate-address generations preserve old history and select the latest by default.
3. Forward/backward navigation returns deterministic logical order.
4. A truncated final write is recoverable without losing earlier committed blocks.
5. A committed payload bit flip is detected.
6. Repeated scans rebuild the same logical directory.
7. x86-64 and ARM64 produce identical volume semantics and reconstructed hashes.
8. No test requires or modifies the repository's `main` branch.

## 12. Deferred features

Not in Stage 1: physical tape hardware, robotic cartridge management, ECC/parity repair, encryption/key management, compression claims, executable formula plugins, distributed replication, Cloudflare exposure, network transport, full 6D spatial query engine, and production filesystem integration.


## 13. Stage 2A — bounded computational codec

Stage 2A adds an independently tested representation candidate; it does not yet change MFVOL2 on-disk record types or the Stage 1 controller's raw-block read/write path.

- Formula registry ID 1 is a fixed 2D byte-lattice recurrence, with a 256-byte seed and a maximum logical block size of 256 KiB.
- The codec stores a fixed envelope, formula ID, seed and sparse XOR residual. The envelope carries explicit seed and residual lengths.
- The decoder accepts only the closed numeric registry ID. It does not evaluate expressions, import modules, load plugins, or execute volume-supplied code.
- Residual varints must be canonical; positions must be strictly increasing and in range; truncation, trailing bytes, unknown IDs and oversized inputs are rejected.
- The selector chooses the computational representation only when its complete encoded payload is smaller than the raw block. Otherwise it returns the raw bytes unchanged.
- Exact reconstruction is checked before a candidate is returned. SHA-256 values are reported for source and reconstructed bytes.

The Stage 2A test corpus covers formula-only data, sparse modifications, deterministic random data, raw fallback, unknown formula IDs and malformed residuals. This stage proves a bounded codec candidate, not yet its integration into MFVOL2 record framing, generation history or controller navigation. The next gate is to add a typed computed-block record whose dependencies are self-contained and whose reads pass through the existing controller API.


## 14. Stage 2B — computed records in the controller

The controller now recognizes two committed block record kinds:

- `RAW_BLOCK`: payload bytes are the exact logical block.
- `COMPUTED_BLOCK`: payload is the bounded Stage 2A envelope; reads invoke only the closed formula registry and exact residual decoder.

Both kinds share the same six-dimensional address, generation history, sequence, SHA-256 payload integrity and commit trailer. The directory indexes both kinds, and `read_block` hides the physical representation from callers. `verify` reconstructs every committed generation, not just the latest.

The write API accepts `representation="raw"`, `"auto"`, or `"computed"`. Auto-selection uses a supplied seed and chooses computed only when its complete encoded payload is smaller than raw; without a seed it remains raw. Forced computed mode requires an explicit 256-byte seed and is intended for experiments where a larger representation may still be useful to measure. Random data should normally remain raw.

The scanner rejects unknown record kinds and nonconsecutive per-address generations. Physical append order remains distinct from logical coordinate navigation: the current cursor traverses sorted logical addresses, while record sequence preserves physical append history.

This integration stage is covered by controller tests for computed/raw selection, remount, exact reads and preservation of prior computed generations. Cross-architecture CI is the acceptance gate; do not treat the implementation as validated until both native architectures and the cross-architecture job pass.


Stage 2B cross-architecture validation emits a deterministic JSON report on each native runner. The comparison job checks architecture identity, logical block sizes, selected representations, encoded payload sizes, source/reconstruction SHA-256 values, and generation/remount assertions. Timing and the architecture label are excluded from semantic equality. This is stronger than merely running the same test independently on both machines.


## 15. Stage 2C — mixed-record physical accounting

The native-runner report now includes three independently addressed block classes: formula-generated, approximately 1% sparse-XOR residual, and deterministic random data. It records logical bytes, payload bytes, per-record framing bytes, total physical record bytes, and complete volume size after a second generation is appended. The cross-architecture comparator includes these fields, so a different representation choice, residual stream, digest or physical byte count fails comparison.

The reported per-record cost includes the fixed record header and commit trailer. The volume-level size also includes the volume header and the second-generation record. It does not yet model filesystem allocation units, storage-device ECC, replication, or any external formula-library distribution cost. Those must be accounted for before making claims about deployed storage efficiency.
